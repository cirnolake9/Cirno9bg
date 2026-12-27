// =============================================================================
// Cirno9bg — Batched Multi-Ply Expectiminimax Search & Cubeful Decision Engine
// Shared across CPU (AVX2/NEON), Apple Silicon Metal 3.1, and RTX 5090 CUDA.
// Uses O(1) cross-roll Zobrist deduplication so all 2-ply / 3-ply leaf nodes
// execute in a single fused GPU/SIMD batch with zero heap churn.
// =============================================================================
#pragma once

#include "backgammon.h"
#include "cirno9bg_bearoff.h"
#include "cirno9bg_cpu_ref.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace cirno9bg {

struct MoveResult {
    Board board{};
    float equity = 0.0f;
    float cl_equity = 0.0f;
    BgEval eval{};
};

struct CubeDecision {
    float nd_equity = 0.0f;
    float dt_equity = 0.0f;
    float dp_equity = 1.0f;
    float opt_equity = 0.0f;
    bool should_double = false;
    bool should_take = true;
};

struct SearchConfig {
    int ply = 1;                  // 1 = raw NN, 2 = 2-ply expectiminimax, 3 = selective 3-ply
    int filter_k2 = 6;            // max root candidates carried into 2-ply
    float filter_thresh2 = 0.09f; // equity window around best 1-ply move
    int filter_k3 = 3;            // max root candidates carried into 3-ply
    int reply_k3 = 2;             // max opp replies per roll in 3-ply
    float reply_thresh3 = 0.045f;
    float gate_thresh3 = 0.045f;  // only trigger 3-ply when top-2 2-ply moves are within this gap
    bool use_bearoff = true;
};

// Reusable open-addressed Zobrist board deduplication table for batched search
struct BatchBoardDedup {
    std::vector<uint64_t> keys;
    std::vector<int32_t>  vals;
    std::vector<int32_t>  used;
    std::vector<Board>    unique_boards;
    uint32_t mask = 0;

    void Reserve(int expected) {
        uint32_t cap = 1024;
        while (cap < uint32_t(expected) * 2u) cap <<= 1;
        if (keys.size() < cap) {
            keys.assign(cap, 0ULL);
            vals.assign(cap, -1);
            mask = cap - 1u;
            used.reserve(cap / 2);
            unique_boards.reserve(expected);
        }
    }

    void Clear() {
        for (int32_t s : used) keys[size_t(s)] = 0ULL;
        used.clear();
        unique_boards.clear();
    }

    int32_t Insert(const Board& b) {
        if (unique_boards.size() * 2 + 16 >= keys.size()) {
            // Rare grow
            std::vector<Board> old = std::move(unique_boards);
            const uint32_t ncap = std::max<uint32_t>(2048u, uint32_t(keys.size()) * 2u);
            keys.assign(ncap, 0ULL);
            vals.assign(ncap, -1);
            mask = ncap - 1u;
            used.clear();
            unique_boards.clear();
            for (const auto& ob : old) Insert(ob);
        }
        const uint64_t h = HashBoard(b);
        uint32_t slot = uint32_t(h) & mask;
        while (keys[slot] != 0ULL) {
            if (keys[slot] == h && unique_boards[size_t(vals[slot])] == b) return vals[slot];
            slot = (slot + 1u) & mask;
        }
        const int32_t id = static_cast<int32_t>(unique_boards.size());
        keys[slot] = h;
        vals[slot] = id;
        used.push_back(int32_t(slot));
        unique_boards.push_back(b);
        return id;
    }
};

// Persistent deadlock-free thread pool for ultra-low-latency 1-ply/2-ply CPU eval
class PersistentCpuPool {
public:
    static PersistentCpuPool& Instance() {
        static PersistentCpuPool pool;
        return pool;
    }

    void Run(int nt, std::function<void(int)> fn) {
        EnsureThreads(nt - 1);
        int total_workers = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            total_workers = int(threads_.size());
            fn_ = &fn;
            active_nt_ = nt;
            done_cnt_.store(0, std::memory_order_relaxed);
            ++gen_;
        }
        cv_.notify_all();
        fn(0);
        while (done_cnt_.load(std::memory_order_acquire) < total_workers) {
            std::this_thread::yield();
        }
    }

    ~PersistentCpuPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : threads_) if (t.joinable()) t.join();
    }

private:
    void EnsureThreads(int need) {
        std::lock_guard<std::mutex> lk(mu_);
        while (int(threads_.size()) < need) {
            const int tid = int(threads_.size()) + 1;
            const uint64_t init_gen = gen_;
            threads_.emplace_back([this, tid, init_gen]() {
                uint64_t my_gen = init_gen;
                for (;;) {
                    std::unique_lock<std::mutex> ul(mu_);
                    cv_.wait(ul, [&]() { return gen_ != my_gen || stop_; });
                    if (stop_) return;
                    my_gen = gen_;
                    const int nt = active_nt_;
                    auto* fn = fn_;
                    ul.unlock();
                    if (tid < nt && fn) (*fn)(tid);
                    done_cnt_.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> threads_;
    std::function<void(int)>* fn_ = nullptr;
    int active_nt_ = 1;
    uint64_t gen_ = 0;
    bool stop_ = false;
    std::atomic<int> done_cnt_{0};
};

// Fast CPU multithreaded 4-board-wide NEON batch evaluator (zero per-call thread spawn!)
inline void EvalBatchCpu(const CirnoCpuModel& model, const ExactBearoffSolver* bearoff,
                         const Board* boards, int N, BgEval* out, int n_threads = 1) {
    if (N <= 0) return;
    auto eval_range = [&](int i0, int i1) {
        int nn_pos[4];
        const Board* b4[4];
        BgEval e4[4];
        int cnt = 0;
        for (int i = i0; i < i1; ++i) {
            if (CheckGameOver(boards[i]) != 0 || (bearoff && bearoff->IsReady() && IsBearoff(boards[i]))) {
                out[i] = model.Eval(boards[i], bearoff);
                continue;
            }
            nn_pos[cnt] = i;
            b4[cnt] = &boards[i];
            if (++cnt == 4) {
                model.EvalNeural4(b4, e4);
                for (int k = 0; k < 4; ++k) out[nn_pos[k]] = e4[k];
                cnt = 0;
            }
        }
        if (cnt >= 2) {
            for (int k = cnt; k < 4; ++k) b4[k] = b4[cnt - 1];
            model.EvalNeural4(b4, e4);
            for (int k = 0; k < cnt; ++k) out[nn_pos[k]] = e4[k];
        } else if (cnt == 1) {
            out[nn_pos[0]] = model.EvalNeural(*b4[0]);
        }
    };

    if (n_threads <= 1 || N <= 4) {
        eval_range(0, N);
        return;
    }
    const int nt = std::min(n_threads, (N + 3) / 4);
    if (nt <= 1) {
        eval_range(0, N);
        return;
    }
    PersistentCpuPool::Instance().Run(nt, [&](int tid) {
        const int i0 = (N * tid) / nt;
        const int i1 = (N * (tid + 1)) / nt;
        eval_range(i0, i1);
    });
}

// Evaluate a single post-move board (handles terminal + exact bearoff + NN batch index)
static inline bool EvalExactFast(const Board& b, const ExactBearoffSolver* bearoff, BgEval& out) {
    const int over = CheckGameOver(b);
    if (over != 0) {
        out.probs[0] = (over > 0) ? 1.0f : 0.0f;
        out.probs[1] = (over >= 2) ? 1.0f : 0.0f;
        out.probs[2] = (over == 3) ? 1.0f : 0.0f;
        out.probs[3] = (over <= -2) ? 1.0f : 0.0f;
        out.probs[4] = (over == -3) ? 1.0f : 0.0f;
        out.cl_equity = float(over);
        out.cf[0] = float(over);
        out.cf[1] = (over > 0) ? 1.0f : -1.0f;
        out.cf[2] = float(over);
        out.cf[3] = float(over);
        return true;
    }
    if (bearoff && bearoff->IsReady() && IsBearoff(b)) {
        bearoff->LookupProbs(b, true, out.probs);
        out.cl_equity = out.CubelessEq(false);
        CubeState c0{1, CubeOwner::CENTERED, false, false, 1024};
        CubeState c1{1, CubeOwner::CENTERED, true,  false, 1024};
        CubeState c2{1, CubeOwner::PLAYER,   false, false, 1024};
        CubeState c3{1, CubeOwner::OPPONENT, false, false, 1024};
        out.cf[0] = JanowskiCubefulPostMove(out.probs, c0, 0.72f);
        out.cf[1] = JanowskiCubefulPostMove(out.probs, c1, 0.72f);
        out.cf[2] = JanowskiCubefulPostMove(out.probs, c2, 0.72f);
        out.cf[3] = JanowskiCubefulPostMove(out.probs, c3, 0.72f);
        return true;
    }
    return false;
}

// Combine No-Double and Double/Take equities (normalized by current cube) into optimal cube decision
static inline CubeDecision CombineCubeDecision(float nd_eq, float tk_eq_2x, const CubeState& roller_ci) {
    CubeDecision cd{};
    cd.nd_equity = nd_eq;
    cd.dp_equity = 1.0f;
    if (!roller_ci.CanDouble()) {
        cd.dt_equity = nd_eq;
        cd.opt_equity = nd_eq;
        cd.should_double = false;
        cd.should_take = true;
        return cd;
    }
    // tk_eq_2x is equity of taken 2x cube normalized to CURRENT cube (= 2 * eq_at_2x_cube)
    cd.dt_equity = tk_eq_2x;
    const float double_val = std::min(cd.dt_equity, 1.0f);
    cd.should_take = (cd.dt_equity <= 1.0f);
    cd.should_double = (double_val > nd_eq);
    cd.opt_equity = cd.should_double ? double_val : nd_eq;
    return cd;
}

// -----------------------------------------------------------------------------
// Batched Multi-Ply Expectiminimax Engine
// BatchFn signature: void(const Board* boards, int n, BgEval* out)
// Evaluates ONLY non-terminal, non-bearoff boards (exact ones short-circuited!).
// -----------------------------------------------------------------------------
template <class BatchFn>
class CirnoSearchEngine {
public:
    CirnoSearchEngine(BatchFn eval_batch, const ExactBearoffSolver* bearoff = nullptr)
        : eval_batch_(std::move(eval_batch)), bearoff_(bearoff) {
        dedup2_.Reserve(4096);
        dedup3_.Reserve(32768);
    }

    // Evaluate a pre-roll cube decision for roller_board (1-ply or smart-window 2-ply)
    CubeDecision EvaluateCube(const Board& roller_board, const CubeState& roller_ci, int ply = 1) {
        const int over = CheckGameOver(roller_board);
        if (over != 0) {
            const float eq = TerminalAwardEq(over, roller_ci);
            return {eq, eq, 1.0f, eq, false, true};
        }
        const ExactBearoffSolver* bo = bearoff_;
        // Always evaluate fast 1-ply first (1 board!)
        const Board post = FlipBoard(roller_board);
        BgEval ev1{};
        if (!EvalExactFast(post, bo, ev1)) {
            eval_batch_(&post, 1, &ev1);
        }
        const CubeState post_ci = roller_ci.Flip();
        const float opt_eq1 = -ev1.CubefulForPostMove(post_ci);
        if (!roller_ci.CanDouble()) return {opt_eq1, opt_eq1, 1.0f, opt_eq1, false, true};

        // Direct neural Double/Take equity: after double+take, opponent owns cube (roller ica=false),
        // so ev1.cf[2] IS the exact no-immediate-cube-action taken equity!
        CubeState tk_ci1 = roller_ci;
        tk_ci1.cube_value *= 2;
        tk_ci1.owner = CubeOwner::OPPONENT;
        const float tk_eq1 = 2.0f * (-ev1.CubefulForPostMove(tk_ci1.Flip()));

        // No-double (ica=false) 1-ply estimate: cf[0/1/3] predict optimal_equity (ica=true), NOT nd_eq!
        // Compute exact Janowski no-double equity from neural 5-probs (calibrated with x=0.72 race / 0.66 contact).
        const float rp[5] = { 1.0f - ev1.probs[0], ev1.probs[3], ev1.probs[4], ev1.probs[1], ev1.probs[2] };
        const float x_eff = IsRace(roller_board) ? 0.72f : 0.66f;
        const float nd_jan = JanowskiCubefulRoller(rp, roller_ci, x_eff);
        const float tk_jan = 2.0f * JanowskiCubefulRoller(rp, tk_ci1, x_eff);
        // Transfer half of the neural volatility residual (tk_eq1 - tk_jan) onto nd_jan when below cash point,
        // and clamp to <= 1.0 when Jacoby is active (cannot be too good under Jacoby!).
        float nd_eq1 = nd_jan + 0.35f * (tk_eq1 - tk_jan);
        if (roller_ci.JacobyActive()) nd_eq1 = std::min(nd_eq1, 0.999f);
        // If not doubling is strictly optimal (roller is below double point), opt_eq1 == true nd_eq!
        if (tk_eq1 < 0.30f) nd_eq1 = opt_eq1;

        const CubeDecision cd1 = CombineCubeDecision(nd_eq1, tk_eq1, roller_ci);
        if (ply <= 1) return cd1;

        // Exact safe 2-ply cube gating:
        // 1. Clear no-double & clear take (tk_eq1 < 0.22) -> never double, always take
        if (tk_eq1 < 0.22f) return cd1;
        // 2. Clear double & clear pass under Jacoby (tk_eq1 > 1.35) -> cannot be too good, always cash!
        if (roller_ci.JacobyActive() && tk_eq1 > 1.35f) {
            return {nd_eq1, tk_eq1, 1.0f, 1.0f, true, false};
        }
        // 3. Clear double & clear pass (non-Jacoby) with low cubeless equity (far from too-good!)
        const float cl_eq1 = -ev1.CubelessEq(false);
        if (!roller_ci.JacobyActive() && tk_eq1 > 1.42f && cl_eq1 < 0.85f && opt_eq1 < 1.05f) {
            return {nd_eq1, tk_eq1, 1.0f, 1.0f, true, false};
        }
        // 4. Clear too-good & clear pass (non-Jacoby)
        if (!roller_ci.JacobyActive() && tk_eq1 > 1.65f && cl_eq1 > 1.15f && opt_eq1 > 1.15f) {
            return {opt_eq1, tk_eq1, 1.0f, opt_eq1, false, false};
        }
        // 5. Clear no-double far from double point & clear take
        const float dbl_gap = std::min(tk_eq1, 1.0f) - nd_eq1;
        if (dbl_gap < -0.18f && tk_eq1 < 0.78f) return cd1;

        // 2-ply cube: average over all 21 rolls of roller_board, picking best move per roll
        // for BOTH no-double cube state and taken 2x cube state in ONE deduplicated batch!
        dedup2_.Clear();
        int roll_start[22]{};
        std::vector<int32_t> move_slot;
        std::vector<BgEval> exact_vals;
        std::vector<int32_t> exact_idx;
        move_slot.reserve(512);
        std::vector<Board> mvs;
        for (int r = 0; r < 21; ++r) {
            roll_start[r] = int(move_slot.size());
            GenerateLegalMoves(roller_board, kDice21[r].d1, kDice21[r].d2, mvs);
            for (const auto& mb : mvs) {
                BgEval ex{};
                if (EvalExactFast(mb, bo, ex)) {
                    move_slot.push_back(-1 - int32_t(exact_vals.size()));
                    exact_vals.push_back(ex);
                } else {
                    move_slot.push_back(dedup2_.Insert(mb));
                }
            }
        }
        roll_start[21] = int(move_slot.size());
        const int U = int(dedup2_.unique_boards.size());
        batch_out2_.resize(size_t(U));
        if (U > 0) eval_batch_(dedup2_.unique_boards.data(), U, batch_out2_.data());

        CubeState tk_ci = roller_ci;
        tk_ci.cube_value *= 2;
        tk_ci.owner = CubeOwner::OPPONENT;
        const bool can_dbl = roller_ci.CanDouble();

        float nd_sum = 0.0f, tk_sum = 0.0f;
        for (int r = 0; r < 21; ++r) {
            float best_nd = -1e9f, best_tk = -1e9f;
            for (int k = roll_start[r]; k < roll_start[r + 1]; ++k) {
                const int32_t sl = move_slot[size_t(k)];
                const BgEval& ev = (sl < 0) ? exact_vals[size_t(-1 - sl)] : batch_out2_[size_t(sl)];
                const float e_nd = ev.CubefulForPostMove(roller_ci);
                if (e_nd > best_nd) best_nd = e_nd;
                if (can_dbl) {
                    const float e_tk = ev.CubefulForPostMove(tk_ci);
                    if (e_tk > best_tk) best_tk = e_tk;
                }
            }
            nd_sum += kDice21[r].prob * best_nd;
            if (can_dbl) tk_sum += kDice21[r].prob * (2.0f * best_tk);
        }
        return CombineCubeDecision(nd_sum, tk_sum, roller_ci);
    }

    // Evaluate and rank all legal checker plays for (board, d1, d2) at 1-ply, 2-ply, or 3-ply
    std::vector<MoveResult> EvaluateChecker(const Board& board, int d1, int d2,
                                            const CubeState& mover_ci,
                                            const SearchConfig& cfg) {
        std::vector<Board> cands;
        GenerateLegalMoves(board, d1, d2, cands);
        const int M = int(cands.size());
        std::vector<MoveResult> out(static_cast<size_t>(M));
        if (M == 0) return out;
        if (M == 1) {
            out[0].board = cands[0];
            return out;
        }

        const ExactBearoffSolver* bo = cfg.use_bearoff ? bearoff_ : nullptr;
        // Step 1: 1-ply batch evaluation of all M candidates
        std::vector<int> nn_idx;
        std::vector<Board> nn_boards;
        nn_idx.reserve(size_t(M));
        nn_boards.reserve(size_t(M));
        for (int i = 0; i < M; ++i) {
            out[size_t(i)].board = cands[size_t(i)];
            if (!EvalExactFast(cands[size_t(i)], bo, out[size_t(i)].eval)) {
                nn_idx.push_back(i);
                nn_boards.push_back(cands[size_t(i)]);
            }
        }
        if (!nn_boards.empty()) {
            std::vector<BgEval> evs(nn_boards.size());
            eval_batch_(nn_boards.data(), int(nn_boards.size()), evs.data());
            for (size_t k = 0; k < nn_idx.size(); ++k) {
                out[size_t(nn_idx[k])].eval = evs[k];
            }
        }
        for (int i = 0; i < M; ++i) {
            out[size_t(i)].cl_equity = out[size_t(i)].eval.CubelessEq(mover_ci.JacobyActive());
            out[size_t(i)].equity    = out[size_t(i)].eval.CubefulForPostMove(mover_ci);
        }
        std::sort(out.begin(), out.end(), [](const MoveResult& a, const MoveResult& b) {
            return a.equity > b.equity;
        });
        if (cfg.ply <= 1) return out;

        // If all top candidates are exact bearoff/terminal, 1-ply is already exact in pure bearoff!
        if (bo && bo->IsReady() && IsBearoff(board)) return out;

        // Step 2: Filter top candidates for 2-ply expectiminimax (short-circuit if #1 is clear winner!)
        const float best1 = out[0].equity;
        int n_surv = 1;
        const int kmax = (cfg.ply >= 3) ? std::max(cfg.filter_k2, cfg.filter_k3) : cfg.filter_k2;
        for (int i = 1; i < M && n_surv < kmax; ++i) {
            if (best1 - out[size_t(i)].equity <= cfg.filter_thresh2) ++n_surv;
            else break;
        }
        if (n_surv <= 1) return out;

        // Expand all (n_surv x 21) opponent reply sets with cross-roll Zobrist deduplication!
        dedup2_.Clear();
        struct RollSpan { int start, end; };
        std::vector<RollSpan> spans(size_t(n_surv * 21));
        std::vector<int32_t> leaf_slot;
        std::vector<BgEval> exact_vals;
        leaf_slot.reserve(size_t(n_surv * 21 * 18));
        std::vector<Board> replies;
        replies.reserve(64);

        const CubeState opp_ci = mover_ci.Flip();
        CubeState opp_tk_ci = opp_ci;
        opp_tk_ci.cube_value *= 2;
        opp_tk_ci.owner = CubeOwner::OPPONENT; // mover owns taken 2x cube
        const bool opp_can_dbl = opp_ci.CanDouble();

        for (int c = 0; c < n_surv; ++c) {
            const Board opp_b = FlipBoard(out[size_t(c)].board);
            if (CheckGameOver(opp_b) != 0) {
                for (int r = 0; r < 21; ++r) spans[size_t(c * 21 + r)] = {0, 0};
                continue;
            }
            for (int r = 0; r < 21; ++r) {
                const int s0 = int(leaf_slot.size());
                GenerateLegalMoves(opp_b, kDice21[r].d1, kDice21[r].d2, replies);
                for (const auto& rb : replies) {
                    BgEval ex{};
                    if (EvalExactFast(rb, bo, ex)) {
                        leaf_slot.push_back(-1 - int32_t(exact_vals.size()));
                        exact_vals.push_back(ex);
                    } else {
                        leaf_slot.push_back(dedup2_.Insert(rb));
                    }
                }
                spans[size_t(c * 21 + r)] = {s0, int(leaf_slot.size())};
            }
        }

        // ONE single fused batch call for all unique 2-ply leaves!
        const int U2 = int(dedup2_.unique_boards.size());
        batch_out2_.resize(size_t(U2));
        if (U2 > 0) eval_batch_(dedup2_.unique_boards.data(), U2, batch_out2_.data());

        // Back up exact 2-ply expectiminimax equities (including opponent's pre-roll cube option!)
        for (int c = 0; c < n_surv; ++c) {
            const Board opp_b = FlipBoard(out[size_t(c)].board);
            const int over = CheckGameOver(opp_b);
            if (over != 0) {
                out[size_t(c)].equity = -TerminalAwardEq(over, opp_ci);
                continue;
            }
            float nd_sum = 0.0f, tk_sum = 0.0f, cl_sum = 0.0f;
            for (int r = 0; r < 21; ++r) {
                const auto spn = spans[size_t(c * 21 + r)];
                float best_nd = -1e9f, best_tk = -1e9f, best_cl = -1e9f;
                for (int k = spn.start; k < spn.end; ++k) {
                    const int32_t sl = leaf_slot[size_t(k)];
                    const BgEval& ev = (sl < 0) ? exact_vals[size_t(-1 - sl)] : batch_out2_[size_t(sl)];
                    const float e_nd = ev.CubefulForPostMove(opp_ci);
                    if (e_nd > best_nd) {
                        best_nd = e_nd;
                        best_cl = ev.CubelessEq(opp_ci.JacobyActive());
                    }
                    if (opp_can_dbl) {
                        const float e_tk = ev.CubefulForPostMove(opp_tk_ci);
                        if (e_tk > best_tk) best_tk = e_tk;
                    }
                }
                nd_sum += kDice21[r].prob * best_nd;
                cl_sum += kDice21[r].prob * best_cl;
                if (opp_can_dbl) tk_sum += kDice21[r].prob * (2.0f * best_tk);
            }
            const CubeDecision opp_cd = CombineCubeDecision(nd_sum, tk_sum, opp_ci);
            out[size_t(c)].equity    = -opp_cd.opt_equity;
            out[size_t(c)].cl_equity = -cl_sum;
        }

        // Re-sort surviving candidates
        std::sort(out.begin(), out.begin() + n_surv, [](const MoveResult& a, const MoveResult& b) {
            return a.equity > b.equity;
        });

        if (cfg.ply <= 2) return out;

        // Selective 3-ply gating: only expand 3-ply when top-2 2-ply moves are razor-close!
        const float best2 = out[0].equity;
        int n3 = 1;
        for (int i = 1; i < n_surv && n3 < cfg.filter_k3; ++i) {
            if (best2 - out[size_t(i)].equity <= cfg.gate_thresh3) ++n3;
            else break;
        }
        if (n3 <= 1) return out;

        // Step 3: Exact Cubeful 3-ply Expectiminimax on close top-n3 candidates (massive GPU batch!)
        dedup3_.Clear();
        struct Ply3Reply {
            Board opp_post;
            int roll_start[22];
        };
        // Collect top reply_k3 opponent replies per (c, r) and expand all 21 player counter-rolls
        std::vector<std::vector<Ply3Reply>> p3_replies(size_t(n3 * 21));
        std::vector<int32_t> leaf3_slot;
        std::vector<BgEval> exact3_vals;
        leaf3_slot.reserve(size_t(n3 * 21 * cfg.reply_k3 * 21 * 12));
        std::vector<Board> my_replies;
        my_replies.reserve(64);

        for (int c = 0; c < n3; ++c) {
            const Board opp_b = FlipBoard(out[size_t(c)].board);
            if (CheckGameOver(opp_b) != 0) continue;
            for (int r = 0; r < 21; ++r) {
                GenerateLegalMoves(opp_b, kDice21[r].d1, kDice21[r].d2, replies);
                // Rank replies via quick 1-ply lookup in batch_out2_/exact_vals
                std::vector<std::pair<float, Board>> ranked;
                ranked.reserve(replies.size());
                for (const auto& rb : replies) {
                    BgEval ex{};
                    float sc = 0.0f;
                    if (EvalExactFast(rb, bo, ex)) sc = ex.CubefulForPostMove(opp_ci);
                    else {
                        const int32_t id = dedup2_.Insert(rb);
                        sc = (id < U2) ? batch_out2_[size_t(id)].CubefulForPostMove(opp_ci) : 0.0f;
                    }
                    ranked.emplace_back(sc, rb);
                }
                std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                const int nr = std::min(int(ranked.size()), cfg.reply_k3);
                auto& rvec = p3_replies[size_t(c * 21 + r)];
                rvec.reserve(size_t(nr));
                for (int ri = 0; ri < nr; ++ri) {
                    if (ri > 0 && ranked[0].first - ranked[size_t(ri)].first > cfg.reply_thresh3) break;
                    Ply3Reply pr{};
                    pr.opp_post = ranked[size_t(ri)].second;
                    const Board my_b2 = FlipBoard(pr.opp_post);
                    if (CheckGameOver(my_b2) == 0) {
                        for (int r2 = 0; r2 < 21; ++r2) {
                            pr.roll_start[r2] = int(leaf3_slot.size());
                            GenerateLegalMoves(my_b2, kDice21[r2].d1, kDice21[r2].d2, my_replies);
                            for (const auto& mb2 : my_replies) {
                                BgEval ex{};
                                if (EvalExactFast(mb2, bo, ex)) {
                                    leaf3_slot.push_back(-1 - int32_t(exact3_vals.size()));
                                    exact3_vals.push_back(ex);
                                } else {
                                    leaf3_slot.push_back(dedup3_.Insert(mb2));
                                }
                            }
                        }
                        pr.roll_start[21] = int(leaf3_slot.size());
                    } else {
                        for (int r2 = 0; r2 <= 21; ++r2) pr.roll_start[r2] = int(leaf3_slot.size());
                    }
                    rvec.push_back(pr);
                }
            }
        }

        const int U3 = int(dedup3_.unique_boards.size());
        batch_out3_.resize(size_t(U3));
        if (U3 > 0) eval_batch_(dedup3_.unique_boards.data(), U3, batch_out3_.data());

        // Back up exact cubeful 3-ply equities (including mover's pre-roll double/redouble at ply 3!)
        const bool my_can_dbl_nd = mover_ci.CanDouble();
        CubeState my_nd_dbl_ci = mover_ci;
        my_nd_dbl_ci.cube_value *= 2;
        my_nd_dbl_ci.owner = CubeOwner::OPPONENT;

        const CubeState my_tk_ci = opp_tk_ci.Flip(); // mover owns 2x cube after opp double+take
        const bool my_can_dbl_tk = opp_can_dbl && my_tk_ci.CanDouble();
        CubeState my_tk_dbl_ci = my_tk_ci;
        my_tk_dbl_ci.cube_value *= 2;
        my_tk_dbl_ci.owner = CubeOwner::OPPONENT;

        for (int c = 0; c < n3; ++c) {
            const Board opp_b = FlipBoard(out[size_t(c)].board);
            if (CheckGameOver(opp_b) != 0) continue;
            float nd_sum = 0.0f, tk_sum = 0.0f;
            for (int r = 0; r < 21; ++r) {
                float best_opp_nd = -1e9f, best_opp_tk = -1e9f;
                for (const auto& pr : p3_replies[size_t(c * 21 + r)]) {
                    const Board my_b2 = FlipBoard(pr.opp_post);
                    const int ov2 = CheckGameOver(my_b2);
                    if (ov2 != 0) {
                        const float e_nd = -TerminalAwardEq(ov2, mover_ci);
                        if (e_nd > best_opp_nd) best_opp_nd = e_nd;
                        if (opp_can_dbl) {
                            const float e_tk = -TerminalAwardEq(ov2, my_tk_ci);
                            if (e_tk > best_opp_tk) best_opp_tk = e_tk;
                        }
                        continue;
                    }
                    // My 21 counter-rolls from mover_ci (opp no-double) & my_tk_ci (opp double+take)
                    float my_nd = 0.0f, my_nd_tk = 0.0f;
                    float my_tk = 0.0f, my_tk_tk = 0.0f;
                    for (int r2 = 0; r2 < 21; ++r2) {
                        float b_nd = -1e9f, b_nd_tk = -1e9f;
                        float b_tk = -1e9f, b_tk_tk = -1e9f;
                        for (int k = pr.roll_start[r2]; k < pr.roll_start[r2 + 1]; ++k) {
                            const int32_t sl = leaf3_slot[size_t(k)];
                            const BgEval& ev = (sl < 0) ? exact3_vals[size_t(-1 - sl)] : batch_out3_[size_t(sl)];
                            const float v = ev.CubefulForPostMove(mover_ci);
                            if (v > b_nd) b_nd = v;
                            if (my_can_dbl_nd) {
                                const float vd = ev.CubefulForPostMove(my_nd_dbl_ci);
                                if (vd > b_nd_tk) b_nd_tk = vd;
                            }
                            if (opp_can_dbl) {
                                const float vt = ev.CubefulForPostMove(my_tk_ci);
                                if (vt > b_tk) b_tk = vt;
                                if (my_can_dbl_tk) {
                                    const float vtd = ev.CubefulForPostMove(my_tk_dbl_ci);
                                    if (vtd > b_tk_tk) b_tk_tk = vtd;
                                }
                            }
                        }
                        my_nd += kDice21[r2].prob * b_nd;
                        if (my_can_dbl_nd) my_nd_tk += kDice21[r2].prob * (2.0f * b_nd_tk);
                        if (opp_can_dbl) {
                            my_tk += kDice21[r2].prob * b_tk;
                            if (my_can_dbl_tk) my_tk_tk += kDice21[r2].prob * (2.0f * b_tk_tk);
                        }
                    }
                    const float opt_my_nd = my_can_dbl_nd
                        ? CombineCubeDecision(my_nd, my_nd_tk, mover_ci).opt_equity : my_nd;
                    if (-opt_my_nd > best_opp_nd) best_opp_nd = -opt_my_nd;
                    if (opp_can_dbl) {
                        const float opt_my_tk = my_can_dbl_tk
                            ? CombineCubeDecision(my_tk, my_tk_tk, my_tk_ci).opt_equity : my_tk;
                        if (-opt_my_tk > best_opp_tk) best_opp_tk = -opt_my_tk;
                    }
                }
                nd_sum += kDice21[r].prob * best_opp_nd;
                if (opp_can_dbl) tk_sum += kDice21[r].prob * (2.0f * best_opp_tk);
            }
            const CubeDecision opp_cd = CombineCubeDecision(nd_sum, tk_sum, opp_ci);
            out[size_t(c)].equity = -opp_cd.opt_equity;
        }
        std::sort(out.begin(), out.begin() + n3, [](const MoveResult& a, const MoveResult& b) {
            return a.equity > b.equity;
        });
        return out;
    }

private:
    BatchFn eval_batch_;
    const ExactBearoffSolver* bearoff_ = nullptr;
    BatchBoardDedup dedup2_, dedup3_;
    std::vector<BgEval> batch_out2_, batch_out3_;
};

} // namespace cirno9bg
