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
#include <chrono>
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

struct SearchProfile {
    int64_t cube_calls = 0;
    int64_t cube_2ply_calls = 0;
    int64_t cube_2ply_boards = 0;
    double  cube_1ply_ms = 0.0;
    double  cube_2ply_movegen_ms = 0.0;
    double  cube_2ply_eval_ms = 0.0;

    int64_t chk_calls = 0;
    int64_t chk_1ply_boards = 0;
    int64_t chk_2ply_calls = 0;
    int64_t chk_2ply_surv_sum = 0;
    int64_t chk_2ply_boards = 0;
    double  chk_1ply_movegen_ms = 0.0;
    double  chk_1ply_eval_ms = 0.0;
    double  chk_2ply_movegen_ms = 0.0;
    double  chk_2ply_eval_ms = 0.0;
    double  chk_2ply_backup_ms = 0.0;
    double  chk_3ply_ms = 0.0;
    int64_t chk_3ply_calls = 0;
    int64_t chk_3ply_boards = 0;
};

struct SearchConfig {
    int ply = 1;                  // 1 = raw NN, 2 = 2-ply expectiminimax, 3 = selective 3-ply
    int filter_k2 = 6;            // max root candidates carried into 2-ply
    float filter_thresh2 = 0.09f; // equity window around best 1-ply move
    int filter_k3 = 3;            // max root candidates carried into 3-ply
    int reply_k3 = 2;             // max opp replies per roll in 3-ply
    float reply_thresh3 = 0.045f;
    float gate_thresh3 = 0.045f;  // trigger 3-ply on centered cube when top-2 2-ply gap <= this
    float gate_thresh3_owned = 0.045f; // trigger 3-ply on owned cube (2x+ stakes!) when gap <= this
    float blend_chk = 0.0f;       // odd-even horizon blend weight on 1-ply checker eval (0 = pure 2-ply)
    float blend_3p = 0.0f;        // odd-even horizon blend weight on 2-ply inside 3-ply (0 = pure 3-ply)
    float blend_cube = 0.0f;      // odd-even horizon blend weight on 1-ply cube eval (0 = pure 2-ply)
    float cube_3ply_margin = 0.0f;// >0 triggers selective 3-ply cube on borderline double/take decisions
    bool promo_loop = true;       // promote unexpanded 1-ply moves if 2-ply drops top candidate below them
    bool use_screen = false;      // enable built-in 1,803-param CirnoScreenV2 reply screening (~3.5x faster!)
    bool screen_cube = false;     // keep Cube 2-ply unscreened by default (zero cube bias + 100% Chk 1-ply cache hit!)
    bool use_screen_1p = false;   // conservative Stage-14-style 1-ply pre-screening for wide rolls (M > 12)
    float scr_margin_1p = 0.35f;  // 1-ply screening margin (99.9%+ recall!)
    int   scr_min_1p = 8, scr_max_1p = 16;
    float scr_margin_2p = 0.22f;  // reply screening margin for 2-ply (99.6%+ recall!)
    float scr_margin_3p = 0.16f;  // reply screening margin for selective 3-ply counter-replies
    int   scr_min_c = 5, scr_max_c = 9; // min/max screened replies in contact
    int   scr_min_r = 2, scr_max_r = 4; // min/max screened replies in race
    int   scr_max_3p = 3;               // max screened counter-replies at ply 3 (huge 3-ply speedup!)
    int   cpu_threads = 8;              // worker threads for parallel 2-ply/3-ply movegen+screening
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

    int32_t Find(const Board& b) const {
        if (keys.empty()) return -1;
        const uint64_t h = HashBoard(b);
        uint32_t slot = uint32_t(h) & mask;
        while (keys[slot] != 0ULL) {
            if (keys[slot] == h && unique_boards[size_t(vals[slot])] == b) return vals[slot];
            slot = (slot + 1u) & mask;
        }
        return -1;
    }

    int32_t Insert(const Board& b) {
        return InsertPreHashed(b, HashBoard(b));
    }

    int32_t InsertPreHashed(const Board& b, uint64_t h) {
        if (unique_boards.size() * 2 + 16 >= keys.size()) {
            // Rare grow
            std::vector<Board> old = std::move(unique_boards);
            const uint32_t ncap = std::max<uint32_t>(2048u, uint32_t(keys.size()) * 2u);
            keys.assign(ncap, 0ULL);
            vals.assign(ncap, -1);
            mask = ncap - 1u;
            used.clear();
            unique_boards.clear();
            for (const auto& ob : old) InsertPreHashed(ob, HashBoard(ob));
        }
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

// Persistent lock-free hybrid spin-wait thread pool (~1 us dispatch, sleeps after ~1.5 ms idle!)
class PersistentCpuPool {
public:
    static PersistentCpuPool& Instance() {
        static PersistentCpuPool pool;
        return pool;
    }

    void Run(int nt, std::function<void(int)> fn) {
        EnsureThreads(nt - 1);
        const int total_workers = int(threads_.size());
        fn_ = &fn;
        active_nt_.store(nt, std::memory_order_relaxed);
        done_cnt_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        fn(0);
        while (done_cnt_.load(std::memory_order_acquire) < total_workers) {
#if defined(__aarch64__)
            __asm__ volatile("yield");
#else
            std::this_thread::yield();
#endif
        }
    }

    ~PersistentCpuPool() {
        stop_.store(true, std::memory_order_seq_cst);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        for (auto& t : threads_) if (t.joinable()) t.join();
    }

private:
    void EnsureThreads(int need) {
        if (int(threads_.size()) >= need) return;
        std::lock_guard<std::mutex> lk(mu_);
        while (int(threads_.size()) < need) {
            const int tid = int(threads_.size()) + 1;
            const uint64_t init_gen = gen_.load(std::memory_order_acquire);
            threads_.emplace_back([this, tid, init_gen]() {
                uint64_t my_gen = init_gen;
                for (;;) {
                    uint64_t g = gen_.load(std::memory_order_acquire);
                    if (g == my_gen && !stop_.load(std::memory_order_relaxed)) {
                        for (int sp = 0; sp < 100000; ++sp) {
#if defined(__aarch64__)
                            __asm__ volatile("yield");
#endif
                            g = gen_.load(std::memory_order_acquire);
                            if (g != my_gen || stop_.load(std::memory_order_relaxed)) break;
                        }
                    }
                    if (g == my_gen && !stop_.load(std::memory_order_relaxed)) {
                        std::unique_lock<std::mutex> ul(mu_);
                        sleeping_.fetch_add(1, std::memory_order_seq_cst);
                        cv_.wait(ul, [&]() {
                            return gen_.load(std::memory_order_seq_cst) != my_gen ||
                                   stop_.load(std::memory_order_relaxed);
                        });
                        sleeping_.fetch_sub(1, std::memory_order_relaxed);
                        g = gen_.load(std::memory_order_acquire);
                    }
                    if (stop_.load(std::memory_order_acquire)) return;
                    my_gen = g;
                    const int nt = active_nt_.load(std::memory_order_relaxed);
                    auto* fn = fn_;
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
    std::atomic<int>      active_nt_{1};
    std::atomic<uint64_t> gen_{0};
    std::atomic<bool>     stop_{false};
    std::atomic<int>      sleeping_{0};
    std::atomic<int>      done_cnt_{0};
};

// Fast CPU multithreaded NEON batch evaluator (zero per-call thread spawn!)
inline void EvalBatchCpu(const CirnoCpuModel& model, const ExactBearoffSolver* bearoff,
                         const Board* boards, int N, BgEval* out, int n_threads = 1) {
    if (N <= 0) return;
    auto eval_range = [&](int i0, int i1) {
#if defined(CIRNO_ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        if (model.sp.id == 1) {
            for (int i = i0; i < i1; ++i) {
                if (CheckGameOver(boards[i]) != 0 || (bearoff && bearoff->IsReady() && IsBearoff(boards[i]))) {
                    out[i] = model.Eval(boards[i], bearoff);
                } else {
                    out[i] = model.EvalNeuralF16(boards[i]);
                }
            }
            return;
        }
#endif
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

    if (n_threads <= 1 || N <= 1) {
        eval_range(0, N);
        return;
    }
    const int nt = std::min({n_threads, 8, N});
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
        const float x_bo = (MyBorneOff(b) >= 13 || OppBorneOff(b) >= 13) ? 0.56f : 0.72f;
        out.cf[0] = JanowskiCubefulPostMove(out.probs, c0, x_bo);
        out.cf[1] = JanowskiCubefulPostMove(out.probs, c1, x_bo);
        out.cf[2] = JanowskiCubefulPostMove(out.probs, c2, x_bo);
        out.cf[3] = JanowskiCubefulPostMove(out.probs, c3, x_bo);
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
        dedup_opp_.Reserve(512);
        dedup3_.Reserve(32768);
    }

    SearchProfile* profile = nullptr;
    const CirnoCpuModel* screener = nullptr;

    // Conservative multi-cube-state reply filter using built-in ~25 ns CirnoScreenV2
    // Covers up to all 3 active cube ownership states (CENTERED/PLAYER/OPPONENT) at zero extra NN cost!
    void ScreenReplies(const Board& parent_b, const CubeState& ci_a, const CubeState* ci_b,
                       std::vector<Board>& mvs, float margin, int min_keep, int max_keep,
                       const CubeState* ci_c = nullptr) const {
        if (!screener || int(mvs.size()) <= min_keep) return;
        if (bearoff_ && bearoff_->IsReady() && IsBearoff(parent_b)) return;
        const int M = int(mvs.size());
        float s0[64], s1[64], s2[64];
        std::vector<float> s0_big, s1_big, s2_big;
        float* p0 = (M <= 64) ? s0 : (s0_big.resize(size_t(M)), s0_big.data());
        float* p1 = (M <= 64) ? s1 : (s1_big.resize(size_t(M)), s1_big.data());
        float* p2 = (M <= 64) ? s2 : (s2_big.resize(size_t(M)), s2_big.data());
        auto cidx = [](const CubeState& ci) -> int {
            return (ci.owner == CubeOwner::CENTERED) ? 0 : (ci.owner == CubeOwner::PLAYER ? 1 : 2);
        };
        uint8_t mask = uint8_t(1u << cidx(ci_a));
        if (ci_b) mask |= uint8_t(1u << cidx(*ci_b));
        if (ci_c) mask |= uint8_t(1u << cidx(*ci_c));
        float best0 = -1e9f, best1 = -1e9f, best2 = -1e9f;
        for (int i = 0; i < M; ++i) {
            float sc[3];
            screener->EvalScreen(mvs[size_t(i)], sc);
            if (mask & 1u) { p0[i] = sc[0]; if (sc[0] > best0) best0 = sc[0]; }
            if (mask & 2u) { p1[i] = sc[1]; if (sc[1] > best1) best1 = sc[1]; }
            if (mask & 4u) { p2[i] = sc[2]; if (sc[2] > best2) best2 = sc[2]; }
        }
        // Score each move by its smallest gap across ALL active cube branches (0 = best move!)
        std::pair<float, int> ord_buf[64];
        std::vector<std::pair<float, int>> ord_big;
        auto* ord = (M <= 64) ? ord_buf : (ord_big.resize(size_t(M)), ord_big.data());
        for (int i = 0; i < M; ++i) {
            float gap = 1e9f;
            if (mask & 1u) gap = std::min(gap, best0 - p0[i]);
            if (mask & 2u) gap = std::min(gap, best1 - p1[i]);
            if (mask & 4u) gap = std::min(gap, best2 - p2[i]);
            ord[i] = {gap, i};
        }
        std::sort(ord, ord + M, [](const auto& x, const auto& y) { return x.first < y.first; });
        int keep = 0;
        const int cap = std::min(M, max_keep);
        while (keep < cap && (keep < min_keep || ord[keep].first <= margin)) ++keep;
        if (keep <= 16) {
            Board kept_buf[16];
            for (int i = 0; i < keep; ++i) kept_buf[i] = mvs[size_t(ord[i].second)];
            mvs.resize(size_t(keep));
            std::memcpy(mvs.data(), kept_buf, size_t(keep) * sizeof(Board));
        } else {
            std::vector<Board> kept;
            kept.reserve(size_t(keep));
            for (int i = 0; i < keep; ++i) kept.push_back(mvs[size_t(ord[i].second)]);
            mvs.swap(kept);
        }
    }

    // Evaluate a pre-roll cube decision for roller_board (1-ply, smart-window 2-ply, or selective 3-ply)
    CubeDecision EvaluateCube(const Board& roller_board, const CubeState& roller_ci, int ply = 1,
                              float blend_cube = 0.0f, float cube_3ply_margin = 0.0f,
                              bool use_screen = false, float scr_margin = 0.22f,
                              bool double_check_only = false) {
        const auto t_c0 = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (profile) ++profile->cube_calls;
        const int over = CheckGameOver(roller_board);
        if (over != 0) {
            const float eq = TerminalAwardEq(over, roller_ci);
            return {eq, eq, 1.0f, eq, false, true};
        }
        const ExactBearoffSolver* bo = bearoff_;
        const Board post = FlipBoard(roller_board);
        (void)double_check_only;
        // Always evaluate fast 1-ply first (1 board!)
        BgEval ev1{};
        if (!EvalExactFast(post, bo, ev1)) {
            eval_batch_(&post, 1, &ev1);
        }
        const CubeState post_ci = roller_ci.Flip();
        const float opt_eq1 = -ev1.CubefulForPostMove(post_ci);
        if (profile) profile->cube_1ply_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();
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
        // 2. Clear double & clear pass under Jacoby (tk_eq1 > 1.45) -> cannot be too good, always cash!
        if (roller_ci.JacobyActive() && tk_eq1 > 1.45f) {
            return {nd_eq1, tk_eq1, 1.0f, 1.0f, true, false};
        }
        // 3. Clear double & clear pass (non-Jacoby) with low cubeless equity (far from too-good!)
        const float cl_eq1 = -ev1.CubelessEq(false);
        if (!roller_ci.JacobyActive() && tk_eq1 > 1.48f && cl_eq1 < 0.85f && opt_eq1 < 1.05f) {
            return {nd_eq1, tk_eq1, 1.0f, 1.0f, true, false};
        }
        // 4. Clear too-good & clear pass (non-Jacoby)
        if (!roller_ci.JacobyActive() && tk_eq1 > 1.65f && cl_eq1 > 1.15f && opt_eq1 > 1.15f) {
            return {opt_eq1, tk_eq1, 1.0f, opt_eq1, false, false};
        }
        // 5. Clear no-double far from double point & clear take
        const float dbl_gap = std::min(tk_eq1, 1.0f) - nd_eq1;
        if (dbl_gap < -0.22f && tk_eq1 < 0.78f) return cd1;

        // 2-ply cube: average over all 21 rolls of roller_board, picking best move per roll
        // for BOTH no-double cube state and taken 2x cube state in ONE deduplicated batch!
        const auto t_cm0 = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (profile) ++profile->cube_2ply_calls;
        dedup2_.Clear();
        int roll_start[22]{};
        std::vector<int32_t> move_slot;
        std::vector<Board>   move_boards;
        std::vector<BgEval> exact_vals;
        move_slot.reserve(512);
        move_boards.reserve(512);
        const bool cube_is_race = IsRace(roller_board);
        CubeState tk_ci_pre = roller_ci;
        tk_ci_pre.cube_value *= 2;
        tk_ci_pre.owner = CubeOwner::OPPONENT;
        const bool screen_cube = use_screen && screener != nullptr;
        PersistentCpuPool::Instance().Run(7, [&](int tid) {
            const int r0 = tid * 3, r1 = r0 + 3;
            for (int r = r0; r < r1; ++r) {
                auto& loc = cube2_rep_[r];
                GenerateLegalMoves(roller_board, kDice21[r].d1, kDice21[r].d2, loc);
                if (screen_cube) {
                    ScreenReplies(roller_board, roller_ci, &tk_ci_pre, loc, scr_margin,
                                  cube_is_race ? 3 : 5, cube_is_race ? 5 : 9);
                }
                auto& hloc = cube2_hash_[r];
                hloc.resize(loc.size());
                for (size_t k = 0; k < loc.size(); ++k) hloc[k] = HashBoard(loc[k]);
            }
        });
        for (int r = 0; r < 21; ++r) {
            roll_start[r] = int(move_slot.size());
            const auto& loc = cube2_rep_[r];
            const auto& hloc = cube2_hash_[r];
            for (size_t k = 0; k < loc.size(); ++k) {
                const auto& mb = loc[k];
                move_boards.push_back(mb);
                BgEval ex{};
                if (EvalExactFast(mb, bo, ex)) {
                    move_slot.push_back(-1 - int32_t(exact_vals.size()));
                    exact_vals.push_back(ex);
                } else {
                    move_slot.push_back(dedup2_.InsertPreHashed(mb, hloc[k]));
                }
            }
        }
        roll_start[21] = int(move_slot.size());
        const int U = int(dedup2_.unique_boards.size());
        batch_out2_.resize(size_t(U));
        const auto t_ce0 = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (profile) {
            profile->cube_2ply_movegen_ms += 1000.0 * std::chrono::duration<double>(t_ce0 - t_cm0).count();
            profile->cube_2ply_boards += U;
        }
        if (U > 0) eval_batch_(dedup2_.unique_boards.data(), U, batch_out2_.data());
        if (profile) profile->cube_2ply_eval_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ce0).count();

        // Only cache exact full 1-ply roll moves when unscreened (screened rolls drop moves!)
        cube_cache_valid_ = !screen_cube;
        cube_cache_board_ = roller_board;
        cube_cache_exact_ = exact_vals;
        cube_cache_moves_ = move_boards;
        cube_cache_slots_ = move_slot;
        for (int r = 0; r <= 21; ++r) cube_cache_rstart_[r] = roll_start[r];

        CubeState tk_ci = roller_ci;
        tk_ci.cube_value *= 2;
        tk_ci.owner = CubeOwner::OPPONENT;
        const bool can_dbl = roller_ci.CanDouble();

        float nd_sum = 0.0f, tk_sum = 0.0f;
        int best_nd_idx[21]{}, best_tk_idx[21]{};
        for (int r = 0; r < 21; ++r) {
            float best_nd = -1e9f, best_tk = -1e9f;
            int bnd = roll_start[r], btk = roll_start[r];
            for (int k = roll_start[r]; k < roll_start[r + 1]; ++k) {
                const int32_t sl = move_slot[size_t(k)];
                const BgEval& ev = (sl < 0) ? exact_vals[size_t(-1 - sl)] : batch_out2_[size_t(sl)];
                const float e_nd = ev.CubefulForPostMove(roller_ci);
                if (e_nd > best_nd) { best_nd = e_nd; bnd = k; }
                if (can_dbl) {
                    const float e_tk = ev.CubefulForPostMove(tk_ci);
                    if (e_tk > best_tk) { best_tk = e_tk; btk = k; }
                }
            }
            best_nd_idx[r] = bnd;
            best_tk_idx[r] = btk;
            nd_sum += kDice21[r].prob * best_nd;
            if (can_dbl) tk_sum += kDice21[r].prob * (2.0f * best_tk);
        }

        // Selective 3-ply Cube on razor-close borderline doubles/takes (adds < 0.15 ms/mv amortized!)
        const float dbl_diff2 = std::min(tk_sum, 1.0f) - nd_sum;
        const float tk_diff2  = tk_sum - 1.0f;
        if (cube_3ply_margin > 0.0f &&
            (std::fabs(dbl_diff2) <= cube_3ply_margin || std::fabs(tk_diff2) <= cube_3ply_margin) &&
            !(bo && bo->IsReady() && IsBearoff(roller_board))) {
            // Collect unique best post-move boards across 21 rolls (at most 42, typically ~25)
            // and evaluate each via 2-ply (opponent's 21 replies + opp redouble option) in ONE batch!
            std::vector<Board> roots;
            int nd_root[21]{}, tk_root[21]{};
            auto add_root = [&](const Board& mb) -> int {
                for (int i = 0; i < int(roots.size()); ++i) if (roots[size_t(i)] == mb) return i;
                roots.push_back(mb);
                return int(roots.size()) - 1;
            };
            for (int r = 0; r < 21; ++r) {
                nd_root[r] = add_root(move_boards[size_t(best_nd_idx[r])]);
                tk_root[r] = add_root(move_boards[size_t(best_tk_idx[r])]);
            }
            dedup3_.Clear();
            const int NR = int(roots.size());
            struct C3Span { int start, end; };
            std::vector<C3Span> c3_spans(size_t(NR * 21));
            std::vector<int32_t> c3_slots;
            std::vector<BgEval>  c3_exact;
            c3_slots.reserve(size_t(NR * 21 * 16));
            const CubeState opp_nd_ci_s = roller_ci.Flip();
            const CubeState opp_tk_ci_s = tk_ci.Flip();
            CubeState opp_redbl_ci_s = opp_tk_ci_s; opp_redbl_ci_s.cube_value *= 2; opp_redbl_ci_s.owner = CubeOwner::OPPONENT;
            // Parallelize Cube 3-ply movegen+screening across 8 P-cores (zero heap churn!)
            std::vector<std::vector<Board>> c3_leaves(static_cast<size_t>(NR * 21));
            auto run_c3_range = [&](int i0, int i1) {
                std::vector<Board> loc_mvs;
                loc_mvs.reserve(64);
                for (int i = i0; i < i1; ++i) {
                    const Board opp_b = FlipBoard(roots[size_t(i)]);
                    if (CheckGameOver(opp_b) != 0) continue;
                    const bool opp_race = IsRace(opp_b);
                    for (int r2 = 0; r2 < 21; ++r2) {
                        GenerateLegalMoves(opp_b, kDice21[r2].d1, kDice21[r2].d2, loc_mvs);
                        if (screen_cube) {
                            ScreenReplies(opp_b, opp_nd_ci_s, &opp_tk_ci_s, loc_mvs, 0.22f,
                                          2, opp_race ? 4 : 7, &opp_redbl_ci_s);
                        }
                        c3_leaves[size_t(i * 21 + r2)] = loc_mvs;
                    }
                }
            };
            const int nt_c3 = (NR >= 8) ? 8 : 1;
            if (nt_c3 > 1) {
                PersistentCpuPool::Instance().Run(nt_c3, [&](int tid) {
                    run_c3_range((NR * tid) / nt_c3, (NR * (tid + 1)) / nt_c3);
                });
            } else {
                run_c3_range(0, NR);
            }
            for (int j = 0; j < NR * 21; ++j) {
                const int s0 = int(c3_slots.size());
                for (const auto& ob : c3_leaves[size_t(j)]) {
                    BgEval ex{};
                    if (EvalExactFast(ob, bo, ex)) {
                        c3_slots.push_back(-1 - int32_t(c3_exact.size()));
                        c3_exact.push_back(ex);
                    } else {
                        c3_slots.push_back(dedup3_.Insert(ob));
                    }
                }
                c3_spans[size_t(j)] = {s0, int(c3_slots.size())};
            }
            const int U3 = int(dedup3_.unique_boards.size());
            batch_out3_.resize(size_t(U3));
            if (U3 > 0) eval_batch_(dedup3_.unique_boards.data(), U3, batch_out3_.data());

            const CubeState opp_nd_ci = roller_ci.Flip();
            CubeState opp_nd_tk_ci = opp_nd_ci; opp_nd_tk_ci.cube_value *= 2; opp_nd_tk_ci.owner = CubeOwner::OPPONENT;
            const bool opp_nd_can_dbl = opp_nd_ci.CanDouble();

            const CubeState opp_tk_ci = tk_ci.Flip(); // opponent owns 2x cube -> CAN redouble!
            CubeState opp_tk_tk_ci = opp_tk_ci; opp_tk_tk_ci.cube_value *= 2; opp_tk_tk_ci.owner = CubeOwner::OPPONENT;
            const bool opp_tk_can_dbl = opp_tk_ci.CanDouble();

            std::vector<float> r_eq_nd(size_t(NR), 0.0f), r_eq_tk(size_t(NR), 0.0f);
            for (int i = 0; i < NR; ++i) {
                const Board opp_b = FlipBoard(roots[size_t(i)]);
                const int ov = CheckGameOver(opp_b);
                if (ov != 0) {
                    r_eq_nd[size_t(i)] = -TerminalAwardEq(ov, opp_nd_ci);
                    r_eq_tk[size_t(i)] = -TerminalAwardEq(ov, opp_tk_ci);
                    continue;
                }
                float o_nd = 0.0f, o_nd_tk = 0.0f, o_tk = 0.0f, o_tk_tk = 0.0f;
                for (int r2 = 0; r2 < 21; ++r2) {
                    const auto spn = c3_spans[size_t(i * 21 + r2)];
                    float b_nd = -1e9f, b_nd_tk = -1e9f, b_tk = -1e9f, b_tk_tk = -1e9f;
                    for (int k = spn.start; k < spn.end; ++k) {
                        const int32_t sl = c3_slots[size_t(k)];
                        const BgEval& ev = (sl < 0) ? c3_exact[size_t(-1 - sl)] : batch_out3_[size_t(sl)];
                        const float v1 = ev.CubefulForPostMove(opp_nd_ci); if (v1 > b_nd) b_nd = v1;
                        if (opp_nd_can_dbl) { const float v2 = ev.CubefulForPostMove(opp_nd_tk_ci); if (v2 > b_nd_tk) b_nd_tk = v2; }
                        const float v3 = ev.CubefulForPostMove(opp_tk_ci); if (v3 > b_tk) b_tk = v3;
                        if (opp_tk_can_dbl) { const float v4 = ev.CubefulForPostMove(opp_tk_tk_ci); if (v4 > b_tk_tk) b_tk_tk = v4; }
                    }
                    o_nd += kDice21[r2].prob * b_nd;
                    if (opp_nd_can_dbl) o_nd_tk += kDice21[r2].prob * (2.0f * b_nd_tk);
                    o_tk += kDice21[r2].prob * b_tk;
                    if (opp_tk_can_dbl) o_tk_tk += kDice21[r2].prob * (2.0f * b_tk_tk);
                }
                r_eq_nd[size_t(i)] = -CombineCubeDecision(o_nd, o_nd_tk, opp_nd_ci).opt_equity;
                r_eq_tk[size_t(i)] = -CombineCubeDecision(o_tk, o_tk_tk, opp_tk_ci).opt_equity;
            }
            float nd3 = 0.0f, tk3 = 0.0f;
            for (int r = 0; r < 21; ++r) {
                nd3 += kDice21[r].prob * r_eq_nd[size_t(nd_root[r])];
                tk3 += kDice21[r].prob * (2.0f * r_eq_tk[size_t(tk_root[r])]);
            }
            // Blend 3-ply + 2-ply (50/50) to cancel odd-even horizon bias!
            nd_sum = 0.65f * nd3 + 0.35f * nd_sum;
            tk_sum = 0.65f * tk3 + 0.35f * tk_sum;
        }

        if (blend_cube > 0.0f) {
            nd_sum = (1.0f - blend_cube) * nd_sum + blend_cube * nd_eq1;
            tk_sum = (1.0f - blend_cube) * tk_sum + blend_cube * tk_eq1;
        }
        return CombineCubeDecision(nd_sum, tk_sum, roller_ci);
    }

    // Evaluate and rank all legal checker plays for (board, d1, d2) at 1-ply, 2-ply, or 3-ply
    std::vector<MoveResult> EvaluateChecker(const Board& board, int d1, int d2,
                                            const CubeState& mover_ci,
                                            const SearchConfig& cfg) {
        const auto t_k0 = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (profile) ++profile->chk_calls;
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
        // Fast cache hit if EvaluateCube just evaluated all 21 rolls of this exact board!
        int cached_r = -1;
        if (cube_cache_valid_ && cube_cache_board_ == board) {
            const int hi = std::max(d1, d2), lo = std::min(d1, d2);
            for (int r = 0; r < 21; ++r) {
                if (kDice21[r].d1 == hi && kDice21[r].d2 == lo) { cached_r = r; break; }
            }
        }

        int M_eff = M;
        const bool hit_cube_cache = (cached_r >= 0 && (cube_cache_rstart_[cached_r + 1] - cube_cache_rstart_[cached_r]) == M_eff);
        if (!hit_cube_cache && cfg.use_screen_1p && screener && M > 12 &&
            !(bo && bo->IsReady() && IsBearoff(board))) {
            ScreenReplies(board, mover_ci, nullptr, cands, cfg.scr_margin_1p,
                          cfg.scr_min_1p, cfg.scr_max_1p);
            M_eff = int(cands.size());
            out.resize(static_cast<size_t>(M_eff));
        }

        // Step 1: 1-ply batch evaluation of all M_eff candidates (or O(1) cache hit!)
        if (hit_cube_cache) {
            const int s0 = cube_cache_rstart_[cached_r];
            for (int i = 0; i < M_eff; ++i) {
                out[size_t(i)].board = cube_cache_moves_[size_t(s0 + i)];
                const int32_t sl = cube_cache_slots_[size_t(s0 + i)];
                out[size_t(i)].eval = (sl < 0) ? cube_cache_exact_[size_t(-1 - sl)] : batch_out2_[size_t(sl)];
            }
        } else {
            std::vector<int> nn_idx;
            std::vector<Board> nn_boards;
            nn_idx.reserve(size_t(M_eff));
            nn_boards.reserve(size_t(M_eff));
            for (int i = 0; i < M_eff; ++i) {
                out[size_t(i)].board = cands[size_t(i)];
                if (!EvalExactFast(cands[size_t(i)], bo, out[size_t(i)].eval)) {
                    nn_idx.push_back(i);
                    nn_boards.push_back(cands[size_t(i)]);
                }
            }
            const auto t_k1 = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (profile) {
                profile->chk_1ply_movegen_ms += 1000.0 * std::chrono::duration<double>(t_k1 - t_k0).count();
                profile->chk_1ply_boards += int64_t(nn_boards.size());
            }
            if (!nn_boards.empty()) {
                std::vector<BgEval> evs(nn_boards.size());
                eval_batch_(nn_boards.data(), int(nn_boards.size()), evs.data());
                for (size_t k = 0; k < nn_idx.size(); ++k) {
                    out[size_t(nn_idx[k])].eval = evs[k];
                }
            }
            if (profile) profile->chk_1ply_eval_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t_k1).count();
        }
        cube_cache_valid_ = false;
        for (int i = 0; i < M_eff; ++i) {
            out[size_t(i)].cl_equity = out[size_t(i)].eval.CubelessEq(mover_ci.JacobyActive());
            out[size_t(i)].equity    = out[size_t(i)].eval.CubefulForPostMove(mover_ci);
        }
        std::sort(out.begin(), out.end(), [](const MoveResult& a, const MoveResult& b) {
            return a.equity > b.equity;
        });
        if (cfg.ply <= 1) return out;

        // If all top candidates are exact bearoff/terminal, 1-ply is already exact in pure bearoff!
        if (bo && bo->IsReady() && IsBearoff(board)) return out;

        // Save 1-ply equities for odd-even horizon blending & promotion checks
        std::vector<float> eq1_saved(static_cast<size_t>(M_eff));
        for (int i = 0; i < M_eff; ++i) eq1_saved[size_t(i)] = out[size_t(i)].equity;

        // Step 2: Filter top candidates for 2-ply expectiminimax (tighter on pure Race where 1P/2P is near-exact!)
        const float best1 = out[0].equity;
        const bool root_race = IsRace(board);
        int n_surv = 1;
        const int kmax_raw = (cfg.ply >= 3) ? std::max(cfg.filter_k2, cfg.filter_k3) : cfg.filter_k2;
        const int kmax = root_race ? std::min(kmax_raw, 4) : kmax_raw;
        const float th2_eff = root_race ? std::min(cfg.filter_thresh2, 0.065f) : cfg.filter_thresh2;
        for (int i = 1; i < M_eff && n_surv < kmax; ++i) {
            if (best1 - out[size_t(i)].equity <= th2_eff) ++n_surv;
            else break;
        }
        // In high-stakes owned-cube contact positions, always double-check top-2 if within 0.14
        if (n_surv == 1 && M_eff >= 2 && !root_race && mover_ci.owner != CubeOwner::CENTERED && (best1 - out[1].equity <= 0.14f)) {
            n_surv = 2;
        }
        if (n_surv <= 1) return out;

        // Expand all (n_surv x 21) opponent reply sets with cross-roll Zobrist deduplication!
        const auto t_2m0 = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (profile) {
            ++profile->chk_2ply_calls;
            profile->chk_2ply_surv_sum += n_surv;
        }
        dedup2_.Clear();
        struct RollSpan { int start, end; };
        std::vector<RollSpan> spans(size_t(n_surv * 21));
        std::vector<int32_t> leaf_slot;
        std::vector<BgEval> exact_vals;
        leaf_slot.reserve(size_t(n_surv * 21 * 18));

        const CubeState opp_ci = mover_ci.Flip();
        CubeState opp_tk_ci = opp_ci;
        opp_tk_ci.cube_value *= 2;
        opp_tk_ci.owner = CubeOwner::OPPONENT; // mover owns taken 2x cube
        const bool opp_can_dbl = opp_ci.CanDouble();

        // Parallelize 2-ply movegen + CirnoScreenV2 + Zobrist hashing across 8 P-cores (zero heap churn!)
        const int n_jobs2 = n_surv * 21;
        if (int(job_rep2_.size()) < n_jobs2) job_rep2_.resize(static_cast<size_t>(n_jobs2));
        if (int(job_hash2_.size()) < n_jobs2) job_hash2_.resize(static_cast<size_t>(n_jobs2));
        auto run_jobs2_range = [&](int j0, int j1) {
            for (int j = j0; j < j1; ++j) {
                const int c = j / 21;
                const int r = j % 21;
                auto& loc_rep = job_rep2_[size_t(j)];
                auto& loc_h   = job_hash2_[size_t(j)];
                loc_rep.clear();
                loc_h.clear();
                const Board opp_b = FlipBoard(out[size_t(c)].board);
                if (CheckGameOver(opp_b) != 0) continue;
                GenerateLegalMoves(opp_b, kDice21[r].d1, kDice21[r].d2, loc_rep);
                if (cfg.use_screen && screener) {
                    const bool opp_race = IsRace(opp_b);
                    ScreenReplies(opp_b, opp_ci, opp_can_dbl ? &opp_tk_ci : nullptr, loc_rep,
                                  cfg.scr_margin_2p,
                                  opp_race ? cfg.scr_min_r : cfg.scr_min_c,
                                  opp_race ? cfg.scr_max_r : cfg.scr_max_c);
                }
                loc_h.resize(loc_rep.size());
                for (size_t k = 0; k < loc_rep.size(); ++k) loc_h[k] = HashBoard(loc_rep[k]);
            }
        };
        const int nt2 = (cfg.cpu_threads > 1 && n_jobs2 >= 21) ? std::min(cfg.cpu_threads, 8) : 1;
        if (nt2 > 1) {
            PersistentCpuPool::Instance().Run(nt2, [&](int tid) {
                run_jobs2_range((n_jobs2 * tid) / nt2, (n_jobs2 * (tid + 1)) / nt2);
            });
        } else {
            run_jobs2_range(0, n_jobs2);
        }
        for (int j = 0; j < n_jobs2; ++j) {
            const int s0 = int(leaf_slot.size());
            const auto& reps = job_rep2_[size_t(j)];
            const auto& hshs = job_hash2_[size_t(j)];
            for (size_t k = 0; k < reps.size(); ++k) {
                const auto& rb = reps[k];
                BgEval ex{};
                if (EvalExactFast(rb, bo, ex)) {
                    leaf_slot.push_back(-1 - int32_t(exact_vals.size()));
                    exact_vals.push_back(ex);
                } else {
                    leaf_slot.push_back(dedup2_.InsertPreHashed(rb, hshs[k]));
                }
            }
            spans[size_t(j)] = {s0, int(leaf_slot.size())};
        }

        // ONE single fused batch call for all unique 2-ply leaves!
        const int U2 = int(dedup2_.unique_boards.size());
        batch_out2_.resize(size_t(U2));
        const auto t_2e0 = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (profile) {
            profile->chk_2ply_movegen_ms += 1000.0 * std::chrono::duration<double>(t_2e0 - t_2m0).count();
            profile->chk_2ply_boards += U2;
        }
        if (U2 > 0) eval_batch_(dedup2_.unique_boards.data(), U2, batch_out2_.data());
        const auto t_2b0 = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (profile) profile->chk_2ply_eval_ms += 1000.0 * std::chrono::duration<double>(t_2b0 - t_2e0).count();

        // Back up exact 2-ply expectiminimax equities (including opponent's pre-roll cube option!)
        std::vector<float> eq2_pure(static_cast<size_t>(n_surv), 0.0f);
        for (int c = 0; c < n_surv; ++c) {
            const Board opp_b = FlipBoard(out[size_t(c)].board);
            const int over = CheckGameOver(opp_b);
            if (over != 0) {
                out[size_t(c)].equity = -TerminalAwardEq(over, opp_ci);
                eq2_pure[size_t(c)] = out[size_t(c)].equity;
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
            const float eq2 = -opp_cd.opt_equity;
            eq2_pure[size_t(c)] = eq2;
            out[size_t(c)].equity    = (cfg.blend_chk > 0.0f)
                ? ((1.0f - cfg.blend_chk) * eq2 + cfg.blend_chk * eq1_saved[size_t(c)]) : eq2;
            out[size_t(c)].cl_equity = -cl_sum;
        }

        // Re-sort surviving candidates while tracking original 2-ply indices (for zero-movegen 3-ply reuse!)
        std::vector<int> orig_c(static_cast<size_t>(n_surv));
        for (int i = 0; i < n_surv; ++i) orig_c[size_t(i)] = i;
        for (int i = 1; i < n_surv; ++i) {
            const MoveResult mr = out[size_t(i)];
            const int oc = orig_c[size_t(i)];
            const float ep = eq2_pure[size_t(i)];
            int j = i - 1;
            while (j >= 0 && out[size_t(j)].equity < mr.equity) {
                out[size_t(j + 1)] = out[size_t(j)];
                orig_c[size_t(j + 1)] = orig_c[size_t(j)];
                eq2_pure[size_t(j + 1)] = eq2_pure[size_t(j)];
                --j;
            }
            out[size_t(j + 1)] = mr;
            orig_c[size_t(j + 1)] = oc;
            eq2_pure[size_t(j + 1)] = ep;
        }
        if (profile) profile->chk_2ply_backup_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t_2b0).count();

        if (cfg.ply <= 2) return out;
        // Selective 3-ply gating: full margin for top-2; 0.75x on Race (cheap!) and 0.50x on 3rd candidate
        const float best2 = out[0].equity;
        const float g3_base = (mover_ci.owner != CubeOwner::CENTERED) ? cfg.gate_thresh3_owned : cfg.gate_thresh3;
        const float g3_th = IsRace(board) ? (0.75f * g3_base) : g3_base;
        int n3 = 1;
        for (int i = 1; i < n_surv && n3 < cfg.filter_k3; ++i) {
            const float th_i = (i == 1) ? g3_th : (0.50f * g3_th);
            if (best2 - out[size_t(i)].equity <= th_i) ++n3;
            else break;
        }
        if (n3 <= 1) return out;

        // Step 3: Exact Cubeful 3-ply Expectiminimax on close top-n3 candidates!
        // Reuses Step-2 replies directly (ZERO ply-2 movegen / ZERO dedup2_.Find!) AND deduplicates
        // identical opp_post boards across c=0..n3-1 BEFORE expanding the 21 counter-rolls!
        const auto t_3p0 = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (profile) ++profile->chk_3ply_calls;
        dedup_opp_.Clear();
        dedup3_.Clear();

        struct RepCand { float nd, tk, gap; int idx; };
        std::vector<RepCand> ranked;
        ranked.reserve(64);
        const int n_jobs3 = n3 * 21;
        std::vector<std::vector<int32_t>> cr_opp_ids(static_cast<size_t>(n_jobs3));
        bool  roll_shared[21]{};
        float shared_nd[21]{}, shared_tk[21]{};

        // Rank replies per roll r across all n3 candidates; skip 3-ply expansion whenever ALL n3
        // candidates share the exact same opponent reply set on roll r (100% rank-exact!)
        std::vector<std::vector<Board>> sel_b(static_cast<size_t>(n3));
        std::vector<float> sel_nd(static_cast<size_t>(n3), -1e9f);
        std::vector<float> sel_tk(static_cast<size_t>(n3), -1e9f);
        for (int r = 0; r < 21; ++r) {
            const int rk_roll = (kDice21[r].d1 == kDice21[r].d2) ? 1 : cfg.reply_k3;
            bool any_empty = false;
            for (int c = 0; c < n3; ++c) {
                sel_b[size_t(c)].clear();
                sel_nd[size_t(c)] = -1e9f;
                sel_tk[size_t(c)] = -1e9f;
                const int oc = orig_c[size_t(c)];
                const int j2 = oc * 21 + r;
                const auto& rboards = job_rep2_[size_t(j2)];
                if (rboards.empty()) { any_empty = true; continue; }
                const auto spn = spans[size_t(j2)];
                const int nr_all = int(rboards.size());
                ranked.clear();
                float best_nd_r = -1e9f, best_tk_r = -1e9f;
                for (int i = 0; i < nr_all; ++i) {
                    const int32_t sl = leaf_slot[size_t(spn.start + i)];
                    const BgEval& ev = (sl < 0) ? exact_vals[size_t(-1 - sl)] : batch_out2_[size_t(sl)];
                    const float v_nd = ev.CubefulForPostMove(opp_ci);
                    const float v_tk = opp_can_dbl ? ev.CubefulForPostMove(opp_tk_ci) : -1e9f;
                    if (v_nd > best_nd_r) best_nd_r = v_nd;
                    if (opp_can_dbl && v_tk > best_tk_r) best_tk_r = v_tk;
                    ranked.push_back({v_nd, v_tk, 0.0f, i});
                }
                sel_nd[size_t(c)] = best_nd_r;
                sel_tk[size_t(c)] = best_tk_r;
                for (auto& rc : ranked) {
                    float g = best_nd_r - rc.nd;
                    if (opp_can_dbl) g = std::min(g, best_tk_r - rc.tk);
                    rc.gap = g;
                }
                std::sort(ranked.begin(), ranked.end(), [](const RepCand& a, const RepCand& b) { return a.gap < b.gap; });
                const int nr = std::min(nr_all, std::max(rk_roll, opp_can_dbl ? 2 : 1));
                for (int ri = 0; ri < nr; ++ri) {
                    if (ri > 0 && ranked[size_t(ri)].gap > 1e-6f &&
                        (ri >= rk_roll || ranked[size_t(ri)].gap > cfg.reply_thresh3)) break;
                    sel_b[size_t(c)].push_back(rboards[size_t(ranked[size_t(ri)].idx)]);
                }
            }
            bool all_same = !any_empty && !sel_b[0].empty();
            if (all_same) {
                const auto& ref = sel_b[0];
                const size_t ksz = ref.size();
                for (int c = 1; c < n3 && all_same; ++c) {
                    const auto& cur = sel_b[size_t(c)];
                    if (cur.size() != ksz) { all_same = false; break; }
                    if (ksz == 1) {
                        if (!(cur[0] == ref[0])) all_same = false;
                    } else if (ksz == 2) {
                        if (!((cur[0] == ref[0] && cur[1] == ref[1]) || (cur[0] == ref[1] && cur[1] == ref[0])))
                            all_same = false;
                    } else {
                        for (size_t i = 0; i < ksz; ++i) {
                            bool found = false;
                            for (size_t j = 0; j < ksz; ++j) if (cur[i] == ref[j]) { found = true; break; }
                            if (!found) { all_same = false; break; }
                        }
                    }
                }
            }
            if (all_same && !opp_can_dbl) {
                roll_shared[r] = true;
                shared_nd[r] = sel_nd[0];
                shared_tk[r] = sel_tk[0];
            } else {
                for (int c = 0; c < n3; ++c) {
                    auto& dst = cr_opp_ids[size_t(c * 21 + r)];
                    dst.reserve(sel_b[size_t(c)].size());
                    for (const auto& rb : sel_b[size_t(c)]) dst.push_back(dedup_opp_.Insert(rb));
                }
            }
        }

        const int U_opp = int(dedup_opp_.unique_boards.size());
        if (int(opp_leaves_.size()) < U_opp) opp_leaves_.resize(static_cast<size_t>(U_opp));
        if (int(opp_hashes_.size()) < U_opp) opp_hashes_.resize(static_cast<size_t>(U_opp));
        if (int(opp_rstart_.size()) < U_opp) opp_rstart_.resize(static_cast<size_t>(U_opp));
        const CubeState my_tk_ci_s = opp_tk_ci.Flip();
        const bool my_can_dbl_nd_s = mover_ci.CanDouble();
        CubeState my_nd_dbl_ci_s = mover_ci;
        my_nd_dbl_ci_s.cube_value *= 2;
        my_nd_dbl_ci_s.owner = CubeOwner::OPPONENT;

        auto expand_opp_range = [&](int u0, int u1) {
            std::vector<Board> loc_my;
            loc_my.reserve(128);
            for (int u = u0; u < u1; ++u) {
                auto& lvs = opp_leaves_[size_t(u)];
                auto& hsh = opp_hashes_[size_t(u)];
                lvs.clear();
                hsh.clear();
                auto& rst = opp_rstart_[size_t(u)];
                const Board my_b2 = FlipBoard(dedup_opp_.unique_boards[size_t(u)]);
                if (CheckGameOver(my_b2) == 0) {
                    const bool my_race = IsRace(my_b2);
                    for (int r2 = 0; r2 < 21; ++r2) {
                        rst[r2] = int(lvs.size());
                        GenerateLegalMoves(my_b2, kDice21[r2].d1, kDice21[r2].d2, loc_my);
                        if (cfg.use_screen && screener) {
                            const bool dbl_r2 = (kDice21[r2].d1 == kDice21[r2].d2);
                            const int max_k3 = my_race
                                ? std::min(3, cfg.scr_max_3p)
                                : (dbl_r2 ? std::min(4, cfg.scr_max_3p) : cfg.scr_max_3p);
                            const int min_k3 = std::min(2, max_k3);
                            ScreenReplies(my_b2, mover_ci,
                                          opp_can_dbl ? &my_tk_ci_s : nullptr,
                                          loc_my, cfg.scr_margin_3p,
                                          min_k3, max_k3,
                                          my_can_dbl_nd_s ? &my_nd_dbl_ci_s : nullptr);
                        }
                        for (const auto& mb2 : loc_my) {
                            lvs.push_back(mb2);
                            hsh.push_back(HashBoard(mb2));
                        }
                    }
                    rst[21] = int(lvs.size());
                } else {
                    for (int r2 = 0; r2 <= 21; ++r2) rst[r2] = 0;
                }
            }
        };

        const int nt3 = (cfg.cpu_threads > 1 && U_opp >= 16) ? std::min(cfg.cpu_threads, 8) : 1;
        if (nt3 > 1) {
            PersistentCpuPool::Instance().Run(nt3, [&](int tid) {
                expand_opp_range((U_opp * tid) / nt3, (U_opp * (tid + 1)) / nt3);
            });
        } else {
            expand_opp_range(0, U_opp);
        }

        // Deterministic sequential Zobrist dedup over unique opp_post boards into dedup3_
        std::vector<int32_t> leaf3_slot;
        std::vector<BgEval> exact3_vals;
        leaf3_slot.reserve(size_t(U_opp * 21 * std::max(2, cfg.scr_max_3p)));
        std::vector<std::array<int, 22>> u_rstart(static_cast<size_t>(U_opp));
        for (int u = 0; u < U_opp; ++u) {
            const auto& lvs = opp_leaves_[size_t(u)];
            const auto& hsh = opp_hashes_[size_t(u)];
            const auto& rst = opp_rstart_[size_t(u)];
            auto& ur = u_rstart[size_t(u)];
            for (int r2 = 0; r2 < 21; ++r2) {
                ur[r2] = int(leaf3_slot.size());
                for (int k = rst[r2]; k < rst[r2 + 1]; ++k) {
                    const Board& mb2 = lvs[size_t(k)];
                    BgEval ex{};
                    if (EvalExactFast(mb2, bo, ex)) {
                        leaf3_slot.push_back(-1 - int32_t(exact3_vals.size()));
                        exact3_vals.push_back(ex);
                    } else {
                        leaf3_slot.push_back(dedup3_.InsertPreHashed(mb2, hsh[size_t(k)]));
                    }
                }
            }
            ur[21] = int(leaf3_slot.size());
        }

        const int U3 = int(dedup3_.unique_boards.size());
        if (profile) profile->chk_3ply_boards += U3;
        batch_out3_.resize(size_t(U3));
        if (U3 > 0) eval_batch_(dedup3_.unique_boards.data(), U3, batch_out3_.data());

        // Back up exact cubeful 3-ply equities ONCE per unique opp_post board!
        const bool my_can_dbl_nd = mover_ci.CanDouble();
        CubeState my_nd_dbl_ci = mover_ci;
        my_nd_dbl_ci.cube_value *= 2;
        my_nd_dbl_ci.owner = CubeOwner::OPPONENT;

        const CubeState my_tk_ci = opp_tk_ci.Flip(); // mover owns 2x cube after opp double+take
        const bool my_can_dbl_tk = opp_can_dbl && my_tk_ci.CanDouble();
        CubeState my_tk_dbl_ci = my_tk_ci;
        my_tk_dbl_ci.cube_value *= 2;
        my_tk_dbl_ci.owner = CubeOwner::OPPONENT;

        std::vector<float> opp_val_nd(static_cast<size_t>(U_opp), -1e9f);
        std::vector<float> opp_val_tk(static_cast<size_t>(U_opp), -1e9f);
        for (int u = 0; u < U_opp; ++u) {
            const Board my_b2 = FlipBoard(dedup_opp_.unique_boards[size_t(u)]);
            const int ov2 = CheckGameOver(my_b2);
            if (ov2 != 0) {
                opp_val_nd[size_t(u)] = -TerminalAwardEq(ov2, mover_ci);
                if (opp_can_dbl) opp_val_tk[size_t(u)] = -TerminalAwardEq(ov2, my_tk_ci);
                continue;
            }
            const auto& ur = u_rstart[size_t(u)];
            float my_nd = 0.0f, my_nd_tk = 0.0f;
            float my_tk = 0.0f, my_tk_tk = 0.0f;
            for (int r2 = 0; r2 < 21; ++r2) {
                float b_nd = -1e9f, b_nd_tk = -1e9f;
                float b_tk = -1e9f, b_tk_tk = -1e9f;
                for (int k = ur[r2]; k < ur[r2 + 1]; ++k) {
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
            opp_val_nd[size_t(u)] = -opt_my_nd;
            if (opp_can_dbl) {
                const float opt_my_tk = my_can_dbl_tk
                    ? CombineCubeDecision(my_tk, my_tk_tk, my_tk_ci).opt_equity : my_tk;
                opp_val_tk[size_t(u)] = -opt_my_tk;
            }
        }

        for (int c = 0; c < n3; ++c) {
            const Board opp_b = FlipBoard(out[size_t(c)].board);
            if (CheckGameOver(opp_b) != 0) continue;
            float nd_sum = 0.0f, tk_sum = 0.0f;
            for (int r = 0; r < 21; ++r) {
                float best_opp_nd = -1e9f, best_opp_tk = -1e9f;
                if (roll_shared[r]) {
                    best_opp_nd = shared_nd[r];
                    best_opp_tk = shared_tk[r];
                } else {
                    for (int32_t uid : cr_opp_ids[size_t(c * 21 + r)]) {
                        if (opp_val_nd[size_t(uid)] > best_opp_nd) best_opp_nd = opp_val_nd[size_t(uid)];
                        if (opp_can_dbl && opp_val_tk[size_t(uid)] > best_opp_tk) best_opp_tk = opp_val_tk[size_t(uid)];
                    }
                }
                nd_sum += kDice21[r].prob * best_opp_nd;
                if (opp_can_dbl) tk_sum += kDice21[r].prob * (2.0f * best_opp_tk);
            }
            const CubeDecision opp_cd = CombineCubeDecision(nd_sum, tk_sum, opp_ci);
            const float eq3 = -opp_cd.opt_equity;
            // Odd-even horizon damping: blend pure 3-ply with pure 2-ply equity when blend_3p > 0
            out[size_t(c)].equity = (cfg.blend_3p > 0.0f)
                ? ((1.0f - cfg.blend_3p) * eq3 + cfg.blend_3p * eq2_pure[size_t(c)])
                : eq3;
        }
        std::sort(out.begin(), out.begin() + n3, [](const MoveResult& a, const MoveResult& b) {
            return a.equity > b.equity;
        });
        if (profile) profile->chk_3ply_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t_3p0).count();
        return out;
    }

private:
    BatchFn eval_batch_;
    const ExactBearoffSolver* bearoff_ = nullptr;
    BatchBoardDedup dedup2_, dedup_opp_, dedup3_;
    std::vector<BgEval> batch_out2_, batch_out3_;
    std::vector<Board> cube2_rep_[21];
    std::vector<uint64_t> cube2_hash_[21];
    std::vector<std::vector<Board>> job_rep2_;
    std::vector<std::vector<uint64_t>> job_hash2_;
    std::vector<std::vector<Board>> opp_leaves_;
    std::vector<std::vector<uint64_t>> opp_hashes_;
    std::vector<std::array<int, 22>> opp_rstart_;
    bool cube_cache_valid_ = false;
    Board cube_cache_board_{};
    int cube_cache_rstart_[22]{};
    std::vector<Board>   cube_cache_moves_;
    std::vector<int32_t> cube_cache_slots_;
    std::vector<BgEval>  cube_cache_exact_;
};

} // namespace cirno9bg
