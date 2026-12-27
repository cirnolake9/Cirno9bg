// =============================================================================
// Cirno9bg vs Open Sage Stage 13 — Rules Verifier, Zero-Leak Dataset Builder,
// Held-Out Rollout Scorer, DAgger 2P Relabeler, and Mirrored-Dice H2H Arena
//
// Links BOTH Cirno9bg (CPU + Apple Silicon Metal 3.1 GPU) and Open Sage Stage 13
// (bgsage/build_arm64/libbgbot_lib.a) in one native ARM64 binary!
// =============================================================================
#include "backgammon.h"
#include "cirno9bg_bearoff.h"
#include "cirno9bg_cpu_ref.h"
#include "cirno9bg_search.h"
#include "cirno9bg_metal_engine.h"

#include "bgbot/bearoff.h"
#include "bgbot/board.h"
#include "bgbot/cube.h"
#include "bgbot/direct_cubeful.h"
#include "bgbot/moves.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace cirno9bg;

static std::string kSageRoot = "../bgsage";

static inline bgbot::Board ToSageBoard(const Board& b) {
    bgbot::Board sb{};
    for (int i = 0; i < 26; ++i) sb[size_t(i)] = b[size_t(i)];
    return sb;
}

static inline Board FromSageBoard(const bgbot::Board& sb) {
    Board b{};
    for (int i = 0; i < 26; ++i) b[size_t(i)] = sb[size_t(i)];
    return b;
}

static inline bgbot::CubeInfo MakeSageCube(int val, bgbot::CubeOwner own, bool jac, int max_c = 1024) {
    bgbot::CubeInfo ci{};
    ci.cube_value = val;
    ci.owner = own;
    ci.jacoby = jac;
    ci.beaver = false;
    ci.max_cube_value = max_c;
    return ci;
}

static inline bgbot::CubeInfo ToSageCube(const CubeState& c) {
    const auto own = (c.owner == CubeOwner::CENTERED) ? bgbot::CubeOwner::CENTERED
                   : (c.owner == CubeOwner::PLAYER)   ? bgbot::CubeOwner::PLAYER
                                                      : bgbot::CubeOwner::OPPONENT;
    return MakeSageCube(c.cube_value, own, c.jacoby, c.max_cube);
}

// Compact binary record for zero-overhead PyTorch MPS training (.l0bin)
#pragma pack(push, 1)
struct L0BinRecord {
    float    df[kNodes * kHopfFeats]; // 468 floats
    uint32_t gmask_lo[kNodes];        // low 32 bits of gmask[i]
    uint32_t gmask_hi[kNodes];        // high 32 bits of gmask[i]
    float    phi[kPhaseDim];          // 32 floats
    uint8_t  omask[6];                // physical outcome masks
    uint8_t  has_cf;
    uint8_t  pad0;
    uint32_t blot_mask;
    float    probs5[5];
    float    t6[6];
    float    t_eq;
    float    cf[4];
    float    weight;
};
#pragma pack(pop)

struct BinaryBgHeader {
    uint32_t magic = 0x31443943u; // "C9D1"
    uint32_t version = 1u;
    uint32_t count = 0u;
    uint32_t flags = 0u;
};

static void SaveDatasets(const std::string& prefix, const std::vector<BgTrainSample>& ds, int threads) {
    // 1. Save .c9d for C++/CUDA trainer
    {
        std::ofstream f(prefix + ".c9d", std::ios::binary);
        BinaryBgHeader hdr{};
        hdr.count = uint32_t(ds.size());
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(ds.data()), ds.size() * sizeof(BgTrainSample));
    }
    // 2. Precompute Layer-0 features in parallel and save .l0bin for PyTorch MPS trainer
    std::vector<L0BinRecord> recs(ds.size());
    const int N = int(ds.size());
    const int nt = std::max(1, std::min(threads, 8));
    std::vector<std::thread> workers;
    auto worker = [&](int tid) {
        const int i0 = (N * tid) / nt;
        const int i1 = (N * (tid + 1)) / nt;
        for (int i = i0; i < i1; ++i) {
            const auto& s = ds[size_t(i)];
            auto& r = recs[size_t(i)];
            Layer0BgOut l0;
            RunLayer0Bg(s.board, l0);
            std::memcpy(r.df, l0.df, sizeof(r.df));
            for (int k = 0; k < kNodes; ++k) {
                r.gmask_lo[k] = uint32_t(l0.gmask[k] & 0xFFFFFFFFULL);
                r.gmask_hi[k] = uint32_t(l0.gmask[k] >> 32);
            }
            std::memcpy(r.phi, l0.phi, sizeof(r.phi));
            std::memcpy(r.omask, l0.outcome_mask, 6);
            r.has_cf = s.has_cf;
            r.pad0 = 0;
            uint32_t bm = 0u;
            for (int pt = 1; pt <= 24; ++pt) if (s.board[pt] == 1 || s.board[pt] == -1) bm |= (1u << pt);
            r.blot_mask = bm;
            std::memcpy(r.probs5, s.probs, sizeof(r.probs5));
            Probs5To6(s.probs, l0.outcome_mask, r.t6);
            r.t_eq = (2.0f * s.probs[0] - 1.0f) + (s.probs[1] - s.probs[3]) + (s.probs[2] - s.probs[4]);
            std::memcpy(r.cf, s.cf, sizeof(r.cf));
            r.weight = s.weight;
        }
    };
    for (int t = 1; t < nt; ++t) workers.emplace_back(worker, t);
    worker(0);
    for (auto& w : workers) w.join();

    std::ofstream f(prefix + ".l0bin", std::ios::binary);
    uint32_t hdr[4] = {0x314C3943u, 1u, uint32_t(recs.size()), uint32_t(sizeof(L0BinRecord))};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(recs.data()), recs.size() * sizeof(L0BinRecord));
    std::printf("Saved %zu samples -> %s.c9d & %s.l0bin (%.1f MB)\n",
                ds.size(), prefix.c_str(), prefix.c_str(),
                double(recs.size() * sizeof(L0BinRecord)) / (1024.0 * 1024.0));
}

static bool LoadRolloutFile(const std::string& path, std::vector<BgTrainSample>& out,
                            int max_rows = -1, float weight = 1.0f, uint32_t seed = 123u) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "Cannot open %s\n", path.c_str()); return false; }
    std::vector<BgTrainSample> tmp;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        BgTrainSample smp{};
        int b_int[26];
        float p[5];
        int n = std::sscanf(line.c_str(),
            "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %f %f %f %f %f",
            &b_int[0],  &b_int[1],  &b_int[2],  &b_int[3],  &b_int[4],  &b_int[5],
            &b_int[6],  &b_int[7],  &b_int[8],  &b_int[9],  &b_int[10], &b_int[11],
            &b_int[12], &b_int[13], &b_int[14], &b_int[15], &b_int[16], &b_int[17],
            &b_int[18], &b_int[19], &b_int[20], &b_int[21], &b_int[22], &b_int[23],
            &b_int[24], &b_int[25], &p[0], &p[1], &p[2], &p[3], &p[4]);
        if (n != 31) continue;
        for (int i = 0; i < 26; ++i) smp.board[size_t(i)] = static_cast<int8_t>(b_int[i]);
        for (int i = 0; i < 5; ++i) smp.probs[i] = std::clamp(p[i], 0.0f, 1.0f);
        smp.has_cf = 0;
        smp.weight = weight;
        tmp.push_back(smp);
    }
    if (max_rows > 0 && int(tmp.size()) > max_rows) {
        std::mt19937 rng(seed);
        std::shuffle(tmp.begin(), tmp.end(), rng);
        tmp.resize(size_t(max_rows));
    }
    out.insert(out.end(), tmp.begin(), tmp.end());
    return true;
}

// Query Open Sage Stage 13 direct cubeful 4-state targets for a post-move board b
// (where mover = +checkers just moved and opp_b = flip(b) is on roll!)
static inline void LabelWithSage1P(const bgbot::DirectCubefulEngine& sage,
                                   BgTrainSample& smp, bool also_replace_probs = false,
                                   float prob_blend_sage = 0.0f) {
    const bgbot::Board opp_b = bgbot::flip(ToSageBoard(smp.board));
    bgbot::CubeInfo c0 = MakeSageCube(1, bgbot::CubeOwner::CENTERED, false);
    bgbot::CubeInfo c1 = MakeSageCube(1, bgbot::CubeOwner::CENTERED, true);
    bgbot::CubeInfo c2 = MakeSageCube(2, bgbot::CubeOwner::OPPONENT, false);
    bgbot::CubeInfo c3 = MakeSageCube(2, bgbot::CubeOwner::PLAYER,   false);

    auto d0 = sage.evaluate_cube_1ply(opp_b, c0, also_replace_probs || prob_blend_sage > 0.0f);
    auto d1 = sage.evaluate_cube_1ply(opp_b, c1, false);
    auto d2 = sage.evaluate_cube_1ply(opp_b, c2, false);
    auto d3 = sage.evaluate_cube_1ply(opp_b, c3, false);

    smp.cf[0] = -d0.optimal_equity;
    smp.cf[1] = -d1.optimal_equity;
    smp.cf[2] = -d2.optimal_equity;
    smp.cf[3] = -d3.optimal_equity;
    smp.has_cf = 1;

    if ((also_replace_probs || prob_blend_sage > 0.0f) && d0.has_cubeless) {
        float sp5[5] = {
            1.0f - d0.probs[0], d0.probs[3], d0.probs[4], d0.probs[1], d0.probs[2]
        };
        if (also_replace_probs) {
            for (int k = 0; k < 5; ++k) smp.probs[k] = sp5[k];
        } else {
            for (int k = 0; k < 5; ++k) smp.probs[k] = (1.0f - prob_blend_sage) * smp.probs[k] + prob_blend_sage * sp5[k];
        }
    }
}

// Query Open Sage Stage 13 2-PLY (super-teacher!) for post-move board b!
static inline void LabelWithSage2P(const bgbot::DirectCubefulEngine& sage, BgTrainSample& smp) {
    const bgbot::Board opp_b = bgbot::flip(ToSageBoard(smp.board));
    bgbot::CubeInfo c0 = MakeSageCube(1, bgbot::CubeOwner::CENTERED, false);
    bgbot::CubeInfo c1 = MakeSageCube(1, bgbot::CubeOwner::CENTERED, true);
    bgbot::CubeInfo c2 = MakeSageCube(2, bgbot::CubeOwner::OPPONENT, false);
    bgbot::CubeInfo c3 = MakeSageCube(2, bgbot::CubeOwner::PLAYER,   false);

    auto d0 = sage.evaluate_cube_nply(opp_b, c0, 2, true,  1);
    auto d1 = sage.evaluate_cube_nply(opp_b, c1, 2, false, 1);
    auto d2 = sage.evaluate_cube_nply(opp_b, c2, 2, false, 1);
    auto d3 = sage.evaluate_cube_nply(opp_b, c3, 2, false, 1);

    smp.cf[0] = -d0.optimal_equity;
    smp.cf[1] = -d1.optimal_equity;
    smp.cf[2] = -d2.optimal_equity;
    smp.cf[3] = -d3.optimal_equity;
    smp.has_cf = 1;
    if (d0.has_cubeless) {
        smp.probs[0] = 1.0f - d0.probs[0];
        smp.probs[1] = d0.probs[3];
        smp.probs[2] = d0.probs[4];
        smp.probs[3] = d0.probs[1];
        smp.probs[4] = d0.probs[2];
    }
}

// -----------------------------------------------------------------------------
// Mode 1: Verify Rules, Movegen, Bearoff & Rollout POV Bit-for-Bit vs Open Sage
// -----------------------------------------------------------------------------
static int CmdVerifyRules(const bgbot::DirectCubefulEngine& sage, const ExactBearoffSolver& bo) {
    std::printf("================================================================================\n");
    std::printf("VERIFYING CIRNO9BG RULES, MOVEGEN, BEAROFF & ROLLOUT POV VS OPEN SAGE\n");

    // 1. Movegen + Rules parity over 2,000 game states
    std::mt19937 rng(20261226u);
    int move_err = 0, rule_err = 0, states = 0;
    std::vector<Board> cmvs;
    std::vector<bgbot::Board> smvs;
    for (int g = 0; g < 60 && states < 2000; ++g) {
        Board b = kStartingBoard;
        for (int t = 0; t < 80 && states < 2000; ++t) {
            const bgbot::Board sb = ToSageBoard(b);
            const int co = CheckGameOver(b);
            const int so = static_cast<int>(bgbot::check_game_over(sb));
            if (co != so) ++rule_err;
            if (IsRace(b) != bgbot::is_race(sb)) ++rule_err;
            if (co != 0) break;

            const int d1 = int(rng() % 6) + 1, d2 = int(rng() % 6) + 1;
            GenerateLegalMoves(b, d1, d2, cmvs);
            smvs.clear();
            bgbot::possible_boards_unsorted(sb, d1, d2, smvs);
            if (cmvs.size() != smvs.size()) {
                ++move_err;
            } else {
                std::unordered_set<uint64_t> sh;
                for (const auto& m : smvs) sh.insert(HashBoard(FromSageBoard(m)));
                for (const auto& m : cmvs) if (!sh.count(HashBoard(m))) { ++move_err; break; }
            }
            b = FlipBoard(cmvs[rng() % cmvs.size()]);
            ++states;
        }
    }
    std::printf("  [Movegen & Rules Parity] %d states | move_err=%d | rule_err=%d -> [%s]\n",
                states, move_err, rule_err, (move_err == 0 && rule_err == 0) ? "PASS" : "FAIL");

    // 2. Bearoff solver parity against Open Sage's bearoff_1sided.db
    bgbot::BearoffDB sage_bo;
    const bool bo_loaded = sage_bo.load(std::string(kSageRoot) + "/data/bearoff_1sided.db");
    double max_bo_err = 0.0;
    int bo_checked = 0;
    if (bo_loaded) {
        for (int k = 0; k < 500; ++k) {
            Board b{};
            int mc = int(rng() % 15) + 1, oc = int(rng() % 15) + 1;
            for (int c = 0; c < mc; ++c) b[size_t(1 + rng() % 6)] += 1;
            for (int c = 0; c < oc; ++c) b[size_t(19 + rng() % 6)] -= 1;
            float cp[5];
            bo.LookupProbs(b, true, cp);
            auto sp = sage_bo.lookup_probs(ToSageBoard(b), true);
            for (int j = 0; j < 5; ++j) max_bo_err = std::max(max_bo_err, std::fabs(double(cp[j]) - double(sp[j])));
            ++bo_checked;
        }
        std::printf("  [Bearoff Exact Parity  ] %d bearoff boards | max|dProb|=%.2e -> [%s]\n",
                    bo_checked, max_bo_err, max_bo_err < 1e-3 ? "PASS" : "FAIL");
    }

    // 3. Rollout file POV empirical check (post-move vs pre-roll)
    std::vector<BgTrainSample> sample;
    LoadRolloutFile(std::string(kSageRoot) + "/data/pasko-benchmark-rollout", sample, 500);
    double mae_post = 0.0, mae_pre = 0.0;
    bgbot::CubeInfo c0 = MakeSageCube(1, bgbot::CubeOwner::CENTERED, false);
    for (const auto& s : sample) {
        const double t_eq = (2.0 * s.probs[0] - 1.0) + (s.probs[1] - s.probs[3]) + (s.probs[2] - s.probs[4]);
        const bgbot::Board sb = ToSageBoard(s.board);
        auto d_post = sage.evaluate_cube_1ply(bgbot::flip(sb), c0, true);
        auto d_pre  = sage.evaluate_cube_1ply(sb, c0, true);
        mae_post += std::fabs(-double(d_post.cubeless_equity) - t_eq);
        mae_pre  += std::fabs(+double(d_pre.cubeless_equity)  - t_eq);
    }
    mae_post /= double(sample.size());
    mae_pre  /= double(sample.size());
    std::printf("  [Rollout POV Check     ] 500 pasko-bench | MAE(post-move)=%.4f | MAE(pre-roll)=%.4f -> %s\n",
                mae_post, mae_pre, (mae_post < mae_pre) ? "POST-MOVE CONFIRMED" : "WARNING: PRE-ROLL!");
    return (move_err == 0 && rule_err == 0 && max_bo_err < 1e-3 && mae_post < mae_pre) ? 0 : 1;
}

// -----------------------------------------------------------------------------
// Mode 2: Build Zero-Leak Dataset (Rollout + Open Sage 1P/2P Self-Play + Cubeful)
// -----------------------------------------------------------------------------
static int CmdBuildDataset(const bgbot::DirectCubefulEngine& sage,
                           const std::string& out_train, const std::string& out_val,
                           int n_selfplay, int threads) {
    const std::string data_dir = std::string(kSageRoot) + "/data/";

    // 1. Build Zero-Leak Firewall from ALL *-benchmark-rollout files!
    const std::vector<std::string> bench_files = {
        "pasko-benchmark-rollout",
        "s11-att-race-benchmark-rollout",
        "s11-purerace-benchmark-rollout",
        "player-backgame-benchmark-rollout",
        "opponent-backgame-benchmark-rollout",
        "pasko-player-backgame-benchmark-rollout",
        "pasko-opponent-backgame-benchmark-rollout",
        "pasko-gated-player-backgame-benchmark-rollout",
        "pasko-gated-opponent-backgame-benchmark-rollout"
    };
    std::unordered_set<uint64_t> leak_hashes;
    std::vector<BgTrainSample> val_ds;
    for (const auto& bf : bench_files) {
        std::vector<BgTrainSample> tmp;
        LoadRolloutFile(data_dir + bf, tmp);
        for (const auto& s : tmp) {
            const uint64_t h = HashBoard(s.board);
            leak_hashes.insert(h);
            leak_hashes.insert(HashBoard(FlipBoard(s.board)));
        }
        // Put balanced 2,000/file from core benchmark sets into val_ds
        if (bf == "pasko-benchmark-rollout" || bf == "s11-att-race-benchmark-rollout" ||
            bf == "s11-purerace-benchmark-rollout" || bf == "player-backgame-benchmark-rollout" ||
            bf == "opponent-backgame-benchmark-rollout") {
            const int take = std::min<int>(2000, int(tmp.size()));
            val_ds.insert(val_ds.end(), tmp.begin(), tmp.begin() + take);
        }
    }
    std::printf("Zero-Leak Firewall: %zu benchmark board hashes blocked | Val set = %zu positions\n",
                leak_hashes.size(), val_ds.size());

    // 2. Load diverse non-benchmark rollout training sets!
    struct SrcSpec { std::string file; int cap; float weight; };
    const std::vector<SrcSpec> train_srcs = {
        {"pasko-train-rollout",                        99566, 1.3f},
        {"s11-bg-containment-general-rollout",         70000, 1.0f},
        {"s11-att-race-general-rollout",               55000, 1.1f},
        {"s11-purerace-general-rollout",               55000, 1.0f},
        {"s11-att-race-rollout",                       25000, 1.0f},
        {"s11-purerace-rollout",                       35000, 1.0f},
        {"player-backgame-train-rollout",              20000, 0.9f},
        {"opponent-backgame-train-rollout",            20000, 0.9f},
        {"pasko-player-backgame-train-rollout",        15000, 0.9f},
        {"pasko-opponent-backgame-train-rollout",      15000, 0.9f},
        {"s11-bg-containment-rollout",                 15000, 0.9f},
        {"s11-bg-deep-exit-rollout",                   10000, 0.9f},
        {"s11-bg-middle-exit-rollout",                 10000, 0.9f},
        {"s11-bg-snake-broad-rollout",                 10000, 0.9f},
    };
    std::vector<BgTrainSample> raw_train;
    raw_train.reserve(550000);
    for (const auto& src : train_srcs) {
        LoadRolloutFile(data_dir + src.file, raw_train, src.cap, src.weight, 20261226u);
    }

    // Deduplicate rollout boards & enforce zero-leak firewall
    std::unordered_set<uint64_t> seen;
    seen.reserve(raw_train.size() * 2);
    std::vector<BgTrainSample> train_ds;
    train_ds.reserve(raw_train.size() + size_t(n_selfplay));
    int blocked = 0;
    for (const auto& s : raw_train) {
        if (CheckGameOver(s.board) != 0) continue;
        const uint64_t h = HashBoard(s.board);
        if (leak_hashes.count(h)) { ++blocked; continue; }
        if (seen.insert(h).second) train_ds.push_back(s);
    }
    std::printf("Rollout corpus: %zu unique non-leak positions (%d firewall-blocked)\n", train_ds.size(), blocked);

    // 3. Label all rollout train + val positions with Open Sage Stage 13 cubeful 4-state equities on 8 threads!
    auto label_all = [&](std::vector<BgTrainSample>& vec, const char* tag) {
        const auto t0 = std::chrono::steady_clock::now();
        const int N = int(vec.size());
        const int nt = std::max(1, std::min(threads, 8));
        std::vector<std::thread> workers;
        auto fn = [&](int tid) {
            const int i0 = (N * tid) / nt;
            const int i1 = (N * (tid + 1)) / nt;
            for (int i = i0; i < i1; ++i) LabelWithSage1P(sage, vec[size_t(i)], false, 0.0f);
        };
        for (int t = 1; t < nt; ++t) workers.emplace_back(fn, t);
        fn(0);
        for (auto& w : workers) w.join();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("Labeled %d %s positions with Open Sage Stage 13 cubeful targets in %.1fs\n", N, tag, sec);
    };
    label_all(train_ds, "train-rollout");
    label_all(val_ds,   "val-benchmark");

    // 4. Generate real-game trajectories via Open Sage Stage 13 (opening + midgame + endgame coverage!)
    if (n_selfplay > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        const int nt = std::max(1, std::min(threads, 8));
        std::vector<std::vector<BgTrainSample>> tls(static_cast<size_t>(nt));
        std::vector<std::thread> workers;
        auto gen_fn = [&](int tid) {
            const int target = (n_selfplay + nt - 1) / nt;
            std::mt19937 rng(10000u + uint32_t(tid) * 7919u);
            std::uniform_int_distribution<int> die(1, 6);
            std::uniform_real_distribution<float> uni(0.0f, 1.0f);
            bgbot::CubeInfo ci = MakeSageCube(1, bgbot::CubeOwner::CENTERED, true);
            auto& out = tls[size_t(tid)];
            out.reserve(size_t(target));
            while (int(out.size()) < target) {
                bgbot::Board b = bgbot::STARTING_BOARD;
                int d1 = die(rng), d2 = die(rng);
                while (d1 == d2) { d1 = die(rng); d2 = die(rng); }
                for (int ply = 0; ply < 160 && int(out.size()) < target; ++ply) {
                    auto mvs = sage.evaluate_checker_1ply(b, d1, d2, ci, false);
                    if (mvs.empty()) break;
                    // Slight opening/midgame exploration (top-2 or top-3) so we learn blunder boundaries!
                    int pick = 0;
                    if (ply < 8 && mvs.size() > 1 && uni(rng) < 0.25f) pick = int(rng() % std::min<size_t>(3, mvs.size()));
                    else if (mvs.size() > 1 && uni(rng) < 0.08f) pick = 1;

                    // Record chosen post-move AND occasionally a close runner-up candidate (distills move ranking!)
                    auto record_board = [&](const bgbot::Board& post_sb, float wt) {
                        Board cb = FromSageBoard(post_sb);
                        if (CheckGameOver(cb) != 0 || IsBearoff(cb)) return;
                        BgTrainSample smp{};
                        smp.board = cb;
                        smp.weight = wt;
                        LabelWithSage1P(sage, smp, true, 0.0f);
                        out.push_back(smp);
                    };
                    record_board(mvs[size_t(pick)].board, 1.25f);
                    if (mvs.size() > 1 && uni(rng) < 0.35f && int(out.size()) < target) {
                        const int alt = (pick == 0) ? 1 : 0;
                        record_board(mvs[size_t(alt)].board, 1.15f);
                    }
                    b = bgbot::flip(mvs[size_t(pick)].board);
                    if (bgbot::check_game_over(b) != bgbot::GameResult::NOT_OVER) break;
                    d1 = die(rng); d2 = die(rng);
                }
            }
        };
        for (int t = 1; t < nt; ++t) workers.emplace_back(gen_fn, t);
        gen_fn(0);
        for (auto& w : workers) w.join();

        int added = 0;
        for (const auto& v : tls) {
            for (const auto& s : v) {
                const uint64_t h = HashBoard(s.board);
                if (leak_hashes.count(h)) continue;
                if (seen.insert(h).second) { train_ds.push_back(s); ++added; }
            }
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("Generated %d unique real-game + runner-up positions (Sage Stage 13 labeled) in %.1fs\n", added, sec);
    }

    // Shuffle training dataset deterministically
    std::mt19937 shuf_rng(20261226u);
    std::shuffle(train_ds.begin(), train_ds.end(), shuf_rng);

    SaveDatasets(out_train, train_ds, threads);
    SaveDatasets(out_val,   val_ds,   threads);
    return 0;
}

// -----------------------------------------------------------------------------
// Mode 3: DAgger 2P Super-Teacher Relabeling on Cirno9bg vs Open Sage Games!
// -----------------------------------------------------------------------------
static int CmdDagger(const bgbot::DirectCubefulEngine& sage, const ExactBearoffSolver& bo,
                     const std::string& ckpt, const std::string& out_prefix,
                     int n_games, bool use_metal, int threads, uint32_t dagger_seed) {
    CirnoSpec sp;
    std::vector<float> P;
    sp = LoadCkpt(ckpt, P);

    CirnoCpuModel cpu_m;
    cpu_m.Init(sp, P);
    CirnoMetalEngine metal;
    if (use_metal && !metal.Init(sp, P, 8192)) {
        std::fprintf(stderr, "Metal init failed; falling back to CPU.\n");
        use_metal = false;
    }
    CirnoSearchEngine cirno_search(
        [&](const Board* b, int n, BgEval* o) {
            if (use_metal && n >= 48) metal.EvalBatch(b, n, o, &bo);
            else EvalBatchCpu(cpu_m, &bo, b, n, o, threads);
        }, &bo);

    // Load firewall
    const std::string data_dir = std::string(kSageRoot) + "/data/";
    std::unordered_set<uint64_t> leak_hashes;
    for (const char* bf : {"pasko-benchmark-rollout", "s11-att-race-benchmark-rollout",
                           "s11-purerace-benchmark-rollout", "player-backgame-benchmark-rollout",
                           "opponent-backgame-benchmark-rollout"}) {
        std::vector<BgTrainSample> tmp;
        LoadRolloutFile(data_dir + bf, tmp);
        for (const auto& s : tmp) {
            leak_hashes.insert(HashBoard(s.board));
            leak_hashes.insert(HashBoard(FlipBoard(s.board)));
        }
    }

    std::unordered_set<uint64_t> seen;
    std::vector<Board> harvested;
    std::mt19937 rng(dagger_seed);
    std::uniform_int_distribution<int> die(1, 6);
    SearchConfig cfg1; cfg1.ply = 1;

    std::printf("DAgger (seed=%u): Playing %d cubeful training games (Cirno9bg vs Open Sage 1P) to harvest disagreements & 2-ply leaves...\n",
                dagger_seed, n_games);
    std::vector<Board> tmp_replies;
    for (int g = 0; g < n_games; ++g) {
        Board b = kStartingBoard;
        CubeState ci{1, CubeOwner::CENTERED, true, false, 1024};
        int d1 = die(rng), d2 = die(rng);
        while (d1 == d2) { d1 = die(rng); d2 = die(rng); }
        bool cirno_turn = (g % 2 == 0);
        for (int turn = 0; turn < 180; ++turn) {
            // Live cube transitions so harvested trajectories cover owned-cube / redouble / post-take positions!
            if (turn > 0 && ci.CanDouble()) {
                auto sd = sage.evaluate_cube_1ply(ToSageBoard(b), ToSageCube(ci), false);
                if (sd.should_double) {
                    if (!sd.should_take) {
                        // Still harvest the pre-double board before ending game!
                        Board post_b = FlipBoard(b);
                        if (CheckGameOver(post_b) == 0 && !IsBearoff(post_b)) {
                            uint64_t h = HashBoard(post_b);
                            if (!leak_hashes.count(h) && seen.insert(h).second) harvested.push_back(post_b);
                        }
                        break;
                    }
                    ci.cube_value *= 2;
                    ci.owner = CubeOwner::OPPONENT;
                }
            }
            const bgbot::Board sb = ToSageBoard(b);
            auto smvs = sage.evaluate_checker_1ply(sb, d1, d2, ToSageCube(ci), false);
            auto cmvs = cirno_search.EvaluateChecker(b, d1, d2, ci, cfg1);
            if (smvs.empty() || cmvs.empty()) break;

            Board best_sage = FromSageBoard(smvs[0].board);
            Board best_cirno = cmvs[0].board;
            auto add_b = [&](const Board& cand) {
                if (CheckGameOver(cand) != 0 || IsBearoff(cand)) return;
                uint64_t h = HashBoard(cand);
                if (!leak_hashes.count(h) && seen.insert(h).second) harvested.push_back(cand);
            };
            // Always harvest disagreements (both Sage's pick AND Cirno's erroneous pick + a 2-ply reply leaf!)
            if (HashBoard(best_sage) != HashBoard(best_cirno)) {
                add_b(best_sage);
                add_b(best_cirno);
                // Harvest an opponent reply leaf of Cirno's erroneous pick (kills 2-ply optimizer's curse!)
                const Board opp_err = FlipBoard(best_cirno);
                if (CheckGameOver(opp_err) == 0 && !IsBearoff(opp_err)) {
                    const int rd1 = die(rng), rd2 = die(rng);
                    auto ormvs = cirno_search.EvaluateChecker(opp_err, rd1, rd2, ci.Flip(), cfg1);
                    if (!ormvs.empty()) add_b(ormvs[0].board);
                }
            } else if ((rng() % 10) < 2) {
                add_b(best_sage);
            }
            const Board chosen = cirno_turn ? best_cirno : best_sage;
            b = FlipBoard(chosen);
            ci = ci.Flip();
            if (CheckGameOver(b) != 0) break;
            cirno_turn = !cirno_turn;
            d1 = die(rng); d2 = die(rng);
        }
    }
    std::printf("Harvested %zu unique disagreement/trajectory boards. Labeling with Open Sage 2P super-teacher...\n",
                harvested.size());

    std::vector<BgTrainSample> ds(harvested.size());
    const int N = int(harvested.size());
    const int nt = std::max(1, std::min(threads, 8));
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    auto fn = [&](int tid) {
        const int i0 = (N * tid) / nt;
        const int i1 = (N * (tid + 1)) / nt;
        for (int i = i0; i < i1; ++i) {
            ds[size_t(i)].board = harvested[size_t(i)];
            ds[size_t(i)].weight = 1.5f;
            LabelWithSage2P(sage, ds[size_t(i)]);
        }
    };
    for (int t = 1; t < nt; ++t) workers.emplace_back(fn, t);
    fn(0);
    for (auto& w : workers) w.join();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("2P Super-Teacher labeled %d positions in %.1fs (%.0f pos/s)\n", N, sec, double(N) / sec);
    SaveDatasets(out_prefix, ds, threads);
    return 0;
}

// -----------------------------------------------------------------------------
// Mode 4: Held-Out Benchmark Rollout Evaluation (Cirno9bg vs Open Sage Stage 13)
// -----------------------------------------------------------------------------
static int CmdEvalBench(const bgbot::DirectCubefulEngine& sage, const ExactBearoffSolver& bo,
                        const std::string& ckpt, bool use_metal, int threads) {
    CirnoSpec sp;
    std::vector<float> P;
    sp = LoadCkpt(ckpt, P);
    CirnoCpuModel cpu_m; cpu_m.Init(sp, P);
    CirnoMetalEngine metal;
    if (use_metal && !metal.Init(sp, P, 8192)) use_metal = false;

    const std::string data_dir = std::string(kSageRoot) + "/data/";
    const std::vector<std::string> files = {
        "pasko-benchmark-rollout",
        "s11-att-race-benchmark-rollout",
        "s11-purerace-benchmark-rollout",
        "player-backgame-benchmark-rollout",
        "opponent-backgame-benchmark-rollout"
    };
    std::printf("================================================================================\n");
    std::printf("HELD-OUT BENCHMARK ROLLOUT SCORECARD [%s | %d params]\n", sp.name.c_str(), sp.total_params);
    std::printf("  %-36s | %-12s | %-12s | %-10s\n", "Benchmark (1-ply cubeless ER mpips)", "Cirno9bg ER", "Sage S13 ER", "CF MAE");
    std::printf("  -------------------------------------+--------------+--------------+-----------\n");

    bgbot::CubeInfo c0 = MakeSageCube(1, bgbot::CubeOwner::CENTERED, false);
    for (const auto& fn : files) {
        std::vector<BgTrainSample> ds;
        LoadRolloutFile(data_dir + fn, ds, 5000);
        std::vector<Board> bs(ds.size());
        for (size_t i = 0; i < ds.size(); ++i) bs[i] = ds[i].board;
        std::vector<BgEval> ce(ds.size());
        if (use_metal) metal.EvalBatch(bs.data(), int(bs.size()), ce.data(), &bo);
        else EvalBatchCpu(cpu_m, &bo, bs.data(), int(bs.size()), ce.data(), threads);

        double err_c = 0.0, err_s = 0.0, err_cf = 0.0;
        for (size_t i = 0; i < ds.size(); ++i) {
            const double t_eq = (2.0 * ds[i].probs[0] - 1.0) + (ds[i].probs[1] - ds[i].probs[3]) + (ds[i].probs[2] - ds[i].probs[4]);
            err_c += std::fabs(double(ce[i].cl_equity) - t_eq);
            auto sd = sage.evaluate_cube_1ply(bgbot::flip(ToSageBoard(ds[i].board)), c0, true);
            err_s += std::fabs(-double(sd.cubeless_equity) - t_eq);
            err_cf += std::fabs(double(ce[i].cf[0]) - (-double(sd.optimal_equity)));
        }
        const double n = double(ds.size());
        std::printf("  %-36s | %7.2f mp   | %7.2f mp   | %.4f\n",
                    fn.c_str(), 1000.0 * err_c / n, 1000.0 * err_s / n, err_cf / n);
    }
    return 0;
}

// -----------------------------------------------------------------------------
// Mode 5: Live Mirrored-Dice Head-to-Head Money Arena vs Open Sage Stage 13
// -----------------------------------------------------------------------------
struct SingleGameRes {
    int cirno_pts = 0;  // signed money points for Cirno9bg (+1/+2/+3 * cube or negative)
    int cirno_moves = 0, sage_moves = 0;
    double cirno_ms = 0.0, sage_ms = 0.0;
    int cube_doubles = 0;
};

template <typename SearchT>
static SingleGameRes PlayOneGame(
    SearchT& cirno, const SearchConfig& c_cfg,
    const bgbot::DirectCubefulEngine& sage, int sage_ply, int sage_threads,
    const std::vector<std::pair<int, int>>& dice_stream,
    bool cirno_starts, bool cubeful)
{
    SingleGameRes res{};
    Board b = kStartingBoard;
    CubeState ci{};
    ci.cube_value = 1;
    ci.owner = CubeOwner::CENTERED;
    ci.jacoby = cubeful;
    ci.beaver = false;
    ci.max_cube = cubeful ? 1024 : 1;

    bool cirno_to_move = cirno_starts;
    size_t roll_idx = 0;

    for (int turn = 0; turn < 400; ++turn) {
        // 1. Pre-roll Cube Decision (only after opening roll, if cubeful and player can double)
        if (cubeful && turn > 0 && ci.CanDouble()) {
            bool do_double = false;
            if (cirno_to_move) {
                auto t0 = std::chrono::steady_clock::now();
                auto cd = cirno.EvaluateCube(b, ci, c_cfg.ply);
                res.cirno_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                do_double = cd.should_double;
            } else {
                auto t0 = std::chrono::steady_clock::now();
                const bgbot::Board sb = ToSageBoard(b);
                const bgbot::CubeInfo sci = ToSageCube(ci);
                auto cd = (sage_ply <= 1)
                    ? sage.evaluate_cube_1ply(sb, sci, false)
                    : sage.evaluate_cube_nply(sb, sci, sage_ply, false, sage_threads);
                res.sage_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                do_double = cd.should_double;
            }

            if (do_double) {
                ++res.cube_doubles;
                bool opp_takes = true;
                if (cirno_to_move) {
                    // Open Sage responds to Cirno's double
                    auto t0 = std::chrono::steady_clock::now();
                    const bgbot::Board sb = ToSageBoard(b);
                    const bgbot::CubeInfo sci = ToSageCube(ci);
                    auto cd = (sage_ply <= 1)
                        ? sage.evaluate_cube_1ply(sb, sci, false)
                        : sage.evaluate_cube_nply(sb, sci, sage_ply, false, sage_threads);
                    res.sage_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    opp_takes = cd.should_take;
                } else {
                    // Cirno responds to Open Sage's double
                    auto t0 = std::chrono::steady_clock::now();
                    auto cd = cirno.EvaluateCube(b, ci, c_cfg.ply);
                    res.cirno_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    opp_takes = cd.should_take;
                }
                if (!opp_takes) {
                    res.cirno_pts = cirno_to_move ? +ci.cube_value : -ci.cube_value;
                    return res;
                }
                ci.cube_value *= 2;
                ci.owner = CubeOwner::OPPONENT; // receiver now owns cube
            }
        }

        // 2. Roll dice from deterministic paired stream
        if (roll_idx >= dice_stream.size()) break;
        const int d1 = dice_stream[roll_idx].first;
        const int d2 = dice_stream[roll_idx].second;
        ++roll_idx;

        // 3. Checker Play
        Board next_b{};
        if (cirno_to_move) {
            auto t0 = std::chrono::steady_clock::now();
            auto mvs = cirno.EvaluateChecker(b, d1, d2, ci, c_cfg);
            res.cirno_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ++res.cirno_moves;
            next_b = mvs[0].board;
        } else {
            auto t0 = std::chrono::steady_clock::now();
            const bgbot::Board sb = ToSageBoard(b);
            const bgbot::CubeInfo sci = ToSageCube(ci);
            auto mvs = (sage_ply <= 1)
                ? sage.evaluate_checker_1ply(sb, d1, d2, sci, false)
                : sage.evaluate_checker_nply(sb, d1, d2, sci, sage_ply, 5, 0.08f, false, nullptr, sage_threads);
            res.sage_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ++res.sage_moves;
            next_b = FromSageBoard(mvs[0].board);
        }

        const int over = CheckGameOver(next_b);
        if (over != 0) {
            int mult = std::abs(over);
            if (ci.JacobyActive() && mult > 1) mult = 1;
            const int pts = ((over > 0) ? +1 : -1) * mult * ci.cube_value;
            res.cirno_pts = cirno_to_move ? +pts : -pts;
            return res;
        }

        b = FlipBoard(next_b);
        ci = ci.Flip();
        cirno_to_move = !cirno_to_move;
    }
    return res;
}

static int CmdH2H(const bgbot::DirectCubefulEngine& sage, const ExactBearoffSolver& bo,
                  const std::string& ckpt, int cirno_ply, int sage_ply, int n_pairs,
                  bool cubeful, bool use_metal, int threads, int sage_threads,
                  int k2, float th2, int k3, float th3, int rk3, float gate3, int hybrid_thresh) {
    CirnoSpec sp;
    std::vector<float> P;
    sp = LoadCkpt(ckpt, P);

    CirnoCpuModel cpu_m; cpu_m.Init(sp, P);
    CirnoMetalEngine metal;
    if (use_metal && !metal.Init(sp, P, 8192)) {
        std::fprintf(stderr, "Metal init failed; falling back to CPU.\n");
        use_metal = false;
    }

    CirnoSearchEngine cirno_search(
        [&](const Board* b, int n, BgEval* o) {
            if (use_metal && n >= hybrid_thresh) metal.EvalBatch(b, n, o, &bo);
            else EvalBatchCpu(cpu_m, &bo, b, n, o, threads);
        }, &bo);

    SearchConfig c_cfg;
    c_cfg.ply = cirno_ply;
    c_cfg.filter_k2 = k2;
    c_cfg.filter_thresh2 = th2;
    c_cfg.filter_k3 = k3;
    c_cfg.reply_k3 = rk3;
    c_cfg.reply_thresh3 = th3;
    c_cfg.gate_thresh3 = gate3;

    // Warmup both engines
    {
        CubeState wi{};
        cirno_search.EvaluateChecker(kStartingBoard, 3, 1, wi, c_cfg);
        sage.evaluate_checker_1ply(bgbot::STARTING_BOARD, 3, 1, ToSageCube(wi), false);
    }

    int wins = 0, losses = 0, pair_w = 0, pair_l = 0, pair_d = 0;
    double sum_pts = 0.0, sum_pts2 = 0.0;
    double sum_pair = 0.0, sum_pair2 = 0.0;
    double tot_c_ms = 0.0, tot_s_ms = 0.0;
    int tot_c_mv = 0, tot_s_mv = 0, tot_dbl = 0;

    std::printf("================================================================================\n");
    std::printf("LIVE H2H ARENA: Cirno9bg (%d-ply, %s, %d params) vs Open Sage S13 (%dP, %dT) | %s | %d pairs (%d games)\n",
                cirno_ply, use_metal ? "Metal 3.1" : "CPU", sp.total_params,
                sage_ply, sage_threads, cubeful ? "CUBEFUL+JACOBY" : "CUBELESS", n_pairs, 2 * n_pairs);

    for (int p = 0; p < n_pairs; ++p) {
        // Strictly held-out H2H seed range: 900001+
        std::mt19937 rng(900001u + uint32_t(p) * 104729u);
        std::uniform_int_distribution<int> die(1, 6);
        std::vector<std::pair<int, int>> dice(400);
        int od1 = die(rng), od2 = die(rng);
        while (od1 == od2) { od1 = die(rng); od2 = die(rng); }
        dice[0] = {od1, od2};
        for (size_t i = 1; i < dice.size(); ++i) dice[i] = {die(rng), die(rng)};

        auto g1 = PlayOneGame(cirno_search, c_cfg, sage, sage_ply, sage_threads, dice, true,  cubeful);
        auto g2 = PlayOneGame(cirno_search, c_cfg, sage, sage_ply, sage_threads, dice, false, cubeful);

        auto acc_game = [&](const SingleGameRes& g) {
            if (g.cirno_pts > 0) ++wins; else if (g.cirno_pts < 0) ++losses;
            sum_pts += double(g.cirno_pts);
            sum_pts2 += double(g.cirno_pts) * double(g.cirno_pts);
            tot_c_ms += g.cirno_ms; tot_s_ms += g.sage_ms;
            tot_c_mv += g.cirno_moves; tot_s_mv += g.sage_moves;
            tot_dbl += g.cube_doubles;
        };
        acc_game(g1);
        acc_game(g2);

        const double p_avg = 0.5 * double(g1.cirno_pts + g2.cirno_pts);
        sum_pair += p_avg;
        sum_pair2 += p_avg * p_avg;
        if (g1.cirno_pts + g2.cirno_pts > 0) ++pair_w;
        else if (g1.cirno_pts + g2.cirno_pts < 0) ++pair_l;
        else ++pair_d;

        if ((p + 1) % 25 == 0 || p + 1 == n_pairs) {
            const int ng = 2 * (p + 1);
            const double wr = 100.0 * double(wins) / double(std::max(1, wins + losses));
            const double ppg = sum_pts / double(ng);
            const double p_var = (p > 0) ? (sum_pair2 / double(p + 1) - (sum_pair / double(p + 1)) * (sum_pair / double(p + 1))) : 0.0;
            const double p_se  = (p > 0) ? std::sqrt(std::max(0.0, p_var) / double(p + 1)) : 0.0;
            std::printf("  [%3d/%3d pairs | %4d games] WinRate=%.2f%% (%d-%d) | Paired W-L-D=%d-%d-%d | PPG=%+.4f +/- %.4f | Cirno=%.3f ms/mv | Sage=%.3f ms/mv\n",
                        p + 1, n_pairs, ng, wr, wins, losses, pair_w, pair_l, pair_d,
                        ppg, p_se, tot_c_ms / std::max(1, tot_c_mv), tot_s_ms / std::max(1, tot_s_mv));
            std::fflush(stdout);
        }
    }
    const int ng = 2 * n_pairs;
    const double wr = 100.0 * double(wins) / double(std::max(1, wins + losses));
    const double ppg = sum_pts / double(ng);
    const double p_mean = sum_pair / double(n_pairs);
    const double p_se = (n_pairs > 1) ? std::sqrt(std::max(0.0, sum_pair2 / double(n_pairs) - p_mean * p_mean) / double(n_pairs)) : 0.0;
    std::printf("================================================================================\n");
    std::printf("FINAL H2H SUMMARY:\n");
    std::printf("  Game Win Rate     : %.2f%% (%d W - %d L over %d games)\n", wr, wins, losses, ng);
    std::printf("  Paired Match W-L-D: %d - %d - %d (pair win%% = %.2f%%)\n",
                pair_w, pair_l, pair_d, 100.0 * (pair_w + 0.5 * pair_d) / double(n_pairs));
    std::printf("  Money PPG (paired): %+.4f +/- %.4f PPG (doubles=%d)\n", ppg, p_se, tot_dbl);
    std::printf("  Cirno9bg Latency  : %.3f ms/move (%d moves)\n", tot_c_ms / std::max(1, tot_c_mv), tot_c_mv);
    std::printf("  Open Sage Latency : %.3f ms/move (%d moves)\n", tot_s_ms / std::max(1, tot_s_mv), tot_s_mv);
    return 0;
}

int main(int argc, char** argv) {
    InitBgGeoTables();
    if (argc < 2) {
        std::printf("Usage: bench_vs_opensage [--verify-rules | --build-dataset | --dagger | --eval-bench | --h2h] [opts]\n");
        return 0;
    }

    if (const char* env_sage = std::getenv("BGSAGE_ROOT")) {
        if (env_sage[0] != '\0') kSageRoot = env_sage;
    }
    std::string mode = argv[1];
    std::string ckpt = "weights/cirno9bg_champion.c9bg";
    std::string bearoff_path = "weights/bearoff_1sided.c9bo";
    std::string out_train = "data/train";
    std::string out_val   = "data/val";
    std::string out_dag   = "data/dagger";
    int n_selfplay = 120000, n_games = 600, n_pairs = 100, threads = 8, sage_threads = 1;
    int cirno_ply = 2, sage_ply = 1, k2 = 8, k3 = 3, rk3 = 2, hybrid_thresh = 48;
    uint32_t dagger_seed = 55555u;
    float th2 = 0.10f, th3 = 0.045f, gate3 = 0.045f;
    bool use_metal = false, cubeful = true;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--sage-root" && i + 1 < argc) kSageRoot = argv[++i];
        else if (a == "--bearoff" && i + 1 < argc) bearoff_path = argv[++i];
        else if (a == "--out-train" && i + 1 < argc) out_train = argv[++i];
        else if (a == "--out-val" && i + 1 < argc) out_val = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dag = argv[++i];
        else if (a == "--n-selfplay" && i + 1 < argc) n_selfplay = std::atoi(argv[++i]);
        else if (a == "--games" && i + 1 < argc) n_games = std::atoi(argv[++i]);
        else if (a == "--pairs" && i + 1 < argc) n_pairs = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--sage-threads" && i + 1 < argc) sage_threads = std::atoi(argv[++i]);
        else if (a == "--cirno-ply" && i + 1 < argc) cirno_ply = std::atoi(argv[++i]);
        else if (a == "--sage-ply" && i + 1 < argc) sage_ply = std::atoi(argv[++i]);
        else if (a == "--k2" && i + 1 < argc) k2 = std::atoi(argv[++i]);
        else if (a == "--th2" && i + 1 < argc) th2 = std::atof(argv[++i]);
        else if (a == "--k3" && i + 1 < argc) k3 = std::atoi(argv[++i]);
        else if (a == "--rk3" && i + 1 < argc) rk3 = std::atoi(argv[++i]);
        else if (a == "--th3" && i + 1 < argc) th3 = std::atof(argv[++i]);
        else if (a == "--gate3" && i + 1 < argc) gate3 = std::atof(argv[++i]);
        else if (a == "--hybrid" && i + 1 < argc) hybrid_thresh = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) dagger_seed = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--use-metal") use_metal = true;
        else if (a == "--cubeless") cubeful = false;
    }

    bgbot::DirectCubefulEngine sage(std::string(kSageRoot) + "/models/sl_s13_cubeful.dcfn");
    ExactBearoffSolver bo;
    bo.LoadOrGenerate(bearoff_path);

    if (mode == "--verify-rules")  return CmdVerifyRules(sage, bo);
    if (mode == "--build-dataset") return CmdBuildDataset(sage, out_train, out_val, n_selfplay, threads);
    if (mode == "--dagger")        return CmdDagger(sage, bo, ckpt, out_dag, n_games, use_metal, threads, dagger_seed);
    if (mode == "--eval-bench")    return CmdEvalBench(sage, bo, ckpt, use_metal, threads);
    if (mode == "--h2h")           return CmdH2H(sage, bo, ckpt, cirno_ply, sage_ply, n_pairs,
                                                 cubeful, use_metal, threads, sage_threads,
                                                 k2, th2, k3, th3, rk3, gate3, hybrid_thresh);
    std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
