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
#include <unordered_map>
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
    uint32_t hdr[4] = {0x314C3943u, 2u, uint32_t(recs.size()), uint32_t(sizeof(L0BinRecord))};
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

// Query Open Sage N-PLY (2P or 3P super-teacher!) for post-move board b!
static inline void LabelWithSageNP(const bgbot::DirectCubefulEngine& sage, BgTrainSample& smp, int ply = 2) {
    const bgbot::Board opp_b = bgbot::flip(ToSageBoard(smp.board));
    bgbot::CubeInfo c0 = MakeSageCube(1, bgbot::CubeOwner::CENTERED, false);
    bgbot::CubeInfo c1 = MakeSageCube(1, bgbot::CubeOwner::CENTERED, true);
    bgbot::CubeInfo c2 = MakeSageCube(2, bgbot::CubeOwner::OPPONENT, false);
    bgbot::CubeInfo c3 = MakeSageCube(2, bgbot::CubeOwner::PLAYER,   false);

    auto d0 = sage.analyze_cube_nply(opp_b, c0, 2, true,  1);
    auto d1 = sage.analyze_cube_nply(opp_b, c1, ply, false, 1);
    auto d2 = sage.analyze_cube_nply(opp_b, c2, ply, false, 1);
    auto d3 = sage.analyze_cube_nply(opp_b, c3, ply, false, 1);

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

static inline void LabelWithSage2P(const bgbot::DirectCubefulEngine& sage, BgTrainSample& smp) {
    LabelWithSageNP(sage, smp, 2);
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
            if (use_metal && n >= 48) metal.EvalBatchPreFiltered(b, n, o);
            else EvalBatchCpu(cpu_m, nullptr, b, n, o, threads);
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
// Mode 3b: Paired-Sibling Live-Cube 2P Super-Teacher Corpus (--cube-pairs)
// Harvests consecutive (best, runnerup/mistake) sibling board pairs from live
// cubeful+Jacoby games across centered & owned-cube states + 2-ply reply leaves.
// -----------------------------------------------------------------------------
static int CmdCubePairs(const bgbot::DirectCubefulEngine& sage, const ExactBearoffSolver& bo,
                        const std::string& ckpt, const std::string& out_prefix,
                        int n_games, bool use_metal, int threads, uint32_t seed) {
    CirnoSpec sp;
    std::vector<float> P;
    sp = LoadCkpt(ckpt, P);

    CirnoCpuModel cpu_m;
    cpu_m.Init(sp, P);
    CirnoMetalEngine metal;
    if (use_metal && !metal.Init(sp, P, 8192)) use_metal = false;
    CirnoSearchEngine cirno_search(
        [&](const Board* b, int n, BgEval* o) {
            if (use_metal && n >= 48) metal.EvalBatchPreFiltered(b, n, o);
            else EvalBatchCpu(cpu_m, nullptr, b, n, o, threads);
        }, &bo);

    // Benchmark firewall (zero leakage!)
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

    std::unordered_set<uint64_t> seen_pairs;
    std::unordered_map<uint64_t, int> board_to_idx;
    std::vector<Board> unique_boards;
    std::vector<std::tuple<int, int, float>> pairs; // (idx_a, idx_b, weight)
    unique_boards.reserve(65536);
    pairs.reserve(32768);

    auto register_board = [&](const Board& b) -> int {
        if (CheckGameOver(b) != 0 || IsBearoff(b)) return -1;
        uint64_t h = HashBoard(b);
        if (leak_hashes.count(h)) return -1;
        auto it = board_to_idx.find(h);
        if (it != board_to_idx.end()) return it->second;
        int id = int(unique_boards.size());
        board_to_idx.emplace(h, id);
        unique_boards.push_back(b);
        return id;
    };
    auto add_pair = [&](const Board& a, const Board& b, float wt) {
        if (a == b) return;
        int ia = register_board(a), ib = register_board(b);
        if (ia < 0 || ib < 0) return;
        uint64_t ha = HashBoard(a), hb = HashBoard(b);
        uint64_t pk = (ha < hb) ? (ha ^ (hb * 0x9e3779b97f4a7c15ULL)) : (hb ^ (ha * 0x9e3779b97f4a7c15ULL));
        if (seen_pairs.insert(pk).second) pairs.emplace_back(ia, ib, wt);
    };

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> die(1, 6);
    SearchConfig cfg1; cfg1.ply = 1;

    std::printf("CubePairs (seed=%u, %s): Playing %d live cubeful+Jacoby games to harvest sibling pairs...\n",
                seed, sage.is_stage14() ? "Sage S14" : "Sage S13", n_games);

    for (int g = 0; g < n_games; ++g) {
        Board b = kStartingBoard;
        CubeState ci{1, CubeOwner::CENTERED, true, false, 1024};
        // Diversify cube regimes: 20% start with owned 2-cube after opening to maximize owned-cube contact data!
        if ((g % 5) == 1) { ci.cube_value = 2; ci.owner = CubeOwner::PLAYER; }
        else if ((g % 5) == 2) { ci.cube_value = 2; ci.owner = CubeOwner::OPPONENT; }

        int d1 = die(rng), d2 = die(rng);
        while (d1 == d2) { d1 = die(rng); d2 = die(rng); }
        bool cirno_turn = (g % 2 == 0);

        for (int turn = 0; turn < 180; ++turn) {
            if (turn > 0 && ci.CanDouble()) {
                auto sd = sage.evaluate_cube_1ply(ToSageBoard(b), ToSageCube(ci), false);
                if (sd.should_double) {
                    if (!sd.should_take) break;
                    ci.cube_value *= 2;
                    ci.owner = CubeOwner::OPPONENT;
                }
            }
            const bgbot::Board sb = ToSageBoard(b);
            auto smvs = sage.analyze_checker_1ply(sb, d1, d2, ToSageCube(ci), false, /*choice_only=*/false);
            auto cmvs = cirno_search.EvaluateChecker(b, d1, d2, ci, cfg1);
            if (smvs.empty() || cmvs.empty()) break;

            Board best_sage = FromSageBoard(smvs[0].board);
            Board best_cirno = cmvs[0].board;
            const bool is_owned = (ci.owner != CubeOwner::CENTERED);
            const float cube_boost = is_owned ? 1.25f : 1.0f;

            if (HashBoard(best_sage) != HashBoard(best_cirno)) {
                add_pair(best_sage, best_cirno, 1.8f * cube_boost);
                // Also harvest a sibling reply pair after Cirno's mistake (crushes 2-ply optimizer's curse!)
                const Board opp_err = FlipBoard(best_cirno);
                if (CheckGameOver(opp_err) == 0 && !IsBearoff(opp_err) && (rng() % 3) == 0) {
                    const int rd1 = die(rng), rd2 = die(rng);
                    auto osm = sage.analyze_checker_1ply(ToSageBoard(opp_err), rd1, rd2, ToSageCube(ci.Flip()), false, false);
                    auto ocm = cirno_search.EvaluateChecker(opp_err, rd1, rd2, ci.Flip(), cfg1);
                    if (!osm.empty() && !ocm.empty() && HashBoard(FromSageBoard(osm[0].board)) != HashBoard(ocm[0].board)) {
                        add_pair(FromSageBoard(osm[0].board), ocm[0].board, 1.5f * cube_boost);
                    }
                }
            } else if (smvs.size() >= 2 && (smvs[0].equity - smvs[1].equity) <= 0.055f && (rng() % 3) == 0) {
                add_pair(best_sage, FromSageBoard(smvs[1].board), 1.35f * cube_boost);
            }

            const Board chosen = cirno_turn ? best_cirno : best_sage;
            b = FlipBoard(chosen);
            ci = ci.Flip();
            if (CheckGameOver(b) != 0) break;
            cirno_turn = !cirno_turn;
            d1 = die(rng); d2 = die(rng);
        }
    }

    const int U = int(unique_boards.size());
    std::printf("Harvested %zu unique sibling pairs (%d unique boards). Labeling with %s 2P super-teacher...\n",
                pairs.size(), U, sage.is_stage14() ? "Open Sage S14" : "Open Sage S13");

    std::vector<BgTrainSample> labeled(static_cast<size_t>(U));
    const int nt = std::max(1, std::min(threads, 8));
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    auto fn = [&](int tid) {
        const int i0 = (U * tid) / nt;
        const int i1 = (U * (tid + 1)) / nt;
        for (int i = i0; i < i1; ++i) {
            labeled[size_t(i)].board = unique_boards[size_t(i)];
            labeled[size_t(i)].weight = 1.5f;
            LabelWithSage2P(sage, labeled[size_t(i)]);
        }
    };
    for (int t = 1; t < nt; ++t) workers.emplace_back(fn, t);
    fn(0);
    for (auto& w : workers) w.join();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("2P Super-Teacher labeled %d unique boards in %.1fs (%.0f pos/s)\n", U, sec, double(U) / sec);

    // Emit consecutive sibling pairs (2*k, 2*k+1) into out_prefix.{c9d,l0bin}
    std::vector<BgTrainSample> pair_ds;
    pair_ds.reserve(pairs.size() * 2);
    for (const auto& [ia, ib, wt] : pairs) {
        BgTrainSample sa = labeled[size_t(ia)]; sa.weight = wt;
        BgTrainSample sb = labeled[size_t(ib)]; sb.weight = wt;
        pair_ds.push_back(sa);
        pair_ds.push_back(sb);
    }
    SaveDatasets(out_prefix, pair_ds, threads);
    return 0;
}

// -----------------------------------------------------------------------------
// Mode 3c: Owned-Cube Contact 2-Ply Disagreement Pair Harvester (2P/3P Teacher!)
// -----------------------------------------------------------------------------
static int CmdOwnedPairs2P(const bgbot::DirectCubefulEngine& sage, const ExactBearoffSolver& bo,
                           const std::string& ckpt, const std::string& out_prefix,
                           int n_games, bool use_metal, int threads, int sage_threads,
                           int teacher_ply, uint32_t seed) {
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
            if (use_metal && n >= 24) metal.EvalBatchPreFiltered(b, n, o);
            else EvalBatchCpu(cpu_m, nullptr, b, n, o, threads);
        }, &bo);
    cirno_search.screener = &cpu_m;

    // Benchmark firewall (237,864 hashes)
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

    std::unordered_map<uint64_t, int> board_to_id;
    std::vector<Board> unique_boards;
    std::unordered_set<uint64_t> seen_pairs;
    std::vector<std::tuple<int, int, float>> pairs;

    auto register_board = [&](const Board& b) -> int {
        if (CheckGameOver(b) != 0 || IsBearoff(b)) return -1;
        const uint64_t h = HashBoard(b);
        if (leak_hashes.count(h)) return -1;
        auto it = board_to_id.find(h);
        if (it != board_to_id.end()) return it->second;
        const int id = int(unique_boards.size());
        board_to_id.emplace(h, id);
        unique_boards.push_back(b);
        return id;
    };
    auto add_pair = [&](const Board& a, const Board& b, float wt) {
        if (a == b) return;
        int ia = register_board(a), ib = register_board(b);
        if (ia < 0 || ib < 0) return;
        uint64_t ha = HashBoard(a), hb = HashBoard(b);
        uint64_t pk = (ha < hb) ? (ha ^ (hb * 0x9e3779b97f4a7c15ULL)) : (hb ^ (ha * 0x9e3779b97f4a7c15ULL));
        if (seen_pairs.insert(pk).second) pairs.emplace_back(ia, ib, wt);
    };

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> die(1, 6);
    SearchConfig cfg2; cfg2.ply = 2; cfg2.filter_k2 = 5; cfg2.filter_thresh2 = 0.085f; cfg2.blend_chk = 0.25f; cfg2.use_screen = true;

    std::printf("OwnedPairs2P (seed=%u, %s, teacher=%dP): Playing %d live owned-cube games (Cirno 2-ply vs Sage 2P)...\n",
                seed, sage.is_stage14() ? "Sage S14" : "Sage S13", teacher_ply, n_games);
    const auto t_play0 = std::chrono::steady_clock::now();

    for (int g = 0; g < n_games; ++g) {
        Board b = kStartingBoard;
        CubeState ci{1, CubeOwner::CENTERED, true, false, 1024};
        // 65% start in owned 2-cube regimes (32.5% PLAYER, 32.5% OPPONENT) to flood owned-cube contact!
        const int mod20 = g % 20;
        if (mod20 < 7)       { ci.cube_value = 2; ci.owner = CubeOwner::PLAYER; }
        else if (mod20 < 13) { ci.cube_value = 2; ci.owner = CubeOwner::OPPONENT; }

        int d1 = die(rng), d2 = die(rng);
        while (d1 == d2) { d1 = die(rng); d2 = die(rng); }
        bool cirno_turn = (g % 2 == 0);

        for (int turn = 0; turn < 160; ++turn) {
            if (turn > 0 && ci.CanDouble()) {
                auto sd = sage.evaluate_cube_1ply(ToSageBoard(b), ToSageCube(ci), false);
                if (sd.should_double) {
                    if (!sd.should_take) break;
                    ci.cube_value *= 2;
                    ci.owner = CubeOwner::OPPONENT;
                }
            }
            if (IsBearoff(b)) break; // Bearoff is already 0.6 mp/g exact!

            const bool is_contact = !IsRace(b);
            const bool is_owned = (ci.owner != CubeOwner::CENTERED);
            // Focus 2-ply disagreement harvesting on Contact + owned-cube moves!
            const bgbot::Board sb = ToSageBoard(b);
            const bgbot::CubeInfo sci = ToSageCube(ci);
            auto smvs = (is_contact || is_owned)
                ? sage.analyze_checker_nply(sb, d1, d2, sci, 2, 5, 0.08f, false, nullptr, sage_threads)
                : sage.analyze_checker_1ply(sb, d1, d2, sci, false, false);
            auto cmvs = cirno_search.EvaluateChecker(b, d1, d2, ci, cfg2);
            if (smvs.empty() || cmvs.empty()) break;

            const Board best_sage = FromSageBoard(smvs[0].board);
            const Board best_cirno = cmvs[0].board;
            const float wt_base = (is_contact ? 1.5f : 0.9f) * (is_owned ? 1.45f : 1.0f);

            if (!(best_sage == best_cirno)) {
                add_pair(best_sage, best_cirno, 1.8f * wt_base);
                // Also harvest 2-ply opponent reply leaves for BOTH best_sage and best_cirno on a random roll!
                if (is_contact && (rng() % 2) == 0) {
                    const int rd1 = die(rng), rd2 = die(rng);
                    const Board opp_c = FlipBoard(best_cirno);
                    if (CheckGameOver(opp_c) == 0 && !IsBearoff(opp_c)) {
                        auto osm = sage.analyze_checker_1ply(ToSageBoard(opp_c), rd1, rd2, ToSageCube(ci.Flip()), false, false);
                        SearchConfig cfg1; cfg1.ply = 1;
                        auto ocm = cirno_search.EvaluateChecker(opp_c, rd1, rd2, ci.Flip(), cfg1);
                        if (!osm.empty() && !ocm.empty() && !(FromSageBoard(osm[0].board) == ocm[0].board)) {
                            add_pair(FromSageBoard(osm[0].board), ocm[0].board, 1.4f * wt_base);
                        }
                    }
                }
            } else if (is_contact && smvs.size() >= 2 && (smvs[0].equity - smvs[1].equity) <= 0.045f && (rng() % 3) == 0) {
                add_pair(best_sage, FromSageBoard(smvs[1].board), 1.25f * wt_base);
            }

            const Board chosen = cirno_turn ? best_cirno : best_sage;
            b = FlipBoard(chosen);
            ci = ci.Flip();
            if (CheckGameOver(b) != 0) break;
            cirno_turn = !cirno_turn;
            d1 = die(rng); d2 = die(rng);
        }
        if ((g + 1) % 200 == 0 || g + 1 == n_games) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_play0).count();
            std::printf("  [%4d/%4d games | %.1fs] pairs=%zu unique_boards=%zu\n",
                        g + 1, n_games, el, pairs.size(), unique_boards.size());
            std::fflush(stdout);
        }
    }

    const int U = int(unique_boards.size());
    std::printf("Labeling %d unique boards with %s %dP super-teacher...\n",
                U, sage.is_stage14() ? "Sage S14" : "Sage S13", teacher_ply);
    std::vector<BgTrainSample> labeled(static_cast<size_t>(U));
    const int nt = std::max(1, std::min(threads, 8));
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> done_cnt{0};
    std::vector<std::thread> workers;
    auto fn = [&](int tid) {
        const int i0 = (U * tid) / nt;
        const int i1 = (U * (tid + 1)) / nt;
        for (int i = i0; i < i1; ++i) {
            labeled[size_t(i)].board = unique_boards[size_t(i)];
            labeled[size_t(i)].weight = 1.5f;
            LabelWithSageNP(sage, labeled[size_t(i)], teacher_ply);
            int d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
            if (tid == 0 && (d % 5000 == 0)) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::printf("  Labeled %d/%d (%.0f pos/s, %.1fs)\n", d, U, double(d) / el, el);
                std::fflush(stdout);
            }
        }
    };
    for (int t = 1; t < nt; ++t) workers.emplace_back(fn, t);
    fn(0);
    for (auto& w : workers) w.join();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%dP Super-Teacher labeled %d unique boards in %.1fs (%.0f pos/s)\n",
                teacher_ply, U, sec, double(U) / sec);

    std::vector<BgTrainSample> pair_ds;
    pair_ds.reserve(pairs.size() * 2);
    for (const auto& [ia, ib, wt] : pairs) {
        BgTrainSample sa = labeled[size_t(ia)]; sa.weight = wt;
        BgTrainSample sb = labeled[size_t(ib)]; sb.weight = wt;
        pair_ds.push_back(sa);
        pair_ds.push_back(sb);
    }
    SaveDatasets(out_prefix, pair_ds, threads);
    return 0;
}

// -----------------------------------------------------------------------------
// Mode 3d: Relabel Contact & Live-Cube Race subset of train.c9d with Sage 2P/3P!
// -----------------------------------------------------------------------------
static int CmdRelabel2P(const bgbot::DirectCubefulEngine& sage, const std::string& in_c9d,
                        const std::string& out_prefix, int max_n, int teacher_ply, int threads,
                        bool race_only = false, int skip_n = 0, bool high_only = false) {
    std::ifstream f(in_c9d, std::ios::binary);
    if (!f) { std::fprintf(stderr, "Cannot open %s\n", in_c9d.c_str()); return 1; }
    BinaryBgHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    std::vector<BgTrainSample> all(hdr.count);
    f.read(reinterpret_cast<char*>(all.data()), all.size() * sizeof(BgTrainSample));

    // Prioritize Contact & live-cube Race (or pure Race when --race-only, or |eq|>0.94 when --high-only!)
    std::vector<BgTrainSample> sel;
    std::vector<uint8_t> is_rollout_flag;
    sel.reserve(size_t(max_n));
    is_rollout_flag.reserve(size_t(max_n));
    int n_contact = 0, n_race = 0, skipped = 0;
    const int race_cap = (race_only || high_only) ? max_n : (max_n / 4);
    for (size_t idx = 0; idx < all.size(); ++idx) {
        const auto& s = all[idx];
        if (int(sel.size()) >= max_n) break;
        if (CheckGameOver(s.board) != 0 || IsBearoff(s.board)) continue;
        const float eq = (2.0f * s.probs[0] - 1.0f) + (s.probs[1] - s.probs[3]) + (s.probs[2] - s.probs[4]);
        if (high_only) {
            if (std::fabs(eq) <= 0.94f) continue;
            if (skipped < skip_n) { ++skipped; continue; }
            sel.push_back(s);
            is_rollout_flag.push_back(idx < 443096u ? 1u : 0u);
            if (IsRace(s.board)) ++n_race; else ++n_contact;
            continue;
        }
        if (race_only) {
            if (IsRace(s.board)) {
                if (skipped < skip_n) { ++skipped; continue; }
                sel.push_back(s); is_rollout_flag.push_back(idx < 443096u ? 1u : 0u); ++n_race;
            }
            continue;
        }
        if (std::fabs(eq) > 0.94f) continue;
        if (!IsRace(s.board)) {
            if (skipped < skip_n) { ++skipped; continue; }
            sel.push_back(s);
            is_rollout_flag.push_back(idx < 443096u ? 1u : 0u);
            ++n_contact;
        } else if (n_race < race_cap) {
            if (skipped < skip_n) { ++skipped; continue; }
            sel.push_back(s);
            is_rollout_flag.push_back(idx < 443096u ? 1u : 0u);
            ++n_race;
        }
    }
    const int N = int(sel.size());
    std::printf("Relabel%dP%s: Selected %d boards (%d contact, %d race) from %s. Labeling with %s %dP...\n",
                teacher_ply, high_only ? "[HIGH |eq|>0.94]" : "", N, n_contact, n_race, in_c9d.c_str(),
                sage.is_stage14() ? "Sage S14" : "Sage S13", teacher_ply);

    const int nt = std::max(1, std::min(threads, 8));
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> done_cnt{0};
    std::vector<std::thread> workers;
    auto fn = [&](int tid) {
        const int i0 = (N * tid) / nt;
        const int i1 = (N * (tid + 1)) / nt;
        for (int i = i0; i < i1; ++i) {
            float orig_p[5];
            for (int k = 0; k < 5; ++k) orig_p[k] = sel[size_t(i)].probs[k];
            LabelWithSageNP(sage, sel[size_t(i)], teacher_ply);
            if (high_only && is_rollout_flag[size_t(i)]) {
                // Anchor gammon/backgammon probabilities to exact ground-truth rollouts (40/60 blend)!
                for (int k = 0; k < 5; ++k) {
                    sel[size_t(i)].probs[k] = 0.40f * orig_p[k] + 0.60f * sel[size_t(i)].probs[k];
                }
            }
            sel[size_t(i)].weight = IsRace(sel[size_t(i)].board) ? 1.0f : 1.25f;
            int d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
            if (tid == 0 && (d % 10000 == 0)) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::printf("  Relabeled %d/%d (%.0f pos/s, %.1fs)\n", d, N, double(d) / el, el);
                std::fflush(stdout);
            }
        }
    };
    for (int t = 1; t < nt; ++t) workers.emplace_back(fn, t);
    fn(0);
    for (auto& w : workers) w.join();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Relabeled %d boards at %dP in %.1fs (%.0f pos/s)\n", N, teacher_ply, sec, double(N) / sec);
    SaveDatasets(out_prefix, sel, threads);
    return 0;
}

static int CmdBench3P(const bgbot::DirectCubefulEngine& sage, const std::string& in_c9d, int threads) {
    std::ifstream f(in_c9d, std::ios::binary);
    BinaryBgHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    std::vector<BgTrainSample> all(std::min<uint32_t>(hdr.count, 500u));
    f.read(reinterpret_cast<char*>(all.data()), all.size() * sizeof(BgTrainSample));
    std::vector<BgTrainSample> sub;
    for (const auto& s : all) {
        if (!IsRace(s.board) && !IsBearoff(s.board) && CheckGameOver(s.board) == 0) {
            sub.push_back(s);
            if (sub.size() >= 64) break;
        }
    }
    const int N = int(sub.size());
    const int nt = std::max(1, std::min(threads, 8));
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> ws;
    auto fn = [&](int tid) {
        const int i0 = (N * tid) / nt, i1 = (N * (tid + 1)) / nt;
        for (int i = i0; i < i1; ++i) LabelWithSageNP(sage, sub[size_t(i)], 3);
    };
    for (int t = 1; t < nt; ++t) ws.emplace_back(fn, t);
    fn(0);
    for (auto& w : ws) w.join();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Bench3P (%s, %dT): %d contact boards labeled at 3P in %.2fs (%.1f pos/s)\n",
                sage.is_stage14() ? "Sage S14" : "Sage S13", nt, N, sec, double(N) / sec);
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
    int cirno_dbls = 0, sage_dbls = 0;
    bool ended_by_drop = false;
    int final_cube = 1;
    int raw_mult = 1; // 1=single, 2=gammon, 3=backgammon (before Jacoby void)
    bool jacoby_void = false;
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
                auto cd = cirno.EvaluateCube(b, ci, c_cfg.ply, c_cfg.blend_cube, c_cfg.cube_3ply_margin,
                                             c_cfg.screen_cube, c_cfg.scr_margin_2p, /*double_check_only=*/true);
                res.cirno_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                do_double = cd.should_double;
            } else {
                auto t0 = std::chrono::steady_clock::now();
                const bgbot::Board sb = ToSageBoard(b);
                const bgbot::CubeInfo sci = ToSageCube(ci);
                auto cd = (sage_ply <= 1)
                    ? sage.evaluate_cube_1ply(sb, sci, false)
                    : sage.analyze_cube_nply(sb, sci, sage_ply, false, sage_threads);
                res.sage_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                do_double = cd.should_double;
            }

            if (do_double) {
                ++res.cube_doubles;
                if (cirno_to_move) ++res.cirno_dbls; else ++res.sage_dbls;
                bool opp_takes = true;
                if (cirno_to_move) {
                    // Open Sage responds to Cirno's double
                    auto t0 = std::chrono::steady_clock::now();
                    const bgbot::Board sb = ToSageBoard(b);
                    const bgbot::CubeInfo sci = ToSageCube(ci);
                    auto cd = (sage_ply <= 1)
                        ? sage.evaluate_cube_1ply(sb, sci, false)
                        : sage.analyze_cube_nply(sb, sci, sage_ply, false, sage_threads);
                    res.sage_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    opp_takes = cd.should_take;
                } else {
                    // Cirno responds to Open Sage's double
                    auto t0 = std::chrono::steady_clock::now();
                    auto cd = cirno.EvaluateCube(b, ci, c_cfg.ply, c_cfg.blend_cube, c_cfg.cube_3ply_margin,
                                                 c_cfg.screen_cube, c_cfg.scr_margin_2p);
                    res.cirno_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    opp_takes = cd.should_take;
                }
                if (!opp_takes) {
                    res.cirno_pts = cirno_to_move ? +ci.cube_value : -ci.cube_value;
                    res.ended_by_drop = true;
                    res.final_cube = ci.cube_value;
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
                ? sage.analyze_checker_1ply(sb, d1, d2, sci, false, /*choice_only=*/true)
                : sage.analyze_checker_nply(sb, d1, d2, sci, sage_ply, 5, 0.08f, false, nullptr, sage_threads);
            res.sage_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ++res.sage_moves;
            next_b = FromSageBoard(mvs[0].board);
        }

        const int over = CheckGameOver(next_b);
        if (over != 0) {
            int raw_m = std::abs(over);
            int mult = raw_m;
            if (ci.JacobyActive() && mult > 1) { mult = 1; res.jacoby_void = true; }
            res.raw_mult = raw_m;
            res.final_cube = ci.cube_value;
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
                  int k2, float th2, int k3, float th3, int rk3, float gate3, float gate3_owned,
                  float blend_chk, float blend_3p, float blend_cube, float cube_3ply_margin,
                  bool use_screen, bool screen_cube, bool use_screen_1p, float scr_margin_1p, int scr_max_1p,
                  float scr_margin_2p, float scr_margin_3p, int scr_min_c, int scr_max_c, int scr_max_3p,
                  int hybrid_thresh, uint32_t h2h_seed = 900001u) {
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
            if (use_metal && n >= hybrid_thresh) metal.EvalBatchPreFiltered(b, n, o);
            else EvalBatchCpu(cpu_m, nullptr, b, n, o, threads);
        }, &bo);
    cirno_search.screener = &cpu_m;

    SearchConfig c_cfg;
    c_cfg.ply = cirno_ply;
    c_cfg.filter_k2 = k2;
    c_cfg.filter_thresh2 = th2;
    c_cfg.filter_k3 = k3;
    c_cfg.reply_k3 = rk3;
    c_cfg.reply_thresh3 = th3;
    c_cfg.gate_thresh3 = gate3;
    c_cfg.gate_thresh3_owned = gate3_owned;
    c_cfg.blend_chk = blend_chk;
    c_cfg.blend_3p = blend_3p;
    c_cfg.blend_cube = blend_cube;
    c_cfg.cube_3ply_margin = cube_3ply_margin;
    c_cfg.use_screen = use_screen;
    c_cfg.screen_cube = screen_cube;
    c_cfg.use_screen_1p = use_screen_1p;
    c_cfg.scr_margin_1p = scr_margin_1p;
    c_cfg.scr_max_1p = scr_max_1p;
    c_cfg.scr_margin_2p = scr_margin_2p;
    c_cfg.scr_margin_3p = scr_margin_3p;
    c_cfg.scr_min_c = scr_min_c;
    c_cfg.scr_max_c = scr_max_c;
    c_cfg.scr_max_3p = scr_max_3p;
    c_cfg.cpu_threads = threads;

    // Warmup both engines
    {
        CubeState wi{};
        cirno_search.EvaluateChecker(kStartingBoard, 3, 1, wi, c_cfg);
        sage.analyze_checker_1ply(bgbot::STARTING_BOARD, 3, 1, ToSageCube(wi), false, true);
    }

    int wins = 0, losses = 0, pair_w = 0, pair_l = 0, pair_d = 0;
    double sum_pts = 0.0, sum_pts2 = 0.0;
    double sum_pair = 0.0, sum_pair2 = 0.0;
    double tot_c_ms = 0.0, tot_s_ms = 0.0;
    int tot_c_mv = 0, tot_s_mv = 0, tot_dbl = 0;
    int c_dbl_off = 0, s_dbl_off = 0, c_drop_w = 0, s_drop_w = 0;
    int c_drop_pts = 0, s_drop_pts = 0, c_play_w = 0, s_play_w = 0, c_play_pts = 0, s_play_pts = 0;
    int c_gam_w = 0, s_gam_w = 0, c_jvoid = 0, s_jvoid = 0;
    int c_c1_w = 0, s_c1_w = 0, c_c2_w = 0, s_c2_w = 0, c_c4p_w = 0, s_c4p_w = 0;
    int c_c4p_pts = 0, s_c4p_pts = 0;

    std::printf("================================================================================\n");
    std::printf("LIVE H2H ARENA: Cirno9bg (%d-ply, %s, %d params) vs Open Sage %s (%dP, %dT) | %s | %d pairs (%d games) | seed=%u\n",
                cirno_ply, use_metal ? "Metal 3.1" : "CPU", sp.total_params,
                sage.is_stage14() ? "S14" : "S13",
                sage_ply, sage_threads, cubeful ? "CUBEFUL+JACOBY" : "CUBELESS", n_pairs, 2 * n_pairs, h2h_seed);

    for (int p = 0; p < n_pairs; ++p) {
        std::mt19937 rng(h2h_seed + uint32_t(p) * 104729u);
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
            c_dbl_off += g.cirno_dbls; s_dbl_off += g.sage_dbls;
            if (g.cirno_pts > 0) {
                if (g.ended_by_drop) { ++c_drop_w; c_drop_pts += g.cirno_pts; }
                else {
                    ++c_play_w; c_play_pts += g.cirno_pts;
                    if (g.raw_mult >= 2 && !g.jacoby_void) ++c_gam_w;
                    if (g.jacoby_void) ++c_jvoid;
                }
                if (g.final_cube == 1) ++c_c1_w;
                else if (g.final_cube == 2) ++c_c2_w;
                else { ++c_c4p_w; c_c4p_pts += g.cirno_pts; }
            } else if (g.cirno_pts < 0) {
                const int ap = -g.cirno_pts;
                if (g.ended_by_drop) { ++s_drop_w; s_drop_pts += ap; }
                else {
                    ++s_play_w; s_play_pts += ap;
                    if (g.raw_mult >= 2 && !g.jacoby_void) ++s_gam_w;
                    if (g.jacoby_void) ++s_jvoid;
                }
                if (g.final_cube == 1) ++s_c1_w;
                else if (g.final_cube == 2) ++s_c2_w;
                else { ++s_c4p_w; s_c4p_pts += ap; }
            }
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
    std::printf("  [POINT ANATOMY]   : Doubles offered Cirno=%d vs Sage=%d\n", c_dbl_off, s_dbl_off);
    std::printf("    Drop Wins       : Cirno=%d (+%d pts) vs Sage=%d (+%d pts) | net=%+d pts\n",
                c_drop_w, c_drop_pts, s_drop_w, s_drop_pts, c_drop_pts - s_drop_pts);
    std::printf("    Played-Out Wins : Cirno=%d (+%d pts, avg=%.2f) vs Sage=%d (+%d pts, avg=%.2f) | net=%+d pts\n",
                c_play_w, c_play_pts, double(c_play_pts)/std::max(1, c_play_w),
                s_play_w, s_play_pts, double(s_play_pts)/std::max(1, s_play_w), c_play_pts - s_play_pts);
    std::printf("    Scored Gammons  : Cirno=%d vs Sage=%d | Jacoby-voided: Cirno=%d vs Sage=%d\n",
                c_gam_w, s_gam_w, c_jvoid, s_jvoid);
    std::printf("    By Cube Stake   : 1-cube Cirno=%d vs Sage=%d | 2-cube %d vs %d | 4+cube %d (+%d) vs %d (+%d)\n",
                c_c1_w, s_c1_w, c_c2_w, s_c2_w, c_c4p_w, c_c4p_pts, s_c4p_w, s_c4p_pts);
    return 0;
}

static int CmdDiagnose(const bgbot::DirectCubefulEngine& sage, const ExactBearoffSolver& bo,
                       const std::string& ckpt, int cirno_ply, int n_games, bool use_metal,
                       int threads, int sage_threads, int k2, float th2,
                       int k3, float th3, int rk3, float gate3, float gate3_owned,
                       float blend_chk, float blend_3p, float blend_cube, float cube_3ply_margin,
                       bool use_screen, bool screen_cube, bool use_screen_1p, float scr_margin_1p, int scr_max_1p,
                       float scr_margin_2p, float scr_margin_3p, int scr_min_c, int scr_max_c, int scr_max_3p,
                       int hybrid_thresh, int oracle_ply, uint32_t seed) {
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
            if (use_metal && n >= hybrid_thresh) metal.EvalBatchPreFiltered(b, n, o);
            else EvalBatchCpu(cpu_m, nullptr, b, n, o, threads);
        }, &bo);
    cirno_search.screener = &cpu_m;
    SearchProfile prof{};
    cirno_search.profile = &prof;

    SearchConfig c_cfg;
    c_cfg.ply = cirno_ply;
    c_cfg.filter_k2 = k2;
    c_cfg.filter_thresh2 = th2;
    c_cfg.filter_k3 = k3;
    c_cfg.reply_k3 = rk3;
    c_cfg.reply_thresh3 = th3;
    c_cfg.gate_thresh3 = gate3;
    c_cfg.gate_thresh3_owned = gate3_owned;
    c_cfg.blend_chk = blend_chk;
    c_cfg.blend_3p = blend_3p;
    c_cfg.blend_cube = blend_cube;
    c_cfg.cube_3ply_margin = cube_3ply_margin;
    c_cfg.use_screen = use_screen;
    c_cfg.screen_cube = screen_cube;
    c_cfg.use_screen_1p = use_screen_1p;
    c_cfg.scr_margin_1p = scr_margin_1p;
    c_cfg.scr_max_1p = scr_max_1p;
    c_cfg.scr_margin_2p = scr_margin_2p;
    c_cfg.scr_margin_3p = scr_margin_3p;
    c_cfg.scr_min_c = scr_min_c;
    c_cfg.scr_max_c = scr_max_c;
    c_cfg.scr_max_3p = scr_max_3p;
    c_cfg.cpu_threads = threads;

    // Warmup
    {
        CubeState wi{};
        cirno_search.EvaluateChecker(kStartingBoard, 3, 1, wi, c_cfg);
        sage.analyze_checker_1ply(bgbot::STARTING_BOARD, 3, 1, ToSageCube(wi), false, true);
    }
    prof = SearchProfile{};

    struct ErrAcc {
        int count = 0;
        double mp_loss = 0.0; // millipoints weighted by cube_value
        void add(double eq_loss_units, int cv) { ++count; mp_loss += 1000.0 * eq_loss_units * double(cv); }
    };
    ErrAcc dbl_tot, dbl_missed, dbl_early, dbl_toogood, dbl_1ply_gated, dbl_2ply_exp, dbl_cent, dbl_owned;
    ErrAcc tk_tot, tk_wrong_drop, tk_wrong_take, tk_1ply_gated, tk_2ply_exp, tk_c1, tk_c2p;
    ErrAcc chk_tot, chk_pruned, chk_rank, chk_cent, chk_myown, chk_oppown, chk_contact, chk_race, chk_bearoff;
    ErrAcc s_dbl_tot, s_tk_tot, s_chk_tot, s_chk_contact, s_chk_race;
    int s_total_chk = 0;
    struct CubeBiasAcc {
        int n = 0; double sum_dnd = 0.0, sum_ddt = 0.0, sum_dg = 0.0;
        void add(float cnd, float cdt, float snd, float sdt) {
            ++n; sum_dnd += (cnd - snd); sum_ddt += (cdt - sdt); sum_dg += ((cdt - cnd) - (sdt - snd));
        }
    };
    CubeBiasAcc cb_all, cb_contact, cb_race, cb_bo, cb_cent, cb_own;
    int total_dbl_opp = 0, total_tk_opp = 0, total_chk = 0;
    double tot_cirno_ms = 0.0;

    for (int g = 0; g < n_games; ++g) {
        std::mt19937 rng(seed + uint32_t(g) * 2654435761u);
        std::uniform_int_distribution<int> die(1, 6);
        Board b = kStartingBoard;
        CubeState ci{1, CubeOwner::CENTERED, true, false, 1024};
        bool cirno_turn = (g % 2 == 0);
        for (int turn = 0; turn < 300; ++turn) {
            if (turn > 0 && ci.CanDouble()) {
                bool do_double = false;
                if (cirno_turn) {
                    ++total_dbl_opp;
                    const int64_t b2_before = prof.cube_2ply_calls;
                    auto t0 = std::chrono::steady_clock::now();
                    auto cd = cirno_search.EvaluateCube(b, ci, c_cfg.ply, c_cfg.blend_cube, c_cfg.cube_3ply_margin,
                                                        c_cfg.screen_cube, c_cfg.scr_margin_2p, /*double_check_only=*/true);
                    tot_cirno_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    const bool expanded_2p = (prof.cube_2ply_calls > b2_before);
                    do_double = cd.should_double;

                    // Oracle audit on every candidate or live double
                    auto scd = sage.analyze_cube_nply(ToSageBoard(b), ToSageCube(ci), oracle_ply, false, sage_threads);
                    if (expanded_2p) {
                        cb_all.add(cd.nd_equity, cd.dt_equity, scd.equity_nd, scd.equity_dt);
                        if (IsBearoff(b)) cb_bo.add(cd.nd_equity, cd.dt_equity, scd.equity_nd, scd.equity_dt);
                        else if (IsRace(b)) cb_race.add(cd.nd_equity, cd.dt_equity, scd.equity_nd, scd.equity_dt);
                        else cb_contact.add(cd.nd_equity, cd.dt_equity, scd.equity_nd, scd.equity_dt);
                        if (ci.owner == CubeOwner::CENTERED) cb_cent.add(cd.nd_equity, cd.dt_equity, scd.equity_nd, scd.equity_dt);
                        else cb_own.add(cd.nd_equity, cd.dt_equity, scd.equity_nd, scd.equity_dt);
                    }
                    if (do_double != scd.should_double) {
                        const float s_dbl = std::min(scd.equity_dt, 1.0f);
                        const float s_nd  = scd.equity_nd;
                        const float loss = std::max(0.0f, scd.optimal_equity - (do_double ? s_dbl : s_nd));
                        if (loss > 1e-4f) {
                            dbl_tot.add(loss, ci.cube_value);
                            if (!do_double && scd.should_double) dbl_missed.add(loss, ci.cube_value);
                            else if (do_double && !scd.should_double) {
                                if (s_nd > 1.0f) dbl_toogood.add(loss, ci.cube_value);
                                else dbl_early.add(loss, ci.cube_value);
                            }
                            if (expanded_2p) dbl_2ply_exp.add(loss, ci.cube_value);
                            else dbl_1ply_gated.add(loss, ci.cube_value);
                            if (ci.owner == CubeOwner::CENTERED) dbl_cent.add(loss, ci.cube_value);
                            else dbl_owned.add(loss, ci.cube_value);
                        }
                    }
                } else {
                    auto scd = sage.analyze_cube_nply(ToSageBoard(b), ToSageCube(ci), 2, false, sage_threads);
                    do_double = scd.should_double;
                    if (oracle_ply >= 3) {
                        auto ocd = sage.analyze_cube_nply(ToSageBoard(b), ToSageCube(ci), oracle_ply, false, sage_threads);
                        if (do_double != ocd.should_double) {
                            const float loss = std::max(0.0f, ocd.optimal_equity - (do_double ? std::min(ocd.equity_dt, 1.0f) : ocd.equity_nd));
                            if (loss > 1e-4f) s_dbl_tot.add(loss, ci.cube_value);
                        }
                    }
                }

                if (do_double) {
                    bool opp_takes = true;
                    if (cirno_turn) {
                        auto scd = sage.analyze_cube_nply(ToSageBoard(b), ToSageCube(ci), 2, false, sage_threads);
                        opp_takes = scd.should_take;
                        if (oracle_ply >= 3) {
                            auto ocd = sage.analyze_cube_nply(ToSageBoard(b), ToSageCube(ci), oracle_ply, false, sage_threads);
                            if (opp_takes != ocd.should_take) {
                                const float loss = std::fabs(ocd.equity_dt - 1.0f);
                                if (loss > 1e-4f) s_tk_tot.add(loss, ci.cube_value);
                            }
                        }
                    } else {
                        ++total_tk_opp;
                        const int64_t b2_before = prof.cube_2ply_calls;
                        auto t0 = std::chrono::steady_clock::now();
                        auto cd = cirno_search.EvaluateCube(b, ci, c_cfg.ply, c_cfg.blend_cube, c_cfg.cube_3ply_margin,
                                                            c_cfg.screen_cube, c_cfg.scr_margin_2p);
                        tot_cirno_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        const bool expanded_2p = (prof.cube_2ply_calls > b2_before);
                        opp_takes = cd.should_take;

                        auto scd = sage.analyze_cube_nply(ToSageBoard(b), ToSageCube(ci), oracle_ply, false, sage_threads);
                        if (opp_takes != scd.should_take) {
                            // Responder loses |dt - 1.0| normalized to current cube
                            const float loss = std::fabs(scd.equity_dt - 1.0f);
                            if (loss > 1e-4f) {
                                tk_tot.add(loss, ci.cube_value);
                                if (!opp_takes && scd.should_take) tk_wrong_drop.add(loss, ci.cube_value);
                                else tk_wrong_take.add(loss, ci.cube_value);
                                if (expanded_2p) tk_2ply_exp.add(loss, ci.cube_value);
                                else tk_1ply_gated.add(loss, ci.cube_value);
                                if (ci.cube_value == 1) tk_c1.add(loss, ci.cube_value);
                                else tk_c2p.add(loss, ci.cube_value);
                            }
                        }
                    }
                    if (!opp_takes) break;
                    ci.cube_value *= 2;
                    ci.owner = CubeOwner::OPPONENT;
                }
            }

            int d1 = die(rng), d2 = die(rng);
            if (turn == 0) { while (d1 == d2) { d1 = die(rng); d2 = die(rng); } }

            Board next_b{};
            if (cirno_turn) {
                ++total_chk;
                auto t0 = std::chrono::steady_clock::now();
                auto mvs = cirno_search.EvaluateChecker(b, d1, d2, ci, c_cfg);
                tot_cirno_ms += 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                next_b = mvs[0].board;

                if (mvs.size() > 1) {
                    auto smvs = sage.analyze_checker_nply(ToSageBoard(b), d1, d2, ToSageCube(ci), oracle_ply, 5, 0.08f, false, nullptr, sage_threads);
                    const Board sbest = FromSageBoard(smvs[0].board);
                    if (!(next_b == sbest)) {
                        // Find Cirno's move in smvs
                        float loss = 0.0f;
                        for (const auto& sm : smvs) {
                            if (FromSageBoard(sm.board) == next_b) {
                                loss = std::max(0.0f, smvs[0].equity - sm.equity);
                                break;
                            }
                        }
                        if (loss > 1e-4f) {
                            chk_tot.add(loss, ci.cube_value);
                            // Did sbest survive into Cirno's top-k2?
                            // Check if sbest was evaluated at 1-ply within th2/k2
                            // Quick exact check using a 1-ply call without touching prof
                            SearchConfig c1 = c_cfg; c1.ply = 1;
                            cirno_search.profile = nullptr;
                            auto m1 = cirno_search.EvaluateChecker(b, d1, d2, ci, c1);
                            cirno_search.profile = &prof;
                            int n_surv = 1;
                            for (int i = 1; i < int(m1.size()) && n_surv < k2; ++i) {
                                if (m1[0].equity - m1[size_t(i)].equity <= th2) ++n_surv;
                                else break;
                            }
                            bool in_surv = false;
                            for (int i = 0; i < n_surv; ++i) if (m1[size_t(i)].board == sbest) in_surv = true;
                            if (!in_surv) chk_pruned.add(loss, ci.cube_value);
                            else chk_rank.add(loss, ci.cube_value);

                            if (ci.owner == CubeOwner::CENTERED) chk_cent.add(loss, ci.cube_value);
                            else if (ci.owner == CubeOwner::PLAYER) chk_myown.add(loss, ci.cube_value);
                            else chk_oppown.add(loss, ci.cube_value);

                            if (IsBearoff(b)) chk_bearoff.add(loss, ci.cube_value);
                            else if (IsRace(b)) chk_race.add(loss, ci.cube_value);
                            else chk_contact.add(loss, ci.cube_value);
                        }
                    }
                }
            } else {
                ++s_total_chk;
                auto smvs = sage.analyze_checker_nply(ToSageBoard(b), d1, d2, ToSageCube(ci), 2, 5, 0.08f, false, nullptr, sage_threads);
                next_b = FromSageBoard(smvs[0].board);
                if (oracle_ply >= 3 && smvs.size() > 1) {
                    auto omvs = sage.analyze_checker_nply(ToSageBoard(b), d1, d2, ToSageCube(ci), oracle_ply, 5, 0.08f, false, nullptr, sage_threads);
                    if (!(next_b == FromSageBoard(omvs[0].board))) {
                        float loss = 0.0f;
                        for (const auto& om : omvs) {
                            if (FromSageBoard(om.board) == next_b) { loss = std::max(0.0f, omvs[0].equity - om.equity); break; }
                        }
                        if (loss > 1e-4f) {
                            s_chk_tot.add(loss, ci.cube_value);
                            if (IsRace(b)) s_chk_race.add(loss, ci.cube_value);
                            else if (!IsBearoff(b)) s_chk_contact.add(loss, ci.cube_value);
                        }
                    }
                }
            }

            if (CheckGameOver(next_b) != 0) break;
            b = FlipBoard(next_b);
            ci = ci.Flip();
            cirno_turn = !cirno_turn;
        }
    }

    const double inv_g = 1.0 / double(std::max(1, n_games));
    const double inv_m = 1.0 / double(std::max(1, total_chk));
    std::printf("================================================================================\n");
    std::printf("FORENSIC CUBEFUL LOSS & LATENCY LEDGER (%d games vs Sage %s %dP, %d moves)\n",
                n_games, sage.is_stage14() ? "S14" : "S13", oracle_ply, total_chk);
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("1. LATENCY BREAKDOWN (Total Cirno = %.3f ms/move | %.1f ms/game):\n",
                tot_cirno_ms * inv_m, tot_cirno_ms * inv_g);
    std::printf("   Cube 1-ply check  : %.3f ms/mv  (%lld calls)\n", prof.cube_1ply_ms * inv_m, (long long)prof.cube_calls);
    std::printf("   Cube 2-ply movegen: %.3f ms/mv  (%lld triggered = %.1f%%, avg %.1f uniq bds)\n",
                prof.cube_2ply_movegen_ms * inv_m, (long long)prof.cube_2ply_calls,
                100.0 * double(prof.cube_2ply_calls) / std::max(1.0, double(prof.cube_calls)),
                double(prof.cube_2ply_boards) / std::max(1.0, double(prof.cube_2ply_calls)));
    std::printf("   Cube 2-ply NN eval: %.3f ms/mv\n", prof.cube_2ply_eval_ms * inv_m);
    std::printf("   Chk  1-ply movegen: %.3f ms/mv  (avg %.1f NN bds/mv)\n",
                prof.chk_1ply_movegen_ms * inv_m, double(prof.chk_1ply_boards) * inv_m);
    std::printf("   Chk  1-ply NN eval: %.3f ms/mv\n", prof.chk_1ply_eval_ms * inv_m);
    std::printf("   Chk  2-ply movegen: %.3f ms/mv  (%lld triggered = %.1f%%, avg k=%.2f, avg %.1f uniq bds)\n",
                prof.chk_2ply_movegen_ms * inv_m, (long long)prof.chk_2ply_calls,
                100.0 * double(prof.chk_2ply_calls) / std::max(1.0, double(prof.chk_calls)),
                double(prof.chk_2ply_surv_sum) / std::max(1.0, double(prof.chk_2ply_calls)),
                double(prof.chk_2ply_boards) / std::max(1.0, double(prof.chk_2ply_calls)));
    std::printf("   Chk  2-ply NN eval: %.3f ms/mv\n", prof.chk_2ply_eval_ms * inv_m);
    std::printf("   Chk  2-ply backup : %.3f ms/mv\n", prof.chk_2ply_backup_ms * inv_m);
    if (prof.chk_3ply_calls > 0) {
        std::printf("   Chk  3-ply total  : %.3f ms/mv  (%lld triggered = %.1f%%, avg %.1f uniq bds)\n",
                    prof.chk_3ply_ms * inv_m, (long long)prof.chk_3ply_calls,
                    100.0 * double(prof.chk_3ply_calls) / std::max(1.0, double(prof.chk_calls)),
                    double(prof.chk_3ply_boards) / std::max(1.0, double(prof.chk_3ply_calls)));
    }
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("2. EQUITY LOSS LEDGER vs Sage %s %dP ORACLE (millipoints / game; 1000 mp = 1 PPG):\n",
                sage.is_stage14() ? "S14" : "S13", oracle_ply);
    const double tot_mp = (dbl_tot.mp_loss + tk_tot.mp_loss + chk_tot.mp_loss) * inv_g;
    std::printf("   TOTAL EQUITY LOSS : %7.1f mp/game  (%.4f PPG equivalent)\n", tot_mp, tot_mp / 1000.0);
    std::printf("   [CUBE DOUBLES]    : %7.1f mp/game  (%d errs / %d opps)\n", dbl_tot.mp_loss * inv_g, dbl_tot.count, total_dbl_opp);
    std::printf("     - Missed double : %7.1f mp/g (%d) | Early dbl: %6.1f (%d) | Too-good: %6.1f (%d)\n",
                dbl_missed.mp_loss * inv_g, dbl_missed.count, dbl_early.mp_loss * inv_g, dbl_early.count,
                dbl_toogood.mp_loss * inv_g, dbl_toogood.count);
    std::printf("     - 1-ply gated   : %7.1f mp/g (%d) | 2-ply exp: %6.1f (%d)\n",
                dbl_1ply_gated.mp_loss * inv_g, dbl_1ply_gated.count, dbl_2ply_exp.mp_loss * inv_g, dbl_2ply_exp.count);
    std::printf("     - Centered      : %7.1f mp/g (%d) | Owned    : %6.1f (%d)\n",
                dbl_cent.mp_loss * inv_g, dbl_cent.count, dbl_owned.mp_loss * inv_g, dbl_owned.count);
    std::printf("   [CUBE TAKE/DROP]  : %7.1f mp/game  (%d errs / %d opps)\n", tk_tot.mp_loss * inv_g, tk_tot.count, total_tk_opp);
    std::printf("     - Wrong drop    : %7.1f mp/g (%d) | Wrong take: %6.1f (%d)\n",
                tk_wrong_drop.mp_loss * inv_g, tk_wrong_drop.count, tk_wrong_take.mp_loss * inv_g, tk_wrong_take.count);
    std::printf("     - 1-ply gated   : %7.1f mp/g (%d) | 2-ply exp : %6.1f (%d)\n",
                tk_1ply_gated.mp_loss * inv_g, tk_1ply_gated.count, tk_2ply_exp.mp_loss * inv_g, tk_2ply_exp.count);
    std::printf("     - Cube 1->2     : %7.1f mp/g (%d) | Cube 2->4+: %6.1f (%d)\n",
                tk_c1.mp_loss * inv_g, tk_c1.count, tk_c2p.mp_loss * inv_g, tk_c2p.count);
    std::printf("   [CHECKER PLAY]    : %7.1f mp/game  (%d errs / %d moves)\n", chk_tot.mp_loss * inv_g, chk_tot.count, total_chk);
    std::printf("     - Pruned (<2P)  : %7.1f mp/g (%d) | 2-ply rank: %6.1f (%d)\n",
                chk_pruned.mp_loss * inv_g, chk_pruned.count, chk_rank.mp_loss * inv_g, chk_rank.count);
    std::printf("     - Centered      : %7.1f mp/g (%d) | MyOwn: %6.1f (%d) | OppOwn: %6.1f (%d)\n",
                chk_cent.mp_loss * inv_g, chk_cent.count, chk_myown.mp_loss * inv_g, chk_myown.count,
                chk_oppown.mp_loss * inv_g, chk_oppown.count);
    std::printf("     - Contact       : %7.1f mp/g (%d) | Race : %6.1f (%d) | Bearoff: %6.1f (%d)\n",
                chk_contact.mp_loss * inv_g, chk_contact.count, chk_race.mp_loss * inv_g, chk_race.count,
                chk_bearoff.mp_loss * inv_g, chk_bearoff.count);
    auto pr_cb = [](const char* nm, const CubeBiasAcc& a) {
        if (a.n <= 0) return;
        std::printf("   %-12s (n=%4d): dND=%+.4f | dDT=%+.4f | d(DT-ND)=%+.4f\n",
                    nm, a.n, a.sum_dnd / a.n, a.sum_ddt / a.n, a.sum_dg / a.n);
    };
    std::printf("3. CUBE 2P/3P CALIBRATION BIAS (Cirno - Sage):\n");
    pr_cb("ALL", cb_all); pr_cb("Contact", cb_contact); pr_cb("Race", cb_race); pr_cb("Bearoff", cb_bo);
    pr_cb("Centered", cb_cent); pr_cb("Owned", cb_own);
    if (oracle_ply >= 3) {
        const double stot = (s_dbl_tot.mp_loss + s_tk_tot.mp_loss + s_chk_tot.mp_loss) * inv_g;
        std::printf("4. BENCHMARK OPPONENT (Sage %s 2P) vs SAME %dP ORACLE (%d moves):\n",
                    sage.is_stage14() ? "S14" : "S13", oracle_ply, s_total_chk);
        std::printf("   SAGE 2P TOTAL LOSS: %7.1f mp/game  (Cube=%.1f [dbl=%.1f tk=%.1f] | Chk=%.1f [con=%.1f race=%.1f])\n",
                    stot, (s_dbl_tot.mp_loss + s_tk_tot.mp_loss) * inv_g,
                    s_dbl_tot.mp_loss * inv_g, s_tk_tot.mp_loss * inv_g,
                    s_chk_tot.mp_loss * inv_g, s_chk_contact.mp_loss * inv_g, s_chk_race.mp_loss * inv_g);
    }
    std::printf("================================================================================\n");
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
    std::string in_c9d    = "data/train.c9d";
    int n_selfplay = 120000, n_games = 600, n_pairs = 100, threads = 8, sage_threads = 1, teacher_ply = 2;
    int cirno_ply = 2, sage_ply = 1, k2 = 8, k3 = 3, rk3 = 2, hybrid_thresh = 24, oracle_ply = 2;
    uint32_t dagger_seed = 55555u;
    bool has_seed = false;
    float th2 = 0.10f, th3 = 0.045f, gate3 = 0.045f, gate3_owned = 0.045f;
    float blend_chk = 0.0f, blend_3p = 0.0f, blend_cube = 0.0f, cube_3ply_margin = 0.0f;
    bool use_screen = false, screen_cube = false, use_screen_1p = false, race_only = false, high_only = false;
    int skip_n = 0;
    float scr_margin_1p = 0.35f, scr_margin_2p = 0.22f, scr_margin_3p = 0.16f;
    int scr_max_1p = 16, scr_min_c = 5, scr_max_c = 9, scr_max_3p = 3;
    bool use_metal = false, cubeful = true, use_stage14 = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--sage-root" && i + 1 < argc) kSageRoot = argv[++i];
        else if (a == "--bearoff" && i + 1 < argc) bearoff_path = argv[++i];
        else if (a == "--out-train" && i + 1 < argc) out_train = argv[++i];
        else if (a == "--out-val" && i + 1 < argc) out_val = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dag = argv[++i];
        else if (a == "--in" && i + 1 < argc) in_c9d = argv[++i];
        else if (a == "--teacher-ply" && i + 1 < argc) teacher_ply = std::atoi(argv[++i]);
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
        else if (a == "--gate3-owned" && i + 1 < argc) gate3_owned = std::atof(argv[++i]);
        else if (a == "--blend-chk" && i + 1 < argc) blend_chk = std::atof(argv[++i]);
        else if (a == "--blend-3p" && i + 1 < argc) blend_3p = std::atof(argv[++i]);
        else if (a == "--blend-cube" && i + 1 < argc) blend_cube = std::atof(argv[++i]);
        else if (a == "--cube3" && i + 1 < argc) cube_3ply_margin = std::atof(argv[++i]);
        else if (a == "--screen") use_screen = true;
        else if (a == "--screen-cube") screen_cube = true;
        else if (a == "--screen-1p") use_screen_1p = true;
        else if (a == "--scr-margin1" && i + 1 < argc) scr_margin_1p = std::atof(argv[++i]);
        else if (a == "--scr-max1" && i + 1 < argc) scr_max_1p = std::atoi(argv[++i]);
        else if (a == "--scr-margin" && i + 1 < argc) scr_margin_2p = std::atof(argv[++i]);
        else if (a == "--scr-margin3" && i + 1 < argc) scr_margin_3p = std::atof(argv[++i]);
        else if (a == "--scr-min-c" && i + 1 < argc) scr_min_c = std::atoi(argv[++i]);
        else if (a == "--scr-max-c" && i + 1 < argc) scr_max_c = std::atoi(argv[++i]);
        else if (a == "--scr-max3" && i + 1 < argc) scr_max_3p = std::atoi(argv[++i]);
        else if (a == "--oracle-ply" && i + 1 < argc) oracle_ply = std::atoi(argv[++i]);
        else if (a == "--race-only") race_only = true;
        else if (a == "--high-only") high_only = true;
        else if (a == "--skip" && i + 1 < argc) skip_n = std::atoi(argv[++i]);
        else if (a == "--hybrid" && i + 1 < argc) hybrid_thresh = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) { dagger_seed = uint32_t(std::strtoul(argv[++i], nullptr, 10)); has_seed = true; }
        else if (a == "--use-metal") use_metal = true;
        else if (a == "--cubeless") cubeful = false;
        else if (a == "--stage14") use_stage14 = true;
    }

    bgbot::DirectCubefulEngine sage = use_stage14
        ? bgbot::DirectCubefulEngine(std::string(kSageRoot) + "/models/sl_s13_cubeful.dcfn",
                                     std::string(kSageRoot) + "/models/sl_s14_search.s14")
        : bgbot::DirectCubefulEngine(std::string(kSageRoot) + "/models/sl_s13_cubeful.dcfn");
    ExactBearoffSolver bo;
    bo.LoadOrGenerate(bearoff_path);

    if (mode == "--verify-rules")  return CmdVerifyRules(sage, bo);
    if (mode == "--build-dataset") return CmdBuildDataset(sage, out_train, out_val, n_selfplay, threads);
    if (mode == "--dagger")        return CmdDagger(sage, bo, ckpt, out_dag, n_games, use_metal, threads, dagger_seed);
    if (mode == "--cube-pairs")    return CmdCubePairs(sage, bo, ckpt, out_dag, n_games, use_metal, threads, dagger_seed);
    if (mode == "--owned-pairs-2p") return CmdOwnedPairs2P(sage, bo, ckpt, out_dag, n_games, use_metal, threads, sage_threads, teacher_ply, has_seed ? dagger_seed : 5000001u);
    if (mode == "--relabel-2p")    return CmdRelabel2P(sage, in_c9d, out_dag, n_selfplay, teacher_ply, threads, race_only, skip_n, high_only);
    if (mode == "--bench-3p")      return CmdBench3P(sage, in_c9d, threads);
    if (mode == "--eval-bench")    return CmdEvalBench(sage, bo, ckpt, use_metal, threads);
    if (mode == "--diagnose")      return CmdDiagnose(sage, bo, ckpt, cirno_ply, n_games, use_metal, threads, sage_threads,
                                                      k2, th2, k3, th3, rk3, gate3, gate3_owned,
                                                      blend_chk, blend_3p, blend_cube, cube_3ply_margin,
                                                      use_screen, screen_cube, use_screen_1p, scr_margin_1p, scr_max_1p,
                                                      scr_margin_2p, scr_margin_3p, scr_min_c, scr_max_c, scr_max_3p,
                                                      hybrid_thresh, oracle_ply, has_seed ? dagger_seed : 7770001u);
    if (mode == "--h2h")           return CmdH2H(sage, bo, ckpt, cirno_ply, sage_ply, n_pairs,
                                                 cubeful, use_metal, threads, sage_threads,
                                                 k2, th2, k3, th3, rk3, gate3, gate3_owned,
                                                 blend_chk, blend_3p, blend_cube, cube_3ply_margin,
                                                 use_screen, screen_cube, use_screen_1p, scr_margin_1p, scr_max_1p,
                                                 scr_margin_2p, scr_margin_3p, scr_min_c, scr_max_c, scr_max_3p,
                                                 hybrid_thresh, has_seed ? dagger_seed : 900001u);
    std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
