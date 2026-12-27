// =============================================================================
// Cirno9bg — Standalone Pure-C++20 CPU Reference Engine, Verifier & MP-2S Trainer
// Zero external dependencies. Supports: test, eval, bench, train, play.
// =============================================================================
#include "backgammon.h"
#include "cirno9bg_bearoff.h"
#include "cirno9bg_cpu_ref.h"
#include "cirno9bg_search.h"
#include "mp2s_optimizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace cirno9bg;

// Compact binary dataset format for super-fast zero-parse loading ("C9D1")
struct BinaryBgHeader {
    uint32_t magic = 0x31443943u; // "C9D1"
    uint32_t version = 1u;
    uint32_t count = 0u;
    uint32_t flags = 0u;
};

static bool LoadBinaryDataset(const std::string& path, std::vector<BgTrainSample>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    BinaryBgHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || hdr.magic != 0x31443943u) return false;
    out.resize(hdr.count);
    f.read(reinterpret_cast<char*>(out.data()), size_t(hdr.count) * sizeof(BgTrainSample));
    return bool(f);
}

static bool LoadTextRolloutFile(const std::string& path, std::vector<BgTrainSample>& out,
                                int max_rows = -1, float weight = 1.0f) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    int added = 0;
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
        for (int i = 0; i < 5; ++i) smp.probs[i] = p[i];
        smp.has_cf = 0;
        smp.weight = weight;
        out.push_back(smp);
        if (max_rows > 0 && ++added >= max_rows) break;
    }
    return true;
}

static void PrintUsage() {
    std::printf(
        "Cirno9bg Pure-CPU Reference Engine & MP-2S Trainer (31,938 params <= 32,000)\n"
        "Usage:\n"
        "  ./cirno9bg_cpu test  [--ckpt weights/cirno9bg_champion.c9bg] [--bearoff weights/bearoff_1sided.c9bo]\n"
        "  ./cirno9bg_cpu bench [--ckpt weights/cirno9bg_champion.c9bg] [--iters 200] [--threads 8]\n"
        "  ./cirno9bg_cpu eval  [--ckpt weights/cirno9bg_champion.c9bg] [--ply 2] [--d1 3] [--d2 1]\n"
        "  ./cirno9bg_cpu train --data <file.c9d|rollout.txt> [--val <file>] --out <ckpt.c9bg>\n"
        "                       [--epochs 30] [--batch 256] [--lr 3e-3] [--threads 8] [--init <ckpt>]\n");
}

int main(int argc, char** argv) {
    InitBgGeoTables();
    if (argc < 2) { PrintUsage(); return 0; }
    std::string cmd = argv[1];
    std::string ckpt = "weights/cirno9bg_champion.c9bg";
    std::string bearoff_path = "weights/bearoff_1sided.c9bo";
    std::string data_path, val_path, out_path = "weights/cirno9bg_champion.c9bg", init_path;
    int epochs = 30, batch = 256, threads = 8, iters = 200, ply = 2, d1 = 3, d2 = 1;
    float lr_max = 3.0e-3f, lr_min = 3.0e-5f, wd = 0.01f, lam_eq = 2.0f, lam_cf = 1.5f;
    bool use_adamw = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--ckpt" || a == "-c") && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--bearoff" && i + 1 < argc) bearoff_path = argv[++i];
        else if (a == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (a == "--val" && i + 1 < argc) val_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--init" && i + 1 < argc) init_path = argv[++i];
        else if (a == "--epochs" && i + 1 < argc) epochs = std::atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--ply" && i + 1 < argc) ply = std::atoi(argv[++i]);
        else if (a == "--d1" && i + 1 < argc) d1 = std::atoi(argv[++i]);
        else if (a == "--d2" && i + 1 < argc) d2 = std::atoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr_max = std::atof(argv[++i]);
        else if (a == "--wd" && i + 1 < argc) wd = std::atof(argv[++i]);
        else if (a == "--lam-eq" && i + 1 < argc) lam_eq = std::atof(argv[++i]);
        else if (a == "--lam-cf" && i + 1 < argc) lam_cf = std::atof(argv[++i]);
        else if (a == "--adamw") use_adamw = true;
    }

    if (cmd == "test") {
        CirnoSpec sp = CirnoSpec::Build(1);
        std::vector<float> P;
        std::ifstream f(ckpt);
        if (f.good()) { sp = LoadCkpt(ckpt, P); }
        else { P = InitParams(sp); }
        ExactBearoffSolver bo;
        bo.LoadOrGenerate(bearoff_path);
        const bool pass = RunVerificationGates(sp, P, &bo);
        return pass ? 0 : 1;
    }

    if (cmd == "bench") {
        CirnoCpuModel model;
        std::ifstream f(ckpt);
        if (f.good()) model.Load(ckpt);
        else { CirnoSpec sp = CirnoSpec::Build(1); model.Init(sp, InitParams(sp)); }
        ExactBearoffSolver bo;
        bo.LoadOrGenerate(bearoff_path);

        auto t0 = std::chrono::steady_clock::now();
        float sink = 0.0f;
        for (int i = 0; i < iters; ++i) sink += model.EvalNeural(kStartingBoard).cl_equity;
        double ms1 = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (sink == 1e30f) std::printf("%f", sink);

        std::vector<Board> batch_b(256, kStartingBoard);
        std::vector<BgEval> batch_e(256);
        auto t1 = std::chrono::steady_clock::now();
        for (int r = 0; r < 10; ++r) EvalBatchCpu(model, &bo, batch_b.data(), 256, batch_e.data(), threads);
        double ms_b = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

        CirnoSearchEngine search(
            [&](const Board* b, int n, BgEval* o) { EvalBatchCpu(model, &bo, b, n, o, threads); }, &bo);
        CubeState ci{};
        SearchConfig c1; c1.ply = 1;
        SearchConfig c2; c2.ply = 2;
        auto t2 = std::chrono::steady_clock::now();
        for (int r = 0; r < 20; ++r) search.EvaluateChecker(kStartingBoard, 3, 1, ci, c1);
        double ms_p1 = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() / 20.0;

        auto t3 = std::chrono::steady_clock::now();
        for (int r = 0; r < 5; ++r) search.EvaluateChecker(kStartingBoard, 3, 1, ci, c2);
        double ms_p2 = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count() / 5.0;

        std::printf("Cirno9bg CPU Benchmark [%s | %d params = %.2f KB Q1.15 / %.2f KB INT8 | K=%d+%d+Km%d]\n",
                    model.sp.name.c_str(), model.sp.total_params,
                    model.sp.total_params * 2.0 / 1024.0, model.sp.total_params / 1024.0,
                    model.sp.K1, model.sp.K2, model.sp.Km);
        std::printf("  1-Core Neural Eval : %.3f ms/board (%.1f bd/s)\n", ms1 / iters, 1000.0 * iters / ms1);
        std::printf("  %d-Thread Batch-256 : %.2f ms/batch (%.1f K bd/s)\n", threads, ms_b / 10.0, 2560.0 / ms_b);
        std::printf("  Search 1-ply (3-1) : %.3f ms/move\n", ms_p1);
        std::printf("  Search 2-ply (3-1) : %.2f ms/move\n", ms_p2);
        return 0;
    }

    if (cmd == "eval") {
        CirnoCpuModel model;
        model.Load(ckpt);
        ExactBearoffSolver bo;
        bo.LoadOrGenerate(bearoff_path);
        CirnoSearchEngine search(
            [&](const Board* b, int n, BgEval* o) { EvalBatchCpu(model, &bo, b, n, o, threads); }, &bo);
        CubeState ci{};
        SearchConfig cfg; cfg.ply = ply;
        auto t0 = std::chrono::steady_clock::now();
        auto res = search.EvaluateChecker(kStartingBoard, d1, d2, ci, cfg);
        double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%s", FormatBoardAscii(res[0].board).c_str());
        std::printf("Cirno9bg %d-ply (%d-%d): best cf_eq=%+.4f cl_eq=%+.4f | P(win)=%.1f%% gw=%.1f%% gl=%.1f%% | %.2f ms\n",
                    ply, d1, d2, res[0].equity, res[0].cl_equity,
                    100.0f * res[0].eval.probs[0], 100.0f * res[0].eval.probs[1], 100.0f * res[0].eval.probs[3], ms);
        return 0;
    }

    if (cmd == "train") {
        if (data_path.empty()) { std::fprintf(stderr, "Missing --data\n"); return 1; }
        std::vector<BgTrainSample> train_ds, val_ds;
        if (!LoadBinaryDataset(data_path, train_ds)) {
            if (!LoadTextRolloutFile(data_path, train_ds)) {
                std::fprintf(stderr, "Failed to load --data %s\n", data_path.c_str());
                return 1;
            }
        }
        if (!val_path.empty()) {
            if (!LoadBinaryDataset(val_path, val_ds)) LoadTextRolloutFile(val_path, val_ds);
        } else if (train_ds.size() > 2000) {
            const size_t nv = std::min<size_t>(2000, train_ds.size() / 10);
            val_ds.assign(train_ds.end() - nv, train_ds.end());
            train_ds.resize(train_ds.size() - nv);
        }

        CirnoSpec sp = CirnoSpec::Build(1);
        std::vector<float> P = init_path.empty() ? InitParams(sp, 20261226u) : std::vector<float>{};
        if (!init_path.empty()) sp = LoadCkpt(init_path, P);

        opt::Mp2sHybridOptimizer mp2s;
        auto mats = sp.BuildMp2sMatrices();
        mp2s.Init(sp.total_params, sp.decay_mask, mats, 160);
        mp2s.rms_mult = 0.25;
        mp2s.mat_lr_mult = 1.40;
        mp2s.refresh_every = 10;

        // AdamW fallback state
        std::vector<float> am(size_t(sp.total_params), 0.0f), av(size_t(sp.total_params), 0.0f);
        int adam_step = 0;

        opt::WsdSchedule wsd;
        wsd.lr_max = lr_max;
        wsd.lr_min = lr_min;
        wsd.warmup_frac = 0.05f;
        wsd.quench_start = 0.78f;

        const int N_tr = int(train_ds.size());
        const int steps_ep = std::max(1, N_tr / batch);
        const int total_steps = epochs * steps_ep;
        const int swa_tail = std::min(8, std::max(1, epochs / 5));

        std::printf("================================================================================\n");
        std::printf("CIRNO9BG TRAINER [%s | %d params | %s + WSD 1-sqrt(q) + SWA(%d)]\n",
                    sp.name.c_str(), sp.total_params, use_adamw ? "AdamW" : "MP-2S(p=1/4,rms_graft)", swa_tail);
        std::printf("  Train=%d | Val=%zu | Epochs=%d | Batch=%d | Steps/ep=%d | Threads=%d\n",
                    N_tr, val_ds.size(), epochs, batch, steps_ep, threads);

        std::vector<int> perm(static_cast<size_t>(N_tr));
        for (int i = 0; i < N_tr; ++i) perm[size_t(i)] = i;
        std::mt19937 rng(20261226u);
        std::vector<BgTrainSample> mb(static_cast<size_t>(batch));
        std::vector<float> G;
        std::vector<double> swa_sum(size_t(sp.total_params), 0.0);
        int swa_cnt = 0;
        double best_val_mae = 1e9;
        int global_step = 0;

        for (int ep = 1; ep <= epochs; ++ep) {
            const auto t0 = std::chrono::steady_clock::now();
            std::shuffle(perm.begin(), perm.end(), rng);
            double tr_loss = 0.0;
            for (int st = 0; st < steps_ep; ++st) {
                for (int b = 0; b < batch; ++b) mb[size_t(b)] = train_ds[size_t(perm[size_t(st * batch + b)])];
                const float prog = float(global_step) / float(std::max(1, total_steps - 1));
                const float lr = wsd.Eval(prog);
                const float loss = ForwardBackwardBatch(sp, P, mb.data(), batch, G, lam_eq, lam_cf, threads);
                tr_loss += double(loss);
                if (!use_adamw) {
                    mp2s.Step(P.data(), G.data(), lr, wd, 1.0f, std::min(threads, 8));
                } else {
                    ++adam_step;
                    double gsq = 0.0;
                    for (float g : G) gsq += double(g) * double(g);
                    const float gsc = (gsq > 1.0) ? float(1.0 / std::sqrt(gsq)) : 1.0f;
                    const float ib1 = 1.0f / (1.0f - std::pow(0.9f, float(adam_step)));
                    const float ib2 = 1.0f / (1.0f - std::pow(0.999f, float(adam_step)));
                    for (int i = 0; i < sp.total_params; ++i) {
                        const float g = G[size_t(i)] * gsc;
                        am[size_t(i)] = 0.9f * am[size_t(i)] + 0.1f * g;
                        av[size_t(i)] = 0.999f * av[size_t(i)] + 0.001f * g * g;
                        if (sp.decay_mask[size_t(i)]) P[size_t(i)] *= (1.0f - lr * wd);
                        P[size_t(i)] -= lr * (am[size_t(i)] * ib1) / (std::sqrt(av[size_t(i)] * ib2) + 1e-8f);
                    }
                }
                ++global_step;
            }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            // Validation MAE (cl_equity & cf_equity)
            CirnoCpuModel eval_m;
            eval_m.Init(sp, P);
            std::vector<Board> vb(val_ds.size());
            std::vector<BgEval> ve(val_ds.size());
            for (size_t i = 0; i < val_ds.size(); ++i) vb[i] = val_ds[i].board;
            EvalBatchCpu(eval_m, nullptr, vb.data(), int(vb.size()), ve.data(), threads);
            double mae_cl = 0.0, mae_cf = 0.0;
            int n_cf = 0;
            for (size_t i = 0; i < val_ds.size(); ++i) {
                const double t_eq = (2.0 * val_ds[i].probs[0] - 1.0)
                                  + (val_ds[i].probs[1] - val_ds[i].probs[3])
                                  + (val_ds[i].probs[2] - val_ds[i].probs[4]);
                mae_cl += std::fabs(double(ve[i].cl_equity) - t_eq);
                if (val_ds[i].has_cf) {
                    ++n_cf;
                    for (int c = 0; c < 4; ++c) mae_cf += 0.25 * std::fabs(double(ve[i].cf[c]) - double(val_ds[i].cf[c]));
                }
            }
            if (!val_ds.empty()) mae_cl /= double(val_ds.size());
            if (n_cf > 0) mae_cf /= double(n_cf);

            const float lr_cur = wsd.Eval(float(global_step - 1) / float(std::max(1, total_steps - 1)));
            std::printf("  ep %3d/%d | lr=%.2e | tr_loss=%.4f | val_cl_MAE=%.4f | val_cf_MAE=%.4f | %.1fs\n",
                        ep, epochs, lr_cur, tr_loss / steps_ep, mae_cl, mae_cf, sec);
            std::fflush(stdout);

            const double metric = mae_cl + (n_cf > 0 ? 0.5 * mae_cf : 0.0);
            if (metric < best_val_mae) {
                best_val_mae = metric;
                SaveCkpt(out_path + ".best", sp, P);
            }
            if (ep > epochs - swa_tail) {
                for (int i = 0; i < sp.total_params; ++i) swa_sum[size_t(i)] += double(P[size_t(i)]);
                ++swa_cnt;
            }
        }
        if (swa_cnt > 0) {
            std::vector<float> P_swa(size_t(sp.total_params));
            for (int i = 0; i < sp.total_params; ++i) P_swa[size_t(i)] = float(swa_sum[size_t(i)] / double(swa_cnt));
            SaveCkpt(out_path, sp, P_swa);
            std::printf("Saved SWA(%d) checkpoint to %s (best single-epoch: %s.best)\n",
                        swa_cnt, out_path.c_str(), out_path.c_str());
        } else {
            SaveCkpt(out_path, sp, P);
        }
        return 0;
    }

    PrintUsage();
    return 1;
}
