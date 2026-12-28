// =============================================================================
// Cirno9bg — Apple Silicon Metal 3.1 CLI (test, bench, eval)
// =============================================================================
#include "cirno9bg_metal_engine.h"
#include "cirno9bg_search.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace cirno9bg;

int main(int argc, char** argv) {
    InitBgGeoTables();
    std::string cmd = (argc >= 2) ? argv[1] : "bench";
    std::string ckpt = "../weights/cirno9bg_champion.c9bg";
    std::string bearoff_path = "../weights/bearoff_1sided.c9bo";
    int iters = 100, ply = 2, d1 = 3, d2 = 1;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--ckpt" || a == "-c") && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--bearoff" && i + 1 < argc) bearoff_path = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--ply" && i + 1 < argc) ply = std::atoi(argv[++i]);
        else if (a == "--d1" && i + 1 < argc) d1 = std::atoi(argv[++i]);
        else if (a == "--d2" && i + 1 < argc) d2 = std::atoi(argv[++i]);
    }

    CirnoSpec sp = CirnoSpec::Build(1);
    std::vector<float> P;
    {
        std::ifstream f(ckpt);
        if (f.good()) sp = LoadCkpt(ckpt, P);
        else P = InitParams(sp);
    }
    ExactBearoffSolver bo;
    bo.LoadOrGenerate(bearoff_path);

    CirnoMetalEngine metal;
    if (!metal.Init(sp, P, 8192)) {
        std::fprintf(stderr, "Failed to initialize Apple Silicon Metal 3.1 engine.\n");
        return 1;
    }
    std::printf("Cirno9bg Apple Silicon Metal 3.1 | %s | %d params (%.2f KB Q1.15 / %.2f KB INT8)\n",
                metal.DeviceInfo().c_str(), sp.total_params,
                sp.total_params * 2.0 / 1024.0, sp.total_params / 1024.0);

    if (cmd == "test") {
        CirnoCpuModel cpu;
        cpu.Init(sp, P);
        std::vector<Board> probe;
        std::mt19937 rng(20261226u);
        Board b = kStartingBoard;
        std::vector<Board> mvs;
        for (int i = 0; i < 32; ++i) {
            probe.push_back(b);
            GenerateLegalMoves(b, int(rng() % 6) + 1, int(rng() % 6) + 1, mvs);
            b = FlipBoard(mvs[rng() % mvs.size()]);
        }
        std::vector<BgEval> m_ev(probe.size());
        metal.EvalBatch(probe.data(), int(probe.size()), m_ev.data(), nullptr);
        double max_dcl = 0.0, max_dcf = 0.0, max_dp = 0.0;
        for (size_t i = 0; i < probe.size(); ++i) {
            auto c_ev = cpu.EvalNeural(probe[i]);
            max_dcl = std::max(max_dcl, std::fabs(double(m_ev[i].cl_equity) - double(c_ev.cl_equity)));
            for (int c = 0; c < 4; ++c)
                max_dcf = std::max(max_dcf, std::fabs(double(m_ev[i].cf[c]) - double(c_ev.cf[c])));
            for (int k = 0; k < 5; ++k)
                max_dp = std::max(max_dp, std::fabs(double(m_ev[i].probs[k]) - double(c_ev.probs[k])));
        }
        const bool ok = (max_dcl < 5e-3 && max_dcf < 5e-3 && max_dp < 5e-3);
        std::printf("  [Metal 3.1 vs CPU Parity] 32 boards | max|dCl|=%.2e | max|dCf|=%.2e | max|dP|=%.2e -> [%s]\n",
                    max_dcl, max_dcf, max_dp, ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    if (cmd == "profile") {
        for (int bsz : {16, 64, 384, 1536}) metal.ProfileKernels(bsz, iters);
        return 0;
    }

    if (cmd == "bench") {
        for (int bsz : {32, 128, 512, 2048, 4096}) {
            const double ms = metal.BenchmarkBatch(bsz, iters);
            std::printf("  Metal Batch-%-4d : %.3f ms/batch (%.1f K bd/s)\n",
                        bsz, ms, double(bsz) / ms);
        }
        CirnoSearchEngine search(
            [&](const Board* b, int n, BgEval* o) { metal.EvalBatch(b, n, o, &bo); }, &bo);
        CubeState ci{};
        for (int p : {1, 2, 3}) {
            SearchConfig cfg; cfg.ply = p;
            const int reps = (p == 3) ? 3 : 20;
            search.EvaluateChecker(kStartingBoard, 3, 1, ci, cfg);
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) search.EvaluateChecker(kStartingBoard, 3, 1, ci, cfg);
            double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("  Metal Search %d-ply (3-1) : %.3f ms/move\n", p, ms);
        }
        return 0;
    }

    if (cmd == "eval") {
        CirnoSearchEngine search(
            [&](const Board* b, int n, BgEval* o) { metal.EvalBatch(b, n, o, &bo); }, &bo);
        CubeState ci{};
        SearchConfig cfg; cfg.ply = ply;
        auto t0 = std::chrono::steady_clock::now();
        auto res = search.EvaluateChecker(kStartingBoard, d1, d2, ci, cfg);
        double ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%s", FormatBoardAscii(res[0].board).c_str());
        std::printf("Cirno9bg Metal %d-ply (%d-%d): best cf_eq=%+.4f cl_eq=%+.4f | %.3f ms\n",
                    ply, d1, d2, res[0].equity, res[0].cl_equity, ms);
        return 0;
    }

    return 0;
}
