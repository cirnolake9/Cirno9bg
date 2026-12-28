// =============================================================================
// Cirno9bg — Apple Silicon Metal 3.1 C++ Interface (Zero-Copy Unified Memory)
// Reusable by both mac/cirno9bg_metal CLI and tools/bench_vs_opensage!
// =============================================================================
#pragma once

#include "backgammon.h"
#include "cirno9bg_bearoff.h"
#include "cirno9bg_cpu_ref.h"
#include <string>
#include <vector>

namespace cirno9bg {

class CirnoMetalEngine {
public:
    CirnoMetalEngine();
    ~CirnoMetalEngine();

    CirnoMetalEngine(const CirnoMetalEngine&) = delete;
    CirnoMetalEngine& operator=(const CirnoMetalEngine&) = delete;

    bool Init(const CirnoSpec& sp, const std::vector<float>& P, int max_batch = 8192);
    bool IsReady() const;
    std::string DeviceInfo() const;

    // Batched evaluation with exact terminal & 1-sided bearoff short-circuit
    void EvalBatch(const Board* boards, int n, BgEval* out,
                   const ExactBearoffSolver* bearoff = nullptr);

    // Direct zero-scan GPU batch for callers that already filtered terminal/bearoff boards
    void EvalBatchPreFiltered(const Board* boards, int n, BgEval* out);

    // Pure neural GPU throughput benchmark (zero-copy single command buffer)
    double BenchmarkBatch(int B, int iters = 100);

    // Per-kernel Metal GPU timing breakdown (L0, Attn, React, VCycle, Macro)
    void ProfileKernels(int B, int iters = 40);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace cirno9bg
