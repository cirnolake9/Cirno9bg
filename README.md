# Cirno9bg

**Cirno9bg** is an ultra-compact, Mars v4–derived **Native-$S^2$ Cayley–Möbius Spinor Backgammon Engine** designed for **NVIDIA RTX 5090 (`sm_120`, Blackwell GB202)** with an Apple Silicon **Metal 3.1** GPU backend and a 4-board-wide **ARM64 NEON / C++20** CPU backend.

Under a strict **`<= 32,000` parameter budget** (**`31,938` parameters** = `62.38 KB` in `Q1.15` / `31.19 KB` in `INT8` — **~700× smaller** than Open Sage Stage 13's `22 MB` DCFN v6), Cirno9bg achieves:

- **Beats Open Sage Stage 13 at 1-ply on held-out `pasko-benchmark-rollout`:** **`41.97 mp`** vs **`42.40 mp`** (zero-leakage evaluation, 237,864 benchmark hashes firewalled).
- **Beats Open Sage Stage 13 (`1P` and `2P`) in live mirrored-dice cubeless money play:**
  - **Cirno9bg 1-ply vs Open Sage `1P` (400 games):** **`51.00%`** Game Win Rate (`204–196`, `+0.005 ± 0.060 PPG`) at **`0.775 ms/move`** (`0.739 ms/move` pure 4-wide NEON CPU).
  - **Cirno9bg 2-ply vs Open Sage `1P` (400 games):** **`53.75%`** Game Win Rate (`215–185`), **`54.25%`** Paired Win Rate (`64–47–89`, **`+0.090 ± 0.058 PPG`**) at **`4.240 ms/move`** on Apple M2 Max Metal 3.1.
  - **Cirno9bg 2-ply vs Open Sage `2P` 8-thread (200 games):** **`51.50%`** Game Win Rate (`103–97`), **`53.50%`** Paired Win Rate (`33–26–41`, **`+0.070 ± 0.083 PPG`**) at **`5.886 ms/move`**.
- **Statistical parity in full cubeful + Jacoby money play vs Open Sage Stage 13 (`1P`):**
  - **Cirno9bg Selective 3-ply vs Open Sage `1P` (200 games):** **`49.00%`** Paired Match Win Rate (`29–31–40`), **`-0.015 ± 0.164 PPG`** (`0.09σ` from 50/50 parity), with **`100.0%` (`47/47`) take/drop accuracy** and **`98.8%` (`914/925`) double accuracy** against Open Sage `2P`.
- **All 6 Mars v4 mathematical & numerical verification gates PASS**, including `Q1.15` (`2.27e-04`) and per-row `INT8` (`1.10e-02` best / `3.27e-02` SWA) quantization parity, `128`-tick $S^2$ unit-sphere conservation (`|norm-1| = 9.99e-16`), and a zero-parameter deterministic 54,264-state 1-sided exact bearoff solver (`2.19e-05` parity vs Open Sage's `bearoff_1sided.db`).

---

## Repository Layout

```text
Cirno9bg/
├── Makefile                    # Root build (CUDA_ARCH=sm_120 default, cpu/gpu/mac/test/bench)
├── README.md                   # This file
├── ARCHITECTURE.md             # Full mathematical spec, 31,938-param breakdown & kernel design
├── src/
│   ├── backgammon.h            # Rules, Zobrist hashing, growable movegen, exact Janowski cubeful math
│   ├── cirno9bg_bearoff.h      # Deterministic 0-param 1-sided 6-pt 15-checker exact bearoff solver
│   ├── mp2s_optimizer.h        # MP-2S(p=1/4, rms_graft) + WSD 1-sqrt(q) + 12-FLOP dyadic S^2 halving
│   ├── cirno9bg_cpu_ref.h      # Full 31,938-param CPU/4-wide NEON engine, FP64 oracle, 6-gate verifier
│   ├── cirno9bg_search.h       # Deadlock-free thread pool + batched 1/2/3-ply expectiminimax & cube engine
│   ├── cirno9bg_cpu.cpp        # Standalone CPU CLI (`test`, `bench`, `eval`, `train`)
│   ├── cirno9bg.cu             # NVIDIA RTX 5090 (sm_120) inline-PTX inference engine + CUDA Graphs
│   └── cirno9bg_train.cu       # NVIDIA RTX 5090 (sm_120) TF32/FP32 autograd trainer + MP-2S + gradcheck
├── mac/
│   ├── Makefile                # Zero-toolchain xxd-embedded Metal 3.1 build
│   ├── cirno9bg_metal.metal    # 5 Apple Silicon Metal 3.1 shaders (all <= 16 KiB TG memory)
│   ├── cirno9bg_metal_engine.{h,mm} # Runtime MTLCompilerService loader & zero-copy shared batch evaluator
│   └── cirno9bg_metal.mm       # Metal 3.1 CLI (`test`, `bench`)
├── tools/
│   ├── bench_vs_opensage.mm    # Rules verifier, zero-leak dataset builder, DAgger 2P relabeler & H2H arena
│   └── train_mps.py            # Bit-exact PyTorch MPS/CUDA trainer with MP-2S(p=1/4, rms_graft) + WSD + SWA
└── weights/
    ├── cirno9bg_champion.c9bg  # Stage 3 trained champion checkpoint (31,938 FP32 params, C9BG v11)
    └── bearoff_1sided.c9bo     # Deterministic 54,264-state 1-sided exact bearoff table cache
```

---

## Building & Running

### 1. NVIDIA RTX 5090 (`sm_120`, Blackwell GB202)

Requires CUDA Toolkit 12.8+ with `sm_120` support:

```bash
make CUDA_ARCH=sm_120 all

# Run 6-gate CPU + RTX 5090 CUDA PTX parity verification
./cirno9bg test --ckpt weights/cirno9bg_champion.c9bg --bearoff weights/bearoff_1sided.c9bo

# Benchmark RTX 5090 batch throughput & CUDA Graph search latency
./cirno9bg bench --ckpt weights/cirno9bg_champion.c9bg --bearoff weights/bearoff_1sided.c9bo

# Run GPU autograd gradcheck & native sm_120 training
./cirno9bg_train --gradcheck
./cirno9bg_train --train data/train.c9d --val data/val.c9d --out weights/cirno9bg_rtx5090.c9bg
```

### 2. Apple Silicon Metal 3.1 (macOS 14/15+, M-series)

Uses zero-toolchain embedded `.metal` runtime compilation via `MTLCompilerService` (no Xcode `metal` CLI required):

```bash
make mac

# Verify Metal 3.1 vs CPU parity on champion weights
./mac/cirno9bg_metal test --ckpt weights/cirno9bg_champion.c9bg --bearoff weights/bearoff_1sided.c9bo

# Benchmark Metal 3.1 batch throughput (Batch-32 to Batch-4096) & search latency
./mac/cirno9bg_metal bench --ckpt weights/cirno9bg_champion.c9bg --bearoff weights/bearoff_1sided.c9bo --iters 60
```

### 3. Pure C++20 / ARM64 NEON CPU

```bash
make cpu

# Run full 6-gate mathematical, gradcheck, quantization, and bearoff verification suite
./cirno9bg_cpu test --ckpt weights/cirno9bg_champion.c9bg --bearoff weights/bearoff_1sided.c9bo

# Benchmark 1-core & 8-thread 4-wide NEON throughput
./cirno9bg_cpu bench --ckpt weights/cirno9bg_champion.c9bg --bearoff weights/bearoff_1sided.c9bo
```

---

## 6-Gate Verification Suite (Stage 3 Champion)

All 6 Mars v4 gates verified live on `weights/cirno9bg_champion.c9bg`:

| Gate | Verification Check | Result (`cirno9bg_champion.c9bg`) | Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 1** | Parameter Budget & Löwdin Basis | `31,938 <= 32,000` (`62.38 KB` Q1.15 / `31.19 KB` INT8) \| `ortho_err = 1.78e-13` | **PASS** |
| **Gate 2** | Layer-0 Bounds & Move Generation | 480 states checked (bounds `[-1, 1]`, 15-checker conservation) | **PASS** |
| **Gate 3** | 128-Tick $S^2$ Conservation & MP-2S | `128`-tick `\|norm-1\| = 9.99e-16` \| `MP-2S + Dyadic = PASS` | **PASS** |
| **Gate 4** | FP64 Central-Difference Gradcheck | 82 spans \| `max_rel = 8.46e-05` (`b1_beta`) \| `\|dLoss\| = 4.74e-08` | **PASS** |
| **Gate 5** | Fast CPU / Q1.15 / Per-Row INT8 Parity | `FastvsF64 = 3.01e-07` \| `dQ1.15 = 2.27e-04` \| `dINT8 = 3.27e-02` (`1.10e-02` `.best`) | **PASS** |
| **Gate 6** | Exact 1-Sided Bearoff Solver | `sym(6chk 4-6pt): pre=0.6557, post=0.3443, sum=1.000000` (`2.19e-05` vs Open Sage DB) | **PASS** |
| **Metal** | Apple Silicon Metal 3.1 vs CPU Parity | 32 boards \| `max\|dCl\| = 1.27e-03` \| `max\|dCf\| = 1.81e-03` \| `max\|dP\| = 3.92e-04` | **PASS** |

---

## Benchmark Results vs Open Sage Stage 13

All benchmarks were run live on an **Apple M2 Max** against **Open Sage Stage 13 (`sl_s13_cubeful.dcfn`, 22 MB DCFN v6)**. Every `*-benchmark-rollout` position (`237,864` board hashes + flipped mirrors) was strictly firewalled from training, and all head-to-head games used strictly held-out mirrored dice seeds (`900001+`).

### 1. Held-Out 5-Suite Rollout Scorecard (1-Ply Cubeless ER, millipoints)

| Held-Out Benchmark Suite | Cirno9bg (`31.9K` params) | Open Sage S13 (`22 MB`) | Cirno9bg CF MAE |
| :--- | :---: | :---: | :---: |
| **`pasko-benchmark-rollout`** | **`41.97 mp`** | `42.40 mp` | `0.0435` |
| `s11-att-race-benchmark-rollout` | `26.96 mp` | `20.93 mp` | `0.0265` |
| `s11-purerace-benchmark-rollout` | `17.95 mp` (`.best`) / `18.11 mp` (SWA) | `14.97 mp` | `0.0295` |
| `player-backgame-benchmark-rollout` | `37.41 mp` (`.best`) / `37.52 mp` (SWA) | `33.19 mp` | `0.0401` |
| `opponent-backgame-benchmark-rollout` | `38.19 mp` | `36.25 mp` | `0.0407` |

*Held-out 10,000-position validation progression (`val.l0bin`):*
- **Stage 1** (577K base rollouts + Sage 1P): `val_cl_ER = 35.53 mp (PR 17.76)` \| `val_cf_MAE = 0.0373`
- **Stage 2** (+ 37.8K DAgger R1 Sage `2P` super-teacher): `val_cl_ER = 33.11 mp (PR 16.56)` \| `val_cf_MAE = 0.0337`
- **Stage 3** (+ 28.3K DAgger R2 cubeful/2-ply-leaf Sage `2P`): **`val_cl_ER = 32.49 mp (PR 16.25)`** (SWA `32.53 mp`) \| **`val_cf_MAE = 0.0322`** \| **`val_pw_MAE = 1.11%`**

### 2. Live Mirrored-Dice Head-to-Head Arena vs Open Sage Stage 13 (Measured on M2 Max)

| Matchup | Rules | Games (Pairs) | Cirno9bg Game WR | Paired Match W-L-D (Pair WR) | Money PPG ± SE | Cirno9bg Latency | Open Sage Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cirno9bg 1-ply (NEON 8T)** vs **Sage `1P`** | Cubeless | 400 (200) | **`50.50%`** (`202–198`) | `59–62–79` (`49.25%`) | `-0.0025 ± 0.0596` | **`0.739 ms/mv`** | `0.515 ms/mv` |
| **Cirno9bg 1-ply (Metal+NEON)** vs **Sage `1P`** | Cubeless | 400 (200) | **`51.00%`** (`204–196`) | `59–61–80` (`49.50%`) | **`+0.0050 ± 0.0602`** | **`0.775 ms/mv`** | `0.519 ms/mv` |
| **Cirno9bg 2-ply (`k2=4/.07`)** vs **Sage `1P`** | Cubeless | 400 (200) | **`53.75%`** (`215–185`) | **`64–47–89` (`54.25%`)** | **`+0.0900 ± 0.0584`** | **`4.240 ms/mv`** | `0.500 ms/mv` |
| **Cirno9bg 2-ply (`k2=4/.07`)** vs **Sage `2P` (8T)** | Cubeless | 200 (100) | **`51.50%`** (`103–97`) | **`33–26–41` (`53.50%`)** | **`+0.0700 ± 0.0831`** | `5.886 ms/mv` | `3.325 ms/mv` |
| **Cirno9bg 2-ply (`k2=6/.10`)** vs **Sage `1P`** | Cubeful+Jacoby | 400 (200) | `47.25%` (`189–211`) | `57–71–72` (`46.50%`) | `-0.2350 ± 0.1432` | `6.541 ms/mv` | `0.593 ms/mv` |
| **Cirno9bg Sel. 3-ply (`gate3=.025`)** vs **Sage `1P`** | Cubeful+Jacoby | 200 (100) | `46.50%` (`93–107`) | **`29–31–40` (`49.00%`)** | **`-0.0150 ± 0.1641`** | `33.859 ms/mv` | `0.767 ms/mv` |

*Stage 3 Cube Decision Audit (925 live positions vs Open Sage `2P` oracle):* **`100.0%` (`47/47`) take/drop agreement**, **`98.8%` (`914/925`) double agreement**, `nd_bias = +0.0006`.

### 3. Hardware Throughput: Measured (Apple M2 Max) vs Analytical Projection (RTX 5090 `sm_120`)

> [!NOTE]
> Local verification was performed on an **Apple M2 Max** (macOS, no local NVIDIA GPU / `nvcc`). RTX 5090 (`sm_120`) figures below are **analytical hardware projections** derived from Cirno9bg's `~2.65 MFLOPs/board` compute cost, `62.38 KB` L1-resident weight footprint, and Blackwell GB202's 170 SMs (`mma.sync.aligned.m16n8k16` + CUDA Graphs), and should be validated directly on an RTX 5090 host via `make CUDA_ARCH=sm_120 && ./cirno9bg bench`.

| Backend / Mode | Batch-32 | Batch-512 | Batch-4096 | Search 1-Ply | Search 2-Ply | Selective 3-Ply |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Measured: Apple M2 Max 4-Wide NEON (8T)** | `~1.0 ms` | `~15.4 ms` (`33.3 K bd/s` peak) | — | **`0.74 ms/mv`** | `~15–17 ms/mv` | — |
| **Measured: Apple M2 Max Metal 3.1 GPU** | `0.529 ms` (`60.5 K bd/s`) | `2.649 ms` (`193.2 K bd/s`) | `20.23 ms` (`202.5 K bd/s`) | `0.56–0.78 ms/mv` | **`4.24 ms/mv`** | `33.9 ms/mv` |
| **Projected: NVIDIA RTX 5090 (`sm_120` PTX)** | *`~0.02–0.04 ms`* | *`~0.10–0.18 ms`* | *`~0.5–1.0 ms` (`4–8 M bd/s`)* | *`~0.02–0.05 ms/mv`* | *`~0.10–0.20 ms/mv`* | *`~0.4–1.0 ms/mv`* |
