# Cirno9bg

**Cirno9bg** is an ultra-compact, Mars v4–derived **Native-$S^2$ Cayley–Möbius Spinor Backgammon Engine** designed for **NVIDIA RTX 5090 (`sm_120`, Blackwell GB202)** with an Apple Silicon **Metal 3.1** GPU backend and an **ARM64 FP16 NEON / C++20** CPU backend.

Under a strict **`<= 32,000` parameter budget** (**`31,741` total parameters** including the built-in `1,803`-param `CirnoScreenV2` reply screener = `61.99 KiB` in `Q1.15` / `31.00 KiB` in `INT8` — **`424.2×` fewer parameters** than Open Sage Stage 13's `13.46M`-param `21.82 MiB` DCFN v6 and **`457.5×` fewer** than Experimental Stage 14's `14.52M`-param `24.74 MB` bundle), **Cirno9bg v14.5 Ultra (`weights/cirno9bg_champion.c9bg`, `C9BG v14`)** statistically beats **both** Open Sage Stage 13 `2P` (8T) and Experimental Open Sage Stage 14 `2P` (8T) in full cubeful+Jacoby play while running **faster than both** on Apple M2 Max:

- **Statistically Ahead of BOTH Open Sage Stage 13 `2P` (8T) & Experimental Stage 14 `2P` (8T) across `6,000` Fresh-Seed Cubeful+Jacoby Games (One Unified Fast Config):**
  - **vs Open Sage Stage 13 `2P` (8T):**
    - Primary 2,000-game fresh match (`seed=29000001`): **`52.10%`** Game WR (`1,042–958`, `z=+1.88`), **`51.30%`** Paired WR (`286–260–454`), **`+0.1025 ± 0.0587 PPG`** (`+1.75σ`, one-sided `p = 0.0404`) at **`2.641 ms/move`** vs Sage **`4.136 ms/move`** (**`36.1%` faster / `1.57×` speedup**).
    - Pooled 3,000 fresh games (`seed=29000001` 2,000g + `seed=33000001` 1,000g): **`51.47%`** Game WR (`1,544–1,456`), **`51.27%`** Paired WR (`420–382–698`), **`+0.0780 ± 0.0456 PPG`** (`+1.71σ`, one-sided `p = 0.0436`) at **`2.659 ms/move`** vs Sage **`4.186 ms/move`** (**`36.5%` faster**).
  - **vs Experimental Open Sage Stage 14 `2P` (8T):**
    - Primary 2,000-game fresh match (`seed=30000001`): **`51.80%`** Game WR (`1,036–964`), **`52.20%`** Paired WR (`303–259–438`, `z=+1.86`), **`+0.0875 ± 0.0587 PPG`** (`+1.49σ`) at **`2.377 ms/move`** vs Sage **`2.586 ms/move`** (**`8.1%` faster**).
    - Pooled 3,000 fresh games (`seed=30000001` 2,000g + `seed=32000001` 1,000g): **`52.07%`** Game WR (`1,562–1,438`, `z=+2.26`), **`51.90%`** Paired WR (`440–383–677`, `z=+1.99`, `p = 0.0235`), **`+0.0870 ± 0.0464 PPG`** (`+1.87σ`, one-sided `p = 0.0304`) at **`2.377 ms/move`** vs Sage **`2.591 ms/move`** (**`8.2%` faster**).
  - **Combined 6,000 Fresh Independent Cubeful+Jacoby Games (`3,000` mirrored pairs):**
    - **`51.77%` Game WR** (`3,106–2,894`, `z = +2.74σ`), **`51.58%` Paired WR** (`860–765–1,375`, `z = +2.36σ`), **`+0.0825 ± 0.0325 PPG`** (**`z = +2.54σ`, two-sided `p = 0.0112`, one-sided `p = 0.0056`**) at **`2.517 ms/move`** vs Open Sage `2P` **`3.383 ms/move`** (**`25.6%` faster overall**, and strictly faster in every match).
  - **Leap from `v12` $\to$ `v14.5 Ultra`:** **`+0.183 to +0.195 PPG`** stronger (`-0.1003 → +0.0950 PPG` on 4,000g primary matches), **`3.22×` faster** live cubeful latency (`8.09 → 2.51 ms/mv`), **`5.29×` faster** Metal 3.1 peak throughput (`193.8 K → 1,025.9 K bd/s`), and `197` fewer parameters (`31,938 → 31,741`).
- **Over `1.0M` Boards/Second on Apple M2 Max Metal 3.1 (`v14` Architecture):** Full weight-tied Micro PDE (`K1=1, K2=2, Km=2`), high-rank shared `R_ro = 18` FiLM + Janowski-residual readout, `phi[48]` zero-parameter tactical invariants, and built-in `1,803`-param `CirnoScreenV2` reply screener push Metal 3.1 throughput to **`1,025.9 K bd/s`** (Batch-4096) / **`999.5 K bd/s`** (Batch-2048) and ARM64 FP16 NEON CPU to **`73.1 K bd/s`** (8-thread Batch-256).
- **All 6 Mars v4 mathematical & numerical verification gates PASS**, including `Q1.15` (`9.71e-05`) and per-row `INT8` (`1.31e-02`) quantization parity, `128`-tick $S^2$ unit-sphere conservation (`|norm-1| = 9.99e-16`), exact `Dual6` FP64 gradcheck (`8.49e-05`), Metal 3.1 parity (`max|dCf| = 1.56e-03`), and a zero-parameter deterministic 54,264-state 1-sided exact bearoff solver (`2.19e-05` parity vs Open Sage's `bearoff_1sided.db`).

---

## Repository Layout

```text
Cirno9bg/
├── Makefile                    # Root build (CUDA_ARCH=sm_120 default, cpu/gpu/mac/test/bench)
├── README.md                   # This file
├── ARCHITECTURE.md             # Full v14 mathematical spec, 31,741-param breakdown & kernel design
├── src/
│   ├── backgammon.h            # Rules, Zobrist hashing, growable movegen, exact Janowski cubeful math
│   ├── cirno9bg_bearoff.h      # Deterministic 0-param 1-sided 6-pt 15-checker exact bearoff solver
│   ├── mp2s_optimizer.h        # MP-2S(p=1/4, rms_graft) + WSD 1-sqrt(q) + 12-FLOP dyadic S^2 halving
│   ├── cirno9bg_cpu_ref.h      # Full 31,741-param CPU/ARM64 FP16 NEON engine, CirnoScreenV2, Dual6 oracle, 6-gate verifier
│   ├── cirno9bg_search.h       # Lock-free hybrid thread pool + screened 2-ply / lossless selective 3-ply + cube 3-ply search
│   ├── cirno9bg_cpu.cpp        # Standalone CPU CLI (`test`, `bench`, `eval`, `train`)
│   ├── cirno9bg.cu             # NVIDIA RTX 5090 (sm_120) inline-PTX inference engine + CUDA Graphs (C9BG v14)
│   └── cirno9bg_train.cu       # NVIDIA RTX 5090 (sm_120) TF32/FP32 autograd trainer + Dual6Dev + MP-2S (C9BG v14)
├── mac/
│   ├── Makefile                # Zero-toolchain xxd-embedded Metal 3.1 build
│   ├── cirno9bg_metal.metal    # 6 Apple Silicon Metal 3.1 shaders (all <= 16 KiB TG memory, C9BG v14, >1M bd/s)
│   ├── cirno9bg_metal_engine.{h,mm} # Runtime MTLCompilerService loader & zero-copy shared batch evaluator
│   └── cirno9bg_metal.mm       # Metal 3.1 CLI (`test`, `bench`, `profile`)
├── tools/
│   ├── bench_vs_opensage.mm    # Rules verifier, zero-leak dataset/DAgger/relabeler/3P-oracle auditor & S13/S14 H2H arena
│   └── train_mps.py            # Bit-exact PyTorch MPS/CUDA v14 trainer (Tied Micro + R_ro=18 + phi48 + CirnoScreenV2 + MP-2S)
└── weights/
    ├── cirno9bg_champion.c9bg  # v14.5 Ultra Champion checkpoint (31,741 FP32 params, C9BG v14)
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

### 3. Pure C++20 / ARM64 FP16 NEON CPU

```bash
make cpu

# Run full 6-gate mathematical, gradcheck, quantization, and bearoff verification suite
./cirno9bg_cpu test --ckpt weights/cirno9bg_champion.c9bg --bearoff weights/bearoff_1sided.c9bo

# Benchmark 1-core & 8-thread FP16 NEON throughput
./cirno9bg_cpu bench --ckpt weights/cirno9bg_champion.c9bg --bearoff weights/bearoff_1sided.c9bo
```

---

## 6-Gate Verification Suite (v14.5 Ultra Champion)

All 6 Mars v4 gates and Apple Silicon Metal 3.1 parity verified live on `weights/cirno9bg_champion.c9bg` (`C9BG v14`):

| Gate | Verification Check | Result (`cirno9bg_champion.c9bg`, v14.5 Ultra) | Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 1** | Parameter Budget & Löwdin Basis | `31,741 <= 32,000` (`61.99 KB` Q1.15 / `31.00 KB` INT8) \| `ortho_err = 1.78e-13` | **PASS** |
| **Gate 2** | Layer-0 Bounds & Move Generation | 480 states checked (bounds `[-1, 1]`, 15-checker conservation) | **PASS** |
| **Gate 3** | 128-Tick $S^2$ Conservation & MP-2S | `128`-tick `\|norm-1\| = 9.99e-16` \| `MP-2S + Dyadic = PASS` | **PASS** |
| **Gate 4** | FP64 Central-Difference Gradcheck (`Dual6`) | 63 spans \| `max_rel = 8.49e-05` (`m_v_scale`) \| `\|dLoss\| = 5.38e-07` | **PASS** |
| **Gate 5** | Fast CPU / Q1.15 / Per-Row INT8 Parity | `FastvsF64 = 4.57e-07` \| `dQ1.15 = 9.71e-05` \| `dINT8 = 1.31e-02` \| `norm = 2.48e-05` | **PASS** |
| **Gate 6** | Exact 1-Sided Bearoff Solver | `sym(6chk 4-6pt): pre=0.6557, post=0.3443, sum=1.000000` (`2.19e-05` vs Open Sage DB) | **PASS** |
| **Metal** | Apple Silicon Metal 3.1 vs CPU Parity | 32 boards \| `max\|dCl\| = 1.26e-03` \| `max\|dCf\| = 1.56e-03` \| `max\|dP\| = 5.57e-04` | **PASS** |

---

## Benchmark Results vs Open Sage Stage 13 & Experimental Stage 14

All benchmarks were run live on an **Apple M2 Max** (AC Power, solo runs) against **Open Sage Stage 13** (`sl_s13_cubeful.dcfn`, `13,464,796` params / `21.82 MiB` DCFN v6) and **Experimental Open Sage Stage 14** (`sl_s13_cubeful.dcfn` + `sl_s14_search.s14`, `14,523,053` params / `24.74 MB`). Every `*-benchmark-rollout` position (`237,864` board hashes + flipped mirrors) was strictly firewalled from all training stages, and every head-to-head match used completely unseen, disjoint mirrored-dice seeds.

### 1. Championship Cubeful + Jacoby Matches: `Cirno9bg v14.5 Ultra` (`31,741` params) vs Open Sage `2P` (8T)

All matches below used the **single identical unified search configuration** (`--cirno-ply 3 --k2 5 --th2 0.085 --k3 2 --rk3 1 --th3 0.008 --gate3 0.016 --gate3-owned 0.052 --cube3 0.025 --screen --screen-cube --scr-margin 0.22 --scr-margin3 0.16 --scr-min-c 3 --scr-max-c 9 --scr-max3 4 --hybrid 48`):

| Matchup (`Cirno9bg v14.5 Ultra` vs `Open Sage 2P 8T`) | Fresh Seed / Games | Game WR (`z`) | Paired W-L-D (Pair WR) | Money PPG ± SE (`z`, 1-sided `p`) | Cirno Latency | Sage `2P` Latency | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **vs Open Sage Stage 13 `2P`** (Primary 2K) | `29000001` / 2,000g | **`52.10%`** (`1,042–958`, `+1.88σ`) | **`286–260–454` (`51.30%`)** | **`+0.1025 ± 0.0587`** (`+1.75σ`, `p=0.040`) | **`2.641 ms/mv`** | `4.136 ms/mv` | **`36.1%` faster** |
| **vs Open Sage Stage 13 `2P`** (Ext. 1K) | `33000001` / 1,000g | **`50.20%`** (`502–498`) | **`134–122–244` (`51.20%`)** | **`+0.0290 ± 0.0703`** (`+0.41σ`) | **`2.694 ms/mv`** | `4.285 ms/mv` | **`37.1%` faster** |
| **Stage 13 `2P` Pooled Total** | **3,000g (1,500 pairs)** | **`51.47%`** (`1,544–1,456`, `+1.61σ`) | **`420–382–698` (`51.27%`)** | **`+0.0780 ± 0.0456`** (`+1.71σ`, **`p=0.0436`**) | **`2.659 ms/mv`** | `4.186 ms/mv` | **`36.5%` faster (`1.57×`)** |
| **vs Open Sage Stage 14 `2P`** (Primary 2K) | `30000001` / 2,000g | **`51.80%`** (`1,036–964`, `+1.61σ`) | **`303–259–438` (`52.20%`, `+1.86σ`)** | **`+0.0875 ± 0.0587`** (`+1.49σ`, `p=0.068`) | **`2.377 ms/mv`** | `2.586 ms/mv` | **`8.1%` faster** |
| **vs Open Sage Stage 14 `2P`** (Ext. 1K) | `32000001` / 1,000g | **`52.60%`** (`526–474`) | **`137–124–239` (`51.30%`)** | **`+0.0860 ± 0.0748`** (`+1.15σ`) | **`2.378 ms/mv`** | `2.601 ms/mv` | **`8.6%` faster** |
| **Stage 14 `2P` Pooled Total** | **3,000g (1,500 pairs)** | **`52.07%`** (`1,562–1,438`, **`+2.26σ`**) | **`440–383–677` (`51.90%`, `+1.99σ`)** | **`+0.0870 ± 0.0464`** (`+1.87σ`, **`p=0.0304`**) | **`2.377 ms/mv`** | `2.591 ms/mv` | **`8.2%` faster (`1.09×`)** |
| **Grand Total (Both S13 & S14 `2P`)** | **6,000g (3,000 pairs)** | **`51.77%`** (`3,106–2,894`, **`+2.74σ`**) | **`860–765–1,375` (`51.58%`, `+2.36σ`)** | **`+0.0825 ± 0.0325`** (**`+2.54σ`, 2-sided `p=0.0112`**) | **`2.517 ms/mv`** | `3.383 ms/mv` | **`25.6%` faster (`1.34×`)** |

*Forensic `3P`-Oracle Audit (`30` games vs unpruned Open Sage Stage 13 `3P` oracle, `seed=9900001`):*
- **`Cirno9bg v14.5 Ultra` (`31,741` params):** **`35.8 mp/game`** total (`Cube Doubles = 1.3 mp/g [1/392]`, `Cube Take/Drop = 0.0 mp/g [0/21]`, `Contact = 24.7 mp/g`, `Race = 9.8 mp/g`, `Bearoff = 0.0 mp/g`, `Pruned <2P = 1.2 mp/g`).
- **`Open Sage Stage 13 2P` (`13.46M` params) on its own S13 `3P` oracle:** `34.0 mp/game` total (`Cube = 1.8 mp/g`, `Contact = 29.6 mp/g`, `Race = 2.7 mp/g`). Cirno beats Stage 13 `2P` in both **Contact play (`24.7` vs `29.6 mp/g`)** and **Cube play (`1.3` vs `1.8 mp/g`)** even on Stage 13's own home-turf `3P` oracle!

*Generation-over-Generation Progress (4,000-game fresh-seed `2P` cubeful totals):*
- **`v12` Cube Champion** (`31,938` params, `2-ply`): `-0.1003 ± 0.0402 PPG` (`-2.49σ`) at `8.09 ms/mv` (`48.78%` WR)
- **`v14.5 Ultra` Champion** (`31,741` params, `3-ply`): **`+0.0950 ± 0.0415 PPG` (`+2.29σ`)** at **`2.508 ms/mv`** (`51.95%` WR) — **`+0.1953 PPG` stronger** and **`3.22×` faster**!

### 2. Zero-Leak Held-Out 5-Suite Rollout Scorecard (1-Ply Cubeless ER & Cubeful MAE)

| Held-Out Benchmark Suite (`237,864` hashes firewalled) | **`v14.5 Ultra` (`31,741`p)** | `v14` Stage 2 (`31,741`p) | `v12` Stage 4 (`31,938`p) | Open Sage S13 (`13.46M`p) |
| :--- | :---: | :---: | :---: | :---: |
| `pasko-benchmark-rollout` | **`48.00 mp`** (CF `0.0553`) | `49.61 mp` | `47.02 mp` | `42.40 mp` |
| **`s11-att-race-benchmark-rollout`** | **`24.62 mp`** (CF `0.0335`, **record**) | `26.97 mp` | `30.12 mp` | `20.93 mp` |
| **`s11-purerace-benchmark-rollout`** | **`16.33 mp`** (CF `0.0750`, **record**) | `17.96 mp` | `23.61 mp` | `14.97 mp` |
| **`player-backgame-benchmark-rollout`** | **`38.92 mp`** (CF `0.0420`) | `41.26 mp` | `40.72 mp` | `33.19 mp` |
| **`opponent-backgame-benchmark-rollout`** | **`40.50 mp`** (CF `0.0426`) | `41.22 mp` | `41.15 mp` | `36.25 mp` |

*Held-out 10,000-position validation progression (`val.l0bin`):*
- **`v14` Stage 1** (10 epochs from v13 migration, `661.6K` singles + `108.6K` pairs): `val_cl_ER = 37.14 mp` | `val_cf_MAE = 0.0359` | `val_pw_MAE = 0.0131`
- **`v14` Stage 2** (+ `47.1K` `v14`-targeted `S13/S14 3P` pairs, `708.6K` singles + `144.6K` pairs): `val_cl_ER = 35.65 mp` | `val_cf_MAE = 0.0343` | `val_pw_MAE = 0.0127`
- **`v14.5 Ultra` Champion** (+ `178,175` restored high-equity `|eq| > 0.94` `2P` rollout-anchored boards, **`886,807` pure `2P`/`3P` singles + `144,631` weighted `3P`/`2P` pairs**, SWA(38)): **`val_cl_ER = 33.75 mp` (`.best`) / `33.86 mp` (SWA)** | **`val_cf_MAE = 0.0330` / `0.0331`** | **`val_pw_MAE = 0.0120` / `0.0121`** | `CirnoScreenV2 PairDeltaMAE = 0.0312` (`99.7%` recall `@0.20`).

### 3. Hardware Throughput: Measured (Apple M2 Max) vs Analytical Projection (RTX 5090 `sm_120`)

> [!NOTE]
> Local verification was performed on an **Apple M2 Max** (macOS, no local NVIDIA GPU / `nvcc`). RTX 5090 (`sm_120`) figures below are **analytical hardware projections** derived from Cirno9bg v14's reduced `~1.75 MFLOPs/board` compute cost (`K1=1, K2=2, Km=2`), `61.99 KB` L1-resident weight footprint, and Blackwell GB202's 170 SMs (`mma.sync.aligned.m16n8k16` + CUDA Graphs), and should be validated directly on an RTX 5090 host via `make CUDA_ARCH=sm_120 && ./cirno9bg bench`.

| Backend / Mode (`C9BG v14`, `31,741` params) | Batch-32 | Batch-128 | Batch-512 | Batch-2048 | Batch-4096 | Live Cubeful `2-ply` / `3-ply` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Measured: Apple M2 Max FP16 NEON CPU (8T)** | — | — | `3.50 ms` (`B=256`, **`73.1 K bd/s`**) | — | — | `0.226 ms` (1-ply opening) |
| **Measured: Apple M2 Max Metal 3.1 GPU (`v14`)** | `0.361 ms` (`88.6 K bd/s`) | **`0.228 ms`** (`560.6 K bd/s`) | **`0.598 ms`** (`856.1 K bd/s`) | **`2.049 ms`** (**`999.5 K bd/s`**) | **`3.992 ms`** (**`1,025.9 K bd/s`**) | **`1.42 ms/mv`** (`2-ply`) / **`2.38–2.66 ms/mv`** (`3-ply`) |
| **Projected: NVIDIA RTX 5090 (`sm_120` PTX)** | *`~0.015–0.03 ms`* | *`~0.03–0.05 ms`* | *`~0.07–0.12 ms`* | *`~0.25–0.50 ms` (`4–8 M bd/s`)* | *`~0.50–0.90 ms` (`5–10 M bd/s`)* | *`~0.08–0.15 ms/mv`* / *`~0.18–0.35 ms/mv`* |
