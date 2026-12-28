# Cirno9bg v14 Architecture & Mathematical Specification

Cirno9bg translates the **Mars v4** geometric physics architecture (`evaccorp/MarsMV4`) from $8\times 8$ Othello to 26-node Backgammon under a hard **`<= 32,000` parameter budget** (**`31,741` total parameters** across 63 spans, including the built-in `1,803`-param `CirnoScreenV2` reply screener = `61.99 KB` in `Q1.15` / `31.00 KB` in `INT8`), targeting **NVIDIA RTX 5090 (`sm_120`, Blackwell GB202)** with bit-verified Apple Silicon **Metal 3.1** (`1,025.9 K bd/s`) and **ARM64 FP16 NEON / C++20** (`73.1 K bd/s`) backends.

---

## 1. Structural Mapping: Mars v4 $\to$ Cirno9bg v14

| Mars v4 Component (Othello) | Cirno9bg v14 Adaptation (Backgammon) |
| :--- | :--- |
| $64$-node board lattice ($8 \times 8$) | **26-node lattice** (`0`=opp bar, `1..24`=points, `25`=my bar; padded to **32 lanes** = 1 warp = `2 × m16n8k16` = `4 × simdgroup_8x8`) |
| Layer-0 SWAR 8-ray Hopf PDE (0 params) | **Layer-0 SWAR Backgammon Hopf PDE** (0 params): 18 bounded features/node + exact 36-roll bitboard hit/cover/escape probabilities + **3 disjoint 2-bit dice-gauge links** + **`phi[48]`** (48 bounded phase/tactical/race/prime invariants) |
| 11 Löwdin-orthonormalized Green's operators ($D_4$) | **11 Löwdin-orthonormalized (`Jacobi S^{-1/2}`) Backgammon Green's operators** on $26 \times 26$ (`ortho_err = 1.78e-13`): 1-die/2-die/doubles forward & reverse transition probabilities, bar entry, prime barrier, blot-to-bar, home-board proximity, and contact couplings |
| Native-$S^2$ Cayley–Möbius LLG Spinor Integrator | **Exact unit-sphere Cayley–Möbius LLG dynamics** (`H = 24` spinors/node, `D = 72`, `u_max = 1.25`), zero LayerNorm, `128`-tick `\|norm-1\| = 9.99e-16` |
| Weight-Tied Micro PDE + Kadanoff V-Cycle | **Full Weight-Tied Micro PDE (`blk[1] = blk[0]`, `K1 = 1` $\to$ Kadanoff V-Cycle `26 -> 8 -> 26` $\to$ `K2 = 2`)** — halves Micro L1/L2 weight footprint, precomputes `ax_s0` once, and reallocates `7,096` freed params into an `R_ro = 18` shared readout |
| 6-Region Front Macro-Spinor PDE | **6 Backgammon structural regions** (My Home `1..6`, My Outer `7..12`, Opp Outer `13..18`, Opp Home `19..24`, Bars `{0, 25}`, Contact/Prime Core) + blot-weighted `R6` & global `R7`, `Km = 2` ticks with rank-8 factored pair bias and `phi[48]` conditioning |
| Thin Policy/Value Readout | **Shared High-Rank `R_ro = 18` FiLM Readout** on `val_feat = 592` (`6×72 + 72 + 72 + 16`) feeding both the physically masked **6-outcome probability simplex** (`P(win_bg..lose_bg)`) and the zero-parameter **closed-form Janowski-residual 4-state cubeful head** (`J_4(p_6; x=0.68) + 0.75 * tanh(craw)`) with exact `Dual6` / `Dual6Dev` gradients |
| Fast Move Screener (inside 32K cap) | **Built-in `CirnoScreenV2` (`176 -> 10 -> 3`, `1,803` params, `~25 ns/board`)** trained with pairwise sibling-move delta loss (`99.7%` recall `@0.20`) for lossless 2-ply/3-ply reply screening |
| Exact Endgame Solver | **Zero-parameter deterministic 1-sided 6-point 15-checker exact bearoff solver** (`54,264` states, Q0.16 renormalized, `< 50 ns` lookup) |
| `MP-2S(p=1/4, rms_graft)` + WSD + SWA | **Bit-exact `MP-2S(p=1/4, rms_graft)`** with Marchenko–Pastur RMT damping, 2-stage convergent Newton–Schulz $P^{-1/4}$, WSD $1 - \sqrt{q}$ quench, and SWA |

---

## 2. Exact 31,741-Parameter Budget (63 Spans)

Every parameter span in `CirnoSpec::Build(1)` (`C9BG v14`: `H=24, D=72, K1=1, K2=2, Km=2, tie_micro=true, kPhaseDim=48, R_ax=16, d_hid=48, R_ax_m=12, d_hid_m=32, R_ro=18, val_feat=592, CirnoScreenV2 176->10->3`):

| Module | Tensor Spans | Parameters | Share |
| :--- | :--- | ---: | ---: |
| **Layer-0 Input Embedding** | `pos_emb` `(26×72=1,872)`, `hopf_w` `(18×72=1,296)` | **3,168** | 10.0% |
| **Weight-Tied Micro PDE Attention (`K1=1, K2=2`)** | `mqk_abw` `(120)`, `mqk_ang` `(48)`, `v_scale` `(24)`, `r_V` `(72)`, `U_e` `(264)`, `U_pq` `(624)`, `U_pk` `(624)`, `w_gauge` `(72)`, `beta/omega_a/gamma_a` `(72)` | **1,920** | 6.0% |
| **Weight-Tied Micro PDE Reaction (`K1=1, K2=2`)** | `P_in` `(16×144=2,304)`, `W_up` `(768)`, `b_up` `(48)`, `W_dn` `(768)`, `b_dn` `(16)`, `Q_out` `(1,152)`, `b_out` `(72)`, `omega_m/gamma_m` `(48)` | **5,176** | 16.3% |
| **Kadanoff Multigrid V-Cycle (`26→8→26`)** | `V_rot` `(8×24×3=576)`, `V_rot_vc` `(4×24×3=288)`, `w_vc` `(24×6=144)`, `omega_vc/gamma_vc` `(48)` | **1,056** | 3.3% |
| **6-Region Macro-Spinor PDE (`Km=2`, `phi48`)** | `m_type_bias` `(432)`, `m_mqk/v/rV/beta/om/gam` `(336)`, `m_E_bias` `(36)`, `m_E_U` `(192)`, `m_E_V` `(288)`, `m_P_in` `(1,728)`, `m_P_phi` `(12×48=576)`, `m_W_up/b_up` `(416)`, `m_W_dn/b_dn` `(396)`, `m_Q_out/b_out/om/gam` `(984)` | **5,384** | 17.0% |
| **Shared High-Rank `R_ro = 18` FiLM Readout** | `V_ro` `(18×592=10,656)`, `W_fg` `(18×48=864)`, `W_fb` `(18×48=864)` | **12,384** | 39.0% |
| **6-Outcome Prob + 4-State Janowski Cube Heads** | `W_plin/pres/pphi/b_p` `(108+108+288+6=510)`, `W_clin/cres/cphi/b_c` `(72+72+192+4=340)` | **850** | 2.7% |
| **Built-In `CirnoScreenV2` Reply Screener** | `S_w1` `(10×176=1,760)`, `S_b1` `(10)`, `S_w2` `(3×10=30)`, `S_b2` `(3)` | **1,803** | 5.7% |
| **TOTAL (All Engine Weights Combined)** | **63 parameter spans** (`<= 32,000` cap enforced by Gate 1) | **31,741** | **100.0%** |

- **Storage footprint:** `123.99 KB` (`FP32`), **`61.99 KB`** (`Q1.15` / `FP16`), **`31.00 KB`** (`INT8`). Fits completely inside a single SM's 128 KB L1/SMEM on RTX 5090.

---

## 3. Core Mathematical Formulation

### 3.1 Layer-0 SWAR Backgammon Hopf PDE & `phi[48]` (Zero Parameters)

For any post-move board $b \in \mathbb{Z}^{26}$ (mover $= +$ checkers who just moved; opponent $= -$ checkers about to roll):

1. **Per-Node Bounded Features `df[26][18]`** (all strictly in `[-1, 1]`): occupancy encodings (`==1` blot, `==2` point, `>=3` builder, overflow count) for both sides, exact 36-roll bitboard opponent direct/indirect hit probability, exact 36-roll cover/builder reach probability, contiguous prime length, home-board indicator, anchor indicator, blot vulnerability, and bar trap pressure.
2. **3 Pairwise-Disjoint 2-Bit Dice-Gauge Links `gmask[26]`** (`uint64_t` packed 2 bits per target node `j = 0..25`): direct open hop (`code = 1`), 2-die open hop (`code = 2`), and blocked/prime link (`code = 3`).
3. **48 Global Phase & Tactical Invariants `phi[48]`**:
   - Base 32 invariants (`phi[0..31]`): regime flags (`race`, `bearoff`, `crashed`), normalized pip counts & difference, Keith race difference, checkers borne off, exact gammon/backgammon reachability flags, bar counts, home-board closures, max prime lengths, exact 36-roll any-hit probabilities, back-checker escape probabilities, timing, and wastage.
   - v14 16 zero-redundancy invariants (`phi[32..47]`): variance-normalized pip & Keith z-scores (`pip_z`, `keith_z`), checker-count parity (`my_on_odd`, `op_on_odd`), checkers outside home board (`my_out_h`, `op_out_h`), crossovers (`my_xov`, `op_xov`), home-board gaps (`my_gaps`, `op_gaps`), prime-trapped checkers (`my_trapped`, `op_trapped`), enemy-home occupancy (`my_in_op_h`, `op_in_my_h`), and total blot counts (`my_blots`, `op_blots`).

### 3.2 Native-$S^2$ Cayley–Möbius LLG Integrator

Each spinor $s_{i,h} \in S^2 \subset \mathbb{R}^3$ (`\|s_{i,h}\|_2 = 1`) evolves under an effective magnetic field $B_{i,h} \in \mathbb{R}^3$ via two strictly norm-preserving maps:

1. **Velocity-Clamped Cayley Precession ($SO(3)$):**
   $$r = \frac{c_\omega}{\sqrt{1 + (c_\omega / u_{\max})^2 \|B\|^2}} B, \qquad s_{\text{rot}} = s + \frac{2}{1 + \|r\|^2}\bigl(r \times s + r \times (r \times s)\bigr)$$
2. **Conformal Möbius Damping ($PSL(2,\mathbb{C})$):**
   $$p = \frac{\gamma}{2\sqrt{1 + \|B\|^2}} B, \quad p_0 = 1 + \frac{1}{4}\|p\|^2, \quad s' = \frac{(p_0^2 - \|p\|^2) s_{\text{rot}} + 2(p \cdot s_{\text{rot}} + p_0) p}{p_0^2 + \|p\|^2 + 2 p_0 (p \cdot s_{\text{rot}})}$$

This eliminates LayerNorm completely while keeping exact unit norm across arbitrary integration depth (`128`-tick `|norm-1| = 9.99e-16`).

### 3.3 Shared `R_ro = 18` Janowski-Residual Readout, Exact Bearoff & Lossless Selective 3-Ply Search

- **Shared High-Rank FiLM Readout (`R_ro = 18`):** Projects the 592-dim macro/global/spread/coherence state once (`u = V_ro z_val`), applies `phi[48]`-conditioned FiLM modulation (`h = SiLU((1 + tanh(W_fg phi)) * u + W_fb phi)`), and feeds both the masked 6-outcome probability simplex and the zero-parameter closed-form Janowski-residual 4-state cubeful head:
  $$\text{cf}[c] = J_4(p_6; x = 0.68)[c] + 0.75 \cdot \tanh(\text{craw}[c]), \qquad c \in \{0, 1, 2, 3\}$$
  During training, exact forward-mode dual derivatives (`Dual6` in `cirno9bg_cpu_ref.h`, `Dual6Dev` in `cirno9bg_train.cu`, native autograd in `train_mps.py`) keep $\partial J_4 / \partial p_6$ attached end-to-end (Gate 4 `max_rel = 8.49e-05`), plus explicit gammon calibration (`0.50 * ((pgw - t_gw)^2 + (pgl - t_gl)^2)`).
- **Pre-Roll Cube Evaluation (`EvaluateCube`):** Safe window gating short-circuits clear no-doubles (`tk < 0.22` or `dbl_gap < -0.22`), clear Jacoby cashes (`tk > 1.45`), and clear too-good positions in 1 eval; expands all 21 rolls with Zobrist deduplication + lossless `CirnoScreenV2` screening inside the live window; and triggers selective 3-ply cube refinement (`--cube3 0.025`, 65/35 odd-even blend) on razor-close borderline doubles/takes.
- **Batched Multi-Ply Expectiminimax (`CirnoSearchEngine`):**
  - Parallel 8-thread movegen + `CirnoScreenV2` screening + pre-hashed Zobrist deduplication (`BatchBoardDedup::InsertPreHashed`) collapses all 2-ply (`--k2 5 --th2 0.085 --scr-margin 0.22 --scr-min-c 3 --scr-max-c 9`) and selective 3-ply (`--k3 2 --rk3 1 --gate3 0.016 --gate3-owned 0.052 --scr-margin3 0.16 --scr-max3 4`) leaves into single fused Metal/CUDA/NEON batches.
  - Exact `all_same && !opp_can_dbl` roll-sharing avoids nonlinear `CombineCubeDecision` kink distortion on centered/opponent-owned cubes while remaining 100% rank-exact on mover-owned cubes.
  - Exact bearoff short-circuiting (`ExactBearoffSolver`, `x_bo = 0.56` when either side has `>= 13` borne off else `0.72`).

---

## 4. Target Hardware Implementations

### 4.1 NVIDIA RTX 5090 (`sm_120`, Blackwell GB202) — `src/cirno9bg.cu` & `src/cirno9bg_train.cu`

Designed specifically for consumer Blackwell **GB202 (`sm_120`)** (`170` SMs, `128 KB` L1/SMEM per SM, `96 MB` L2) using standard warp-synchronous Tensor Core PTX (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`) — never datacenter `sm_100`-only `tcgen05.mma`:

- `k_cirno_l0_embed_ptx`: 1 warp/board parallelizing all 21 dice rolls across lanes `0..20` with `__ballot_sync` / `__shfl_sync` warp reductions and full `phi[48]` computation.
- `k_cirno_attn_ptx`: Zero-SMEM 32-lane warp-register attention (`26` active nodes + `6` padded lanes) reading the single weight-tied Micro block.
- `k_cirno_react_llg_ptx`: Register-to-register `mma.sync.aligned.m16n8k16` axial MLP (`144 -> 16 -> 48 -> 16 -> 72`) with K-sliced PTX SiLU and bank-free 3-group LLG epilogue.
- `k_cirno_vcycle_ptx` & `k_cirno_macro_readout_ptx`: Fused V-cycle restriction/prolongation and quarter-warp Macro-Spinor (`Km=2`) + `R_ro = 18` Janowski-residual readout.
- **CUDA Graph capture** for batch sizes `32..4096` and native **GPU Autograd Trainer (`src/cirno9bg_train.cu`)** with `CUBLAS_TF32_TENSOR_OP_MATH`, zero-checkpoint `d_s2_llg_bwd`, `Dual6Dev`, and `MP-2S`.

### 4.2 Apple Silicon Metal 3.1 — `mac/cirno9bg_metal.metal`

- Embedded runtime compilation (`xxd -i` $\to$ `MTLCompilerService`), `MTLFunctionConstantValues`, `@available(macOS 15.0)` `MTLMathModeFast` guard, and zero-copy `MTLResourceStorageModeShared` buffers.
- All 6 compute kernels stay strictly **`<= 16 KiB` threadgroup memory** (guaranteed `2` threadgroups/core occupancy on Apple M2 Max): Layer-0 (`7.6 KiB`), hoisted `k_cirno_axs0_mtl` (`4.5 KiB`, executed once for both weight-tied stages!), `B_TILE=4` register-reused FP16 Attention (`1.75 KiB`), barrier-free `simdgroup_half8x8` Reaction MLP (`9.50 KiB`), `B_TILE=4` register-cached V-Cycle (`768 B`), and phased-union Macro + `R_ro = 18` Janowski Readout (`4.91 KiB`, `18 × 8 = 144` vectorized `half4` readout threads).
- Measured on Apple M2 Max (`v14.5 Ultra`): **`1,025.9 K bd/s`** (Batch-4096), **`999.5 K bd/s`** (Batch-2048), **`856.1 K bd/s`** (Batch-512), **`560.6 K bd/s`** (Batch-128).

### 4.3 ARM64 FP16 NEON CPU — `src/cirno9bg_cpu_ref.h`

- `CirnoCpuModel::EvalNeuralF16` leverages native ARMv8.2-A `float16x8_t` FMA vectorization with hoisted `ax_s0` reuse across the weight-tied Micro stages, achieving **`73.1 K bd/s`** across 8 threads (Batch-256) and **`0.226 ms/move`** 1-ply latency (`4.57e-07` FP32 parity vs FP64).
- Hybrid dispatch (`--hybrid 48`) routes small 1-ply batches to zero-overhead 8-thread FP16 NEON and larger 2-ply/3-ply batches to Metal 3.1 GPU.

---

## 5. Zero-Leakage Multi-Stage Super-Teacher Training Pipeline (`v14.5 Ultra`)

1. **Zero-Leakage Corpus Firewall (`237,864` hashes blocked):** Every position (and flipped mirror) across all 9 Open Sage `*-benchmark-rollout` suites was permanently firewalled from every corpus build, DAgger round, and pair harvest. All H2H matches used completely unseen disjoint dice seeds (`29000001+`).
2. **Complete Full-Spectrum Pure-`2P`/`3P` Single-Board Corpus (`886,807` boards):**
   - `399,258` non-bearoff `|eq| <= 0.94` boards from `train.c9d` relabeled at Sage `2P` (`relabel_2p{,_b,_c}`), plus `25,000` `relabel_race_2p` boards.
   - **`178,175` restored high-equity `|eq| > 0.94` non-bearoff boards** (`97,631` contact blitzes/gammon-attacks/backgames/too-goods + `80,544` race/gammon-races, `relabel_2p_high`) labeled at Sage S14 `2P` with `40/60` exact ground-truth rollout probability anchoring on rollout boards — closing the `30.9%` high-equity distribution gap and eliminating gammon deficits.
   - `66,040` DAgger R1/R2 Sage `2P` trajectory/disagreement/reply-leaf boards + `218,334` live-cube `2P`/`3P` sibling boards.
3. **Weighted `3P`/`2P` Sibling-Move Pair Corpus (`144,631` pairs):** Includes `32,256` `v14`-targeted Sage S14 `3P` owned-cube disagreement boards (`seed=8600001`), `14,808` `v14`-targeted **unpruned Sage S13 `3P`** owned-cube disagreement boards (`seed=8500001`), plus earlier `3P`/`2P` owned-cube and live-cube sibling pairs, trained with pairwise cubeful delta loss (`lam_delta = 16.0`), cross-state cube-vig consistency, gammon calibration, `live_boost = 1.6`, and `MP-2S(p=1/4, rms_graft)` + WSD `1 - sqrt(q)` + `SWA(38)`.
4. **Result:** `val_cl_ER = 33.75 mp` (`PR = 16.87`), `val_cf_MAE = 0.0330`, `val_pw_MAE = 0.0120`, `s11-purerace = 16.33 mp`, `s11-att-race = 24.62 mp`, `CirnoScreenV2 PairDeltaMAE = 0.0312` (`99.7%` recall `@0.20`), beating both Open Sage Stage 13 `2P` (`+0.0780 ± 0.0456 PPG`, `36.5%` faster) and Experimental Stage 14 `2P` (`+0.0870 ± 0.0464 PPG`, `8.2%` faster) across **6,000 fresh cubeful+Jacoby games** (`+0.0825 ± 0.0325 PPG`, `+2.54σ`, two-sided `p = 0.0112`).
