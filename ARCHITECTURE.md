# Cirno9bg Architecture & Mathematical Specification

Cirno9bg translates the full **Mars v4** geometric physics architecture (`evaccorp/MarsMV4`) from $8\times 8$ Othello to 26-node Backgammon under a hard **`<= 32,000` parameter budget** (**`31,938` parameters** across 82 spans = `62.38 KB` in `Q1.15` / `31.19 KB` in `INT8`), targeting **NVIDIA RTX 5090 (`sm_120`, Blackwell GB202)** with bit-verified Apple Silicon **Metal 3.1** and **ARM64 NEON / C++20** backends.

---

## 1. Structural Mapping: Mars v4 $\to$ Cirno9bg

| Mars v4 Component (Othello) | Cirno9bg Adaptation (Backgammon) |
| :--- | :--- |
| $64$-node board lattice ($8 \times 8$) | **26-node lattice** (`0`=opp bar, `1..24`=points, `25`=my bar; padded to **32 lanes** = 1 warp = `2 × m16n8k16` = `4 × simdgroup_8x8`) |
| Layer-0 SWAR 8-ray Hopf PDE (0 params) | **Layer-0 SWAR Backgammon Hopf PDE** (0 params): 18 bounded features/node + exact 36-roll bitboard hit/cover/escape probabilities + **3 disjoint 2-bit dice-gauge links** + 32 bounded phase/tactical invariants |
| 11 Löwdin-orthonormalized Green's operators ($D_4$) | **11 Löwdin-orthonormalized (`Jacobi S^{-1/2}`) Backgammon Green's operators** on $26 \times 26$ (`ortho_err = 1.78e-13`): 1-die/2-die/doubles forward & reverse transition probabilities, bar entry, prime barrier, blot-to-bar, home-board proximity, and contact couplings |
| Native-$S^2$ Cayley–Möbius LLG Spinor Integrator | **Exact unit-sphere Cayley–Möbius LLG dynamics** (`H = 24` spinors/node, `D = 72`, `u_max = 1.25`), zero LayerNorm, `128`-tick `\|norm-1\| = 9.99e-16` |
| 2 Weight-Tied Micro Stages + Kadanoff V-Cycle | **Stage 0 (`K1 = 2`) $\to$ Kadanoff V-Cycle (`26 -> 8 -> 26`) $\to$ Stage 1 (`K2 = 4`)** |
| 6-Region Front Macro-Spinor PDE (`Km = 3`) | **6 Backgammon structural regions** (My Home `1..6`, My Outer `7..12`, Opp Outer `13..18`, Opp Home `19..24`, Bars `{0, 25}`, Contact/Prime Core) + blot-weighted `R6` & global `R7`, `Km = 3` ticks with rank-8 factored pair bias |
| Thin Policy/Value Readout | **Decoupled thin heads** on `val_feat = 592` (`6×72 + 72 + 72 + 16`): physically masked **6-outcome probability simplex** (`P(win_bg..lose_bg)`) + **direct 4-state cubeful equity residual head** (`centered_nojac, centered_jac, my_owns, opp_owns`) |
| Exact Endgame Solver | **Zero-parameter deterministic 1-sided 6-point 15-checker exact bearoff solver** (`54,264` states, Q0.16 renormalized, `< 50 ns` lookup) |
| `MP-2S(p=1/4, rms_graft)` + WSD + SWA | **Bit-exact `MP-2S(p=1/4, rms_graft)`** with Marchenko–Pastur RMT damping, 2-stage convergent Newton–Schulz $P^{-1/4}$, WSD $1 - \sqrt{q}$ quench, and SWA |

---

## 2. Exact 31,938-Parameter Budget (82 Spans)

Every parameter span in `CirnoSpec::Build(1)` (`H=24, D=72, K1=2, K2=4, Km=3, R_ax=16, d_hid=48, R_ax_m=12, d_hid_m=32, R_p=8, R_c=4, val_feat=592`):

| Module | Tensor Spans | Parameters | Share |
| :--- | :--- | ---: | ---: |
| **Layer-0 Input Embedding** | `pos_emb` `(26×72=1,872)`, `hopf_w` `(18×72=1,296)` | **3,168** | 9.9% |
| **Micro Stage 0 (`K1=2`) Attention** | `mqk_abw` `(120)`, `mqk_ang` `(48)`, `v_scale` `(24)`, `r_V` `(72)`, `U_e` `(264)`, `U_pq` `(624)`, `U_pk` `(624)`, `w_gauge` `(72)`, `beta/omega_a/gamma_a` `(72)` | **1,920** | 6.0% |
| **Micro Stage 0 (`K1=2`) Reaction** | `P_in` `(16×144=2,304)`, `W_up` `(768)`, `b_up` `(48)`, `W_dn` `(768)`, `b_dn` `(16)`, `Q_out` `(1,152)`, `b_out` `(72)`, `omega_m/gamma_m` `(48)` | **5,176** | 16.2% |
| **Micro Stage 1 (`K2=4`) Attention + Reaction** | Identical layout to Stage 0 (`1,920 + 5,176`) | **7,096** | 22.2% |
| **Kadanoff Multigrid V-Cycle (`26→8→26`)** | `V_rot` `(8×24×3=576)`, `V_rot_vc` `(4×24×3=288)`, `w_vc` `(24×6=144)`, `omega_vc/gamma_vc` `(48)` | **1,056** | 3.3% |
| **6-Region Macro-Spinor PDE (`Km=3`)** | `m_type_bias` `(432)`, `m_mqk/v/rV/beta/om/gam` `(336)`, `m_E_bias` `(36)`, `m_E_U` `(192)`, `m_E_V` `(288)`, `m_P_in` `(1,728)`, `m_P_phi` `(384)`, `m_W_up/b_up` `(416)`, `m_W_dn/b_dn` `(396)`, `m_Q_out/b_out/om/gam` `(984)` | **5,192** | 16.3% |
| **Decoupled 6-Outcome Probability Head** | `V_prob` `(8×592=4,736)`, `W_pfg` `(256)`, `W_pfb` `(256)`, `W_plin` `(48)`, `W_pres` `(48)`, `W_pphi` `(192)`, `b_p` `(6)` | **5,542** | 17.4% |
| **Decoupled 4-State Cubeful Equity Head** | `V_cube` `(4×592=2,368)`, `W_cfg` `(128)`, `W_cfb` `(128)`, `W_clin` `(16)`, `W_cres` `(16)`, `W_cphi` `(128)`, `b_c` `(4)` | **2,788** | 8.7% |
| **TOTAL** | **82 parameter spans** (`<= 32,000` cap enforced by Gate 1) | **31,938** | **100.0%** |

- **Storage footprint:** `124.76 KB` (`FP32`), **`62.38 KB`** (`Q1.15` / `FP16`), **`31.19 KB`** (`INT8`). Fits completely inside a single SM's 128 KB L1/SMEM on RTX 5090.

---

## 3. Core Mathematical Formulation

### 3.1 Layer-0 SWAR Backgammon Hopf PDE (Zero Parameters)

For any post-move board $b \in \mathbb{Z}^{26}$ (mover $= +$ checkers who just moved; opponent $= -$ checkers about to roll):

1. **Per-Node Bounded Features `df[26][18]`** (all strictly in `[-1, 1]`): occupancy encodings (`==1` blot, `==2` point, `>=3` builder, overflow count) for both sides, exact 36-roll bitboard opponent direct/indirect hit probability, exact 36-roll cover/builder reach probability, contiguous prime length, home-board indicator, anchor indicator, blot vulnerability, and bar trap pressure.
2. **3 Pairwise-Disjoint 2-Bit Dice-Gauge Links `gmask[26]`** (`uint64_t` packed 2 bits per target node `j = 0..25`):
   - `code = 1`: active direct hit link ($i \to j$ where opponent can hit mover's blot at $j$ from $i$)
   - `code = 2`: prime blockade link (consecutive made points blocking enemy back checkers)
   - `code = 3`: builder/cover link (active spare/anchor able to cover or make point $j$)
3. **32 Global Phase & Tactical Invariants `phi[32]`**: regime flags (`race`, `bearoff`, `crashed`), normalized pip counts & pip difference, Keith race count difference, checkers borne off, exact gammon/backgammon reachability masks `omask[6]`, bar counts, home-board closures, max prime lengths, exact 36-roll any-hit probabilities, back-checker escape probabilities, timing, and wastage.

### 3.2 Native-$S^2$ Cayley–Möbius LLG Integrator

Each spinor $s_{i,h} \in S^2 \subset \mathbb{R}^3$ (`\|s_{i,h}\|_2 = 1`) evolves under an effective magnetic field $B_{i,h} \in \mathbb{R}^3$ via two strictly norm-preserving maps:

1. **Velocity-Clamped Cayley Precession ($SO(3)$):**
   $$r = \frac{c_\omega}{\sqrt{1 + (c_\omega / u_{\max})^2 \|B\|^2}} B, \qquad s_{\text{rot}} = s + \frac{2}{1 + \|r\|^2}\bigl(r \times s + r \times (r \times s)\bigr)$$
2. **Conformal Möbius Damping ($PSL(2,\mathbb{C})$):**
   $$p = \frac{\gamma}{2\sqrt{1 + \|B\|^2}} B, \quad p_0 = 1 + \frac{1}{4}\|p\|^2, \quad s' = \frac{(p_0^2 - \|p\|^2) s_{\text{rot}} + 2(p \cdot s_{\text{rot}} + p_0) p}{p_0^2 + \|p\|^2 + 2 p_0 (p \cdot s_{\text{rot}})}$$

This eliminates LayerNorm completely while keeping exact unit norm across arbitrary integration depth (`128`-tick `|norm-1| = 9.99e-16`).

### 3.3 Cubeful Equity, Exact Bearoff & Multi-Ply Expectiminimax

- **Probability Head:** Computes logits over the 6 mutually exclusive outcomes `[win_bg, win_gam, win_s, lose_s, lose_gam, lose_bg]`, masked by physical legality `omask[6]` (zeroing impossible gammons/backgammons before softmax).
- **Direct 4-State Cubeful Head:** Predicts residual corrections `1.25 * tanh(craw)` over cubeless/Jacoby base equity for the 4 post-move cube states (`centered_nojac`, `centered_jac`, `mover_owns`, `opp_owns`), representing the exact post-move optimal equity when the opponent is on roll next (`ica = true`).
- **Pre-Roll Cube Evaluation (`EvaluateCube`):**
  - `1-ply`: Uses exact direct neural `tk_eq1 = 2 * (-cf[2])` (where `ica = false` is exact) combined with exact closed-form Janowski `(a, b, CP, TP)` no-double equity calibrated by the neural volatility residual, plus Jacoby dominance clamping.
  - `2-ply`: Safe window gating short-circuits clear no-doubles (`tk < 0.22`), clear Jacoby cashes (`tk > 1.35`), and clear too-good positions in 1 eval, and expands all 21 rolls with Zobrist deduplication inside the live double/take window (achieving **`100.0%` take/drop** and **`98.8%` double** agreement vs Open Sage `2P`).
- **Batched Multi-Ply Search (`CirnoSearchEngine`):** Cross-roll Zobrist deduplication (`BatchBoardDedup`) collapses all `2-ply` and selective `3-ply` (including ply-3 mover double/redouble options) leaf nodes into a single fused GPU/SIMD batch, short-circuiting terminal and 1-sided bearoff boards via `ExactBearoffSolver`.

---

## 4. Target Hardware Implementations

### 4.1 NVIDIA RTX 5090 (`sm_120`, Blackwell GB202) — `src/cirno9bg.cu` & `src/cirno9bg_train.cu`

Designed specifically for consumer Blackwell **GB202 (`sm_120`)** (`170` SMs, `128 KB` L1/SMEM per SM, `96 MB` L2) using standard warp-synchronous Tensor Core PTX (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`) — never datacenter `sm_100`-only `tcgen05.mma`:

- `k_cirno_l0_embed_ptx`: 1 warp/board parallelizing the 21 dice rolls across lanes `0..20` with `__ballot_sync` / `__shfl_sync` warp reductions.
- `k_cirno_attn_ptx`: Zero-SMEM 32-lane warp-register attention (`26` active nodes + `6` padded lanes), computing `QK^T`, masked `exp2` softmax, `A @ S`, and Cayley–Möbius LLG entirely via `__shfl_sync`.
- `k_cirno_react_llg_ptx`: Register-to-register `mma.sync.aligned.m16n8k16` axial MLP (`144 -> 16 -> 48 -> 16 -> 72`) with K-sliced PTX SiLU and bank-free 3-group LLG epilogue.
- `k_cirno_vcycle_ptx` & `k_cirno_macro_readout_ptx`: Fused V-cycle restriction/prolongation and 4-heads/warp quarter-warp shuffle Macro-Spinor + readout heads.
- **CUDA Graph capture** for batch sizes `32..4096`, eliminating host launch latency.
- **GPU Autograd Trainer (`src/cirno9bg_train.cu`)**: `CUBLAS_TF32_TENSOR_OP_MATH` GEMMs, FP32 gradient accumulation, zero-checkpoint in-register `d_s2_llg_bwd`, reverse-CSR zero-atomic Kadanoff gather, dynamic `extern __shared__` `MacroSmem`, and native `MP-2S` + WSD + SWA.

### 4.2 Apple Silicon Metal 3.1 — `mac/cirno9bg_metal.metal`

- Embedded runtime compilation (`xxd -i` $\to$ `MTLCompilerService`), `MTLFunctionConstantValues`, `@available(macOS 15.0)` `MTLMathModeFast` guard, and zero-copy `MTLResourceStorageModeShared` buffers.
- All 5 compute kernels stay strictly **`<= 16 KiB` threadgroup memory** (guaranteed `2` threadgroups/core occupancy on Apple M2 Max): Layer-0 (`7.6 KiB`), branchless FP16 `simd_shuffle` Attention (`0 B`), barrier-free per-simdgroup `simdgroup_half8x8` Reaction MLP (`14.0 KiB`), V-Cycle (`768 B`), and phased-union Macro+Readout (`9.56 KiB`).
- Measured on Apple M2 Max: **`202.5 K bd/s`** (Batch-4096), **`146.4 K bd/s`** (Batch-128), **`0.529 ms`** (Batch-32).

### 4.3 4-Board-Wide ARM64 NEON CPU — `src/cirno9bg_cpu_ref.h`

- `CirnoCpuModel::EvalNeural4` evaluates **4 boards simultaneously in lockstep** across `float32x4_t` lanes `0..3` (zero horizontal reductions, 4× amortized weight loads, degree-6 minimax `neon_exp2_f32`, vectorized `neon_llg4`), hitting **`7.15e-07` parity** vs scalar FP32 and **`33.3 K bd/s`** across 8 threads (`0.739 ms/move` live 1-ply play).
- Hybrid dispatch (`--hybrid 48`) routes small 1-ply batches to zero-overhead 4-wide NEON and larger 2-ply/3-ply batches to Metal 3.1 GPU.

---

## 5. Training & DAgger Super-Teacher Pipeline

1. **Zero-Leakage Corpus Construction (`tools/bench_vs_opensage --build-dataset`):**
   - `577,433` unique training positions (`443,096` non-benchmark rollouts + `134,337` Open Sage Stage 13 game & runner-up trajectories), all augmented with 4-state cubeful targets.
   - Strict hash firewall blocked `237,864` hashes (all 5 `*-benchmark-rollout` suites + flipped perspectives) and filtered `4,451` duplicates.
2. **Stage 1 (5 epochs, MPS):** `MP-2S(p=1/4, rms_graft)` + WSD `1 - sqrt(q)` + SWA $\to$ `val_cl_ER = 35.53 mp`, `val_cf_MAE = 0.0373`, `Pasko = 45.40 mp`.
3. **Stage 2 (DAgger Round 1, 4 epochs, MPS):** Harvested `37,786` disagreement/trajectory boards from 900 live games and labeled all of them with **Open Sage Stage 13 `2P` super-teacher** $\to$ `val_cl_ER = 33.11 mp`, `val_cf_MAE = 0.0337`, `Pasko = 42.69 mp`.
4. **Stage 3 (DAgger Round 2, 3 epochs, MPS, `--lam-cf 3.8`):** Harvested `28,254` cubeful trajectory, disagreement, and **2-ply opponent reply leaf** boards from 1,200 live cubeful games (`seed = 777777`, zero overlap) and labeled all of them with **Open Sage Stage 13 `2P` super-teacher** $\to$ **`val_cl_ER = 32.49 mp`**, **`val_cf_MAE = 0.0322`**, **`Pasko = 41.97 mp`** (beating Open Sage Stage 13's `42.40 mp`).
