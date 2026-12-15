# `six-gluon-amplitude-slp-v1`

A self-contained, deterministic Physics Commons benchmark package for **Minimal-Operation Prime-Independent $\mathbb{Q}$-SLP Evaluation of Six-Gluon Tree-Level NMHV Scattering Amplitudes** in 4D spinor-helicity variables.

## 1. Physics & Mathematical Formulation

### Spinor-Helicity & Amplitude Conventions
Both baseline and challenger specify a **single prime-independent rational Straight-Line Program (SLP) over $\mathbb{Q}$** using integer constants and generically nonzero intermediate denominators, verified modulo multiple primes $p$:
- Default prime fields: $p_1 = 2^{61} - 1 = 2305843009213693951$, $p_2 = 2^{31} - 1 = 2147483647$, and $p_3 = 2^{31} - 19 = 2147483629$ (with optional `--primes` and `--seed` in `src/check.py`).
- Massless 6-particle kinematics $\lambda_i^\alpha, \tilde{\lambda}_i^{\dot{\alpha}}$ satisfy exact momentum conservation $\sum_{i=1}^6 \lambda_i^\alpha \tilde{\lambda}_i^{\dot{\beta}} = 0$ by sampling $\lambda_1,\dots,\lambda_6$ and $\tilde{\lambda}_1,\dots,\tilde{\lambda}_4$ uniformly (requiring $\langle 5\,6\rangle \neq 0$) and solving for $\tilde{\lambda}_5, \tilde{\lambda}_6$.
- Spinor brackets ($1 \le i < j \le 6$, named `ang_{i}_{j}` and `sq_{i}_{j}`):
  $$\langle i\,j\rangle = \lambda_i^1 \lambda_j^2 - \lambda_i^2 \lambda_j^1, \qquad [i\,j] = \tilde{\lambda}_i^1 \tilde{\lambda}_j^2 - \tilde{\lambda}_i^2 \tilde{\lambda}_j^1.$$
- Mandelstam invariants:
  $$s_{ij} = (p_i + p_j)^2 = \langle i\,j\rangle [j\,i] = -\langle i\,j\rangle [i\,j], \qquad s_{ijk} = s_{ij} + s_{jk} + s_{ik}.$$
- Parke–Taylor MHV normalization ($+1$ prefactor):
  $$A_n^{\text{MHV}} = +\frac{\langle i\,j\rangle^4}{\langle 1\,2\rangle \langle 2\,3\rangle \cdots \langle n\,1\rangle}.$$
- 3-point anti-MHV ($\overline{\text{MHV}}$) amplitude sign in BCFW recursion (for two positive-helicity legs $i, j$ and one negative-helicity leg $k$):
  $$A_3^{\overline{\text{MHV}}} = -\frac{[i\,j]^4}{[1\,2][2\,3][3\,1]} = -\frac{[i\,j]^3}{[j\,k][k\,i]},$$
  with internal momentum continuation $|-P\rangle = -|P\rangle$, $|-P] = |P]$.

### Non-Overlapping Benchmark Tiers (`instances.json`)
1. **`tier1_nmhv_135`** — Single alternating NMHV helicity sector $\{1,3,5\}$ (testing $Z_3$-symmetric 3-term cancellation):
   $$A_6(1^-, 2^+, 3^-, 4^+, 5^-, 6^+) = \frac{\langle 1\,3\rangle^4 [4\,6]^4}{s_{123}\langle 1\,2\rangle\langle 2\,3\rangle [4\,5][5\,6]\langle 1|2+3|4]\langle 3|1+2|6]} + \frac{\langle 3\,5\rangle^4 [6\,2]^4}{s_{345}\langle 3\,4\rangle\langle 4\,5\rangle [6\,1][1\,2]\langle 3|4+5|6]\langle 5|3+4|2]} + \frac{\langle 5\,1\rangle^4 [2\,4]^4}{s_{561}\langle 5\,6\rangle\langle 6\,1\rangle [2\,3][3\,4]\langle 5|6+1|2]\langle 1|5+6|4]}$$

2. **`tier2_nmhv_all_sectors`** — Joint 3-output evaluation of **all three dihedral-inequivalent** 6-gluon NMHV helicity sectors $\{1,2,3\}$, $\{1,2,4\}$, and $\{1,3,5\}$ (without double-counting $\{1,2,3\}$ across tiers):
   - Output 0: $A_6(1^-, 2^-, 3^-, 4^+, 5^+, 6^+)$ (2-term BCFW $[3,4\rangle$-shift)
   - Output 1: $A_6(1^-, 2^-, 3^+, 4^-, 5^+, 6^+)$ (3-term BCFW $[1,6\rangle$-shift)
   - Output 2: $A_6(1^-, 2^+, 3^-, 4^+, 5^-, 6^+)$ ($Z_3$-symmetric 3-term form)

## 2. SLP Schema & Cost Metrics

A submission JSON has `"benchmark_id": "six-gluon-amplitude-slp-v1"` and `"submissions"` mapping each tier ID to `{"nodes": [...], "outputs": [...]}`. Each node is a topological DAG instruction (`input`, `const` with integer literal, `neg`, `add`, `sub`, `mul`, `div`).

Metrics computed by `src/slp.py` and verified by `src/check.py`:
- **`num_mul_div`** *(primary cost)*: count of non-trivial `mul` (excluding multiplication by `0, 1, -1`) and non-trivial `div` (excluding division by `1, -1`).
- **`num_add_sub`** *(secondary tie-breaker)*: count of `add` and `sub` instructions.
- **`total`**: `num_mul_div + num_add_sub`.
- **`circuit_depth`**: longest path from any `input`/`const` to any output.

## 3. Baseline vs. Challenger Operation Counts

`scripts/optimize_slp.py` combines general algebraic SLP optimization (peephole simplification, fraction cancellation, momentum-conservation canonicalization, balanced product trees, elimination of single-use reciprocals in favor of direct division, global CSE, and DCE) with **dual-conformal $R$-invariant synthesis** in the 3-term cyclic basis $\{R_1, R_3, R_5\}$ (via $(1)+(3)+(5) = (2)+(4)+(6)$ with $R_5(123)=0$, shared helicity-independent denominators $D_1, D_3, D_5$, shared 3-brackets, and multi-start dihedral/parity search).

| Tier | Baseline `mul/div` | Challenger `mul/div` | Baseline `add/sub` | Challenger `add/sub` | Baseline Total | Challenger Total | Baseline Depth | Challenger Depth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tier1_nmhv_135` | 57 | **43** | 14 | **11** | 71 | **54** | 13 | **10** |
| `tier2_nmhv_all_sectors` | 140 | **63** | 39 | **16** | 179 | **79** | 13 | **11** |
| **Combined** | **197** | **106** | **53** | **27** | **250** | **133** | — | — |

### Open Question Targets (Strictly Below Tightened Challenger)
Can an automated symbolic/DAG optimizer or physics-informed synthesis beat the tightened challenger by **at least 10–15%** on both `mul/div` and `total` operations (so trivial DAG rewrites cannot beat the benchmark)?
- **`tier1_nmhv_135`**: $\le 37$ `mul/div` and $\le 47$ `total` operations (vs. challenger `43` / `54`).
- **`tier2_nmhv_all_sectors`**: $\le 54$ `mul/div` and $\le 68$ `total` operations (vs. challenger `63` / `79`).
- **Combined**: $\le 91$ `mul/div` and $\le 115$ `total` operations (vs. challenger `106` / `133`).

## 4. Related Work
- **Gu & Krippendorf (`arXiv:2607.21629`)**: Automated symbolic/neural simplification of scattering amplitudes; our benchmark provides an exact multi-prime-verified $\mathbb{Q}$-SLP cost model for multi-sector 6-gluon NMHV evaluation.
- **Reiter (`arXiv:0907.3714`)**: Optimal numerical evaluation of multi-gluon amplitudes via common subexpression sharing in helicity/color-ordered spinor-helicity representations.
- **Kuipers, Ueda, & Vermaseren (`arXiv:1310.7007`)**: Code optimization in FORM using Horner schemes, common subexpression elimination, and greedy/MCTS polynomial factorization; our problem extends this to rational $\mathbb{Q}$-SLPs on the 6-particle momentum-conservation and Schouten variety with dual-conformal $R$-invariant identities.

## 5. Reproducibility Commands

```bash
# Regenerate baselines_submission.json and instances.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m scripts.build_baselines

# Run algebraic & R-invariant optimizer to regenerate challenger_submission.json and update instances.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m scripts.optimize_slp

# Verify submissions against the F_p oracle across multiple primes & seeds
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m src.check baselines_submission.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m src.check challenger_submission.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m src.check challenger_submission.json --seed 10000 --primes 2305843009213693951,2147483647,2147483629,1000000007,998244353

# Run full unit & integration test suite
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m unittest discover -s tests -v
```

## 6. License & Attribution

- **Code:** Licensed under the [Apache License, Version 2.0](LICENSE) (`Apache-2.0`).
- **Benchmark text & documentation:** Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Contributor:** `Demetrio Belenky | Independent researcher | radiatus-generis | proposer, checker-author, solver`
- **Tools used:** Gemini 4 Hydrogen (via Google Antigravity CLI), Python, and C.
