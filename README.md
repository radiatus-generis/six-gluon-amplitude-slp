# `six-gluon-amplitude-slp-v1`

A self-contained, deterministic Physics Commons benchmark package for **Minimal-Operation Prime-Independent $\mathbb{Q}$-SLP Evaluation of Six-Gluon Tree-Level NMHV Scattering Amplitudes** in 4D spinor-helicity variables.

## 1. Physics & Mathematical Formulation

### Spinor-Helicity & Amplitude Conventions
Both baseline and challenger specify a **single prime-independent rational Straight-Line Program (SLP) over $\mathbb{Q}$** using integer constants bounded by $|c| \le 1{,}000{,}000$ (`MAX_CONST_ABS = 10**6`) and generically nonzero intermediate denominators, verified against both finite-field and exact rational oracles:
- **Default verification (`src/check.py`)**: checks the 3 deterministic reference primes $p_1 = 2^{61} - 1 = 2305843009213693951$, $p_2 = 2^{31} - 1 = 2147483647$, and $p_3 = 2^{31} - 19 = 2147483629$, **plus** 2 fresh randomized 61-bit primes sampled via `secrets` (`os.urandom`), **plus** exact rational evaluation over $\mathbb{Q}$ via `fractions.Fraction` (closing any CRT / prime-tuned loophole). Optional `--primes`, `--random-primes`, `--rational-points`, and `--seed` flags are supported.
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

### Strictly Disjoint Benchmark Tiers (`instances.json`)
The two tiers partition the three dihedral-inequivalent 6-gluon NMHV helicity sectors without overlap, so their `Combined` sum counts each of the 3 sectors exactly once:
1. **`tier1_nmhv_135`** — Single alternating NMHV helicity sector $\{1,3,5\}$ (`num_outputs = 1`, testing $Z_3$-symmetric 3-term cancellation):
   $$A_6(1^-, 2^+, 3^-, 4^+, 5^-, 6^+) = \frac{\langle 1\,3\rangle^4 [4\,6]^4}{s_{123}\langle 1\,2\rangle\langle 2\,3\rangle [4\,5][5\,6]\langle 1|2+3|4]\langle 3|1+2|6]} + \frac{\langle 3\,5\rangle^4 [6\,2]^4}{s_{345}\langle 3\,4\rangle\langle 4\,5\rangle [6\,1][1\,2]\langle 3|4+5|6]\langle 5|3+4|2]} + \frac{\langle 5\,1\rangle^4 [2\,4]^4}{s_{561}\langle 5\,6\rangle\langle 6\,1\rangle [2\,3][3\,4]\langle 5|6+1|2]\langle 1|5+6|4]}$$

2. **`tier2_nmhv_123_124`** — Joint 2-output evaluation of **only the remaining two** dihedral-inequivalent 6-gluon NMHV helicity sectors $\{1,2,3\}$ and $\{1,2,4\}$ (`num_outputs = 2`, strictly disjoint from `tier1_nmhv_135`):
   - Output 0: $A_6(1^-, 2^-, 3^-, 4^+, 5^+, 6^+)$ (2-term BCFW $[3,4\rangle$-shift)
   - Output 1: $A_6(1^-, 2^-, 3^+, 4^-, 5^+, 6^+)$ (3-term BCFW $[1,6\rangle$-shift)

## 2. Allowed $\mathbb{Q}$-SLP Opcodes & Cost Rules

A submission JSON has `"benchmark_id": "six-gluon-amplitude-slp-v1"` and `"submissions"` mapping each tier ID to `{"nodes": [...], "outputs": [...]}` in strict topological DAG order (`0 <= arg < node_idx`).

Only **7 opcodes** are allowed:
1. `input`: `{"op": "input", "name": "<primitive>"}` — loads one of the 30 primitive spinor brackets (`ang_{i}_{j}`, `sq_{i}_{j}` for $1 \le i < j \le 6$). Cost: `0`.
2. `const`: `{"op": "const", "value": c}` — integer constant $c \in \mathbb{Z}$ with $|c| \le 1{,}000{,}000$ (`MAX_CONST_ABS = 10**6`). Cost: `0`.
3. `neg`: `{"op": "neg", "args": [a]}` — unary negation $-x_a$. Cost: `0`.
4. `add`: `{"op": "add", "args": [a, b]}` — addition $x_a + x_b$. Cost: `+1` `add_sub`.
5. `sub`: `{"op": "sub", "args": [a, b]}` — subtraction $x_a - x_b$. Cost: `+1` `add_sub`.
6. `mul`: `{"op": "mul", "args": [a, b]}` — multiplication $x_a \cdot x_b$. Cost: `0` if either operand is a `const` node in `{0, 1, -1}` (trivial multiplication uncounted); otherwise `+1` `mul_div`.
7. `div`: `{"op": "div", "args": [a, b]}` — division $x_a / x_b$ (must be nonzero on generic kinematic points). Cost: `0` if the divisor `b` is a `const` node in `{1, -1}` (trivial division uncounted); otherwise `+1` `mul_div`.

Deterministic metrics computed by `src/slp.py` and verified by `src/check.py`:
- **`mul_div`** (`num_mul_div`, *primary objective*): count of non-trivial `mul` and `div` instructions.
- **`add_sub`** (`num_add_sub`): count of `add` and `sub` instructions.
- **`total`**: `mul_div + add_sub` (total non-trivial arithmetic operations, *secondary tie-breaker*).
- **`circuit_depth`**: longest path from any `input`/`const` to any output.

## 3. Baseline vs. Challenger Operation Counts

`scripts/optimize_slp.py` combines general algebraic SLP optimization (peephole simplification, fraction cancellation, momentum-conservation canonicalization, balanced product trees, elimination of single-use reciprocals in favor of direct division, global CSE, and DCE) with **dual-conformal $R$-invariant synthesis** in the 3-term cyclic basis $\{R_1, R_3, R_5\}$ (via $(1)+(3)+(5) = (2)+(4)+(6)$ with $R_5(123)=0$, shared helicity-independent denominators $D_1, D_3, D_5$, shared 3-brackets, and multi-start dihedral/parity search).

| Tier | Baseline `mul/div` | Challenger `mul/div` | Baseline `add/sub` | Challenger `add/sub` | Baseline Total | Challenger Total | Baseline Depth | Challenger Depth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tier1_nmhv_135` | 57 | **42** | 14 | **11** | 71 | **53** | 13 | **11** |
| `tier2_nmhv_123_124` | 83 | **48** | 25 | **14** | 108 | **62** | 13 | **11** |
| **Combined** | **140** | **90** | **39** | **25** | **179** | **115** | — | — |

### Open Question: Lexicographic Minimization & Lower-Bound Problem
Under the **strict lexicographic ordering `(mul_div, total)`**—where `mul_div` (non-trivial `mul + div` count) is the primary objective and `total = add + sub + mul + div` (non-trivial operations) is the secondary tie-breaker—what is the minimum achievable `(mul_div, total)` over all valid $\mathbb{Q}$-SLPs using the 7 allowed opcodes (`input`, `const` with $|c| \le 10^6$, `neg`, `add`, `sub`, `mul`, `div`)?
- **Current Challenger Upper Bounds:**
  - `tier1_nmhv_135`: `(42, 53)` (vs. baseline `(57, 71)`).
  - `tier2_nmhv_123_124`: `(48, 62)` (vs. baseline `(83, 108)`).
  - **Combined (disjoint across all 3 NMHV sectors):** `(90, 115)` (vs. baseline `(140, 179)`).
- **Positive Result:** A verified $\mathbb{Q}$-SLP passing `src/check.py` that achieves a strictly smaller lexicographic pair `(mul_div, total)` on `tier1_nmhv_135`, `tier2_nmhv_123_124`, or their disjoint combination.
- **Negative Result:** A certified algebraic or arithmetic-circuit lower bound proving that no $\mathbb{Q}$-SLP over the 7 allowed opcodes (with exact momentum-conservation and Schouten relations on the 30 primitive spinor brackets) can achieve `(mul_div, total)` strictly below a stated bound on `tier1_nmhv_135`, `tier2_nmhv_123_124`, or their combination.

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
- **Tools used:** Gemini 4 Hydrogen (Medium) via Google Antigravity CLI (agy) and Python.

### Contributors
`Demetrio Belenky | Independent researcher | radiatus-generis | proposer, checker-author, solver`
