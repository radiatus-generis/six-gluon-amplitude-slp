# `six-gluon-amplitude-slp-v1`

A self-contained, deterministic Physics Commons benchmark package for **Minimal-Operation Straight-Line Program (SLP) Evaluation of Six-Gluon Tree-Level Scattering Amplitudes** in 4D spinor-helicity variables over large prime finite fields $\mathbb{F}_p$.

## 1. Physics & Mathematical Formulation

### Spinor-Helicity Conventions over $\mathbb{F}_p$
Massless 6-particle kinematics are sampled over three independent prime fields:
- $p_1 = 2^{61} - 1 = 2305843009213693951$
- $p_2 = 2^{31} - 1 = 2147483647$
- $p_3 = 2^{31} - 19 = 2147483629$

For each particle $i \in \{1,\dots,6\}$, spinors $\lambda_i^\alpha, \tilde{\lambda}_i^{\dot{\alpha}} \in \mathbb{F}_p^2$ satisfy exact momentum conservation:
$$\sum_{i=1}^6 \lambda_i^\alpha \tilde{\lambda}_i^{\dot{\beta}} \equiv 0 \pmod p$$
by sampling $\lambda_1,\dots,\lambda_6$ and $\tilde{\lambda}_1,\dots,\tilde{\lambda}_4$ uniformly (with $\langle 5 6 \rangle \not\equiv 0 \pmod p$) and solving for $\tilde{\lambda}_5, \tilde{\lambda}_6$.

The primitive SLP inputs are the $15$ angle brackets and $15$ square brackets ($1 \le i < j \le 6$):
$$\langle i j \rangle = \lambda_i^1 \lambda_j^2 - \lambda_i^2 \lambda_j^1, \qquad [i j] = \tilde{\lambda}_i^1 \tilde{\lambda}_j^2 - \tilde{\lambda}_i^2 \tilde{\lambda}_j^1,$$
named `ang_{i}_{j}` and `sq_{i}_{j}`, with $s_{ij} = \langle i j \rangle [j i] = -\langle i j \rangle [i j]$ and $s_{ijk} = s_{ij} + s_{jk} + s_{ik}$.

### Benchmark Tiers (`instances.json`)
1. **`tier1_mhv_single`** — Single color-ordered MHV amplitude (Parke–Taylor):
   $$A_6(1^-, 2^-, 3^+, 4^+, 5^+, 6^+) = \frac{\langle 1 2 \rangle^4}{\langle 1 2 \rangle \langle 2 3 \rangle \langle 3 4 \rangle \langle 4 5 \rangle \langle 5 6 \rangle \langle 6 1 \rangle}$$

2. **`tier2_nmhv_split`** — Split-helicity NMHV amplitude (2-term BCFW $[3,4\rangle$-shift):
   $$A_6(1^-, 2^-, 3^-, 4^+, 5^+, 6^+) = \frac{\langle 1 | 2+3 | 4]^3}{s_{234} [2 3] [3 4] \langle 5 6 \rangle \langle 6 1 \rangle \langle 5 | 3+4 | 2]} + \frac{\langle 3 | 4+5 | 6]^3}{s_{345} \langle 3 4 \rangle \langle 4 5 \rangle [6 1] [1 2] \langle 5 | 3+4 | 2]}$$

3. **`tier3_nmhv_all_sectors`** — Joint 3-output evaluation of three cyclic-inequivalent 6-gluon NMHV helicity sectors simultaneously (the adjacent cluster $\{1,2,3\}$ plus both reflection-conjugate split sectors $\{1,2,4\}$ and $\{1,2,5\}$; under full dihedral $D_6$ equivalence $\{1,2,4\}$ and $\{1,2,5\}$ are reflection-related, and the alternating sector $\{1,3,5\}$ is left for a future `v2` extension):
   - Output 0: $A_6(1^-, 2^-, 3^-, 4^+, 5^+, 6^+)$
   - Output 1: $A_6(1^-, 2^-, 3^+, 4^-, 5^+, 6^+)$ (3-term BCFW $[1,6\rangle$-shift)
     $$A_6(1^-, 2^-, 3^+, 4^-, 5^+, 6^+) = \frac{\langle 4 | 1+2 | 6]^4}{s_{345} [1 2] [1 6] \langle 3 4 \rangle \langle 4 5 \rangle \langle 3 | 1+2 | 6] \langle 5 | 3+4 | 2]} + \frac{\langle 1 2 \rangle^3 [5 6]^3}{s_{123} \langle 2 3 \rangle [4 5] \langle 3 | 1+2 | 6] \langle 1 | 2+3 | 4]} - \frac{\langle 1 | 5+6 | 3]^4}{s_{561} \langle 1 6 \rangle \langle 5 6 \rangle [2 3] [3 4] \langle 1 | 2+3 | 4] \langle 5 | 3+4 | 2]}$$
   - Output 2: $A_6(1^-, 2^-, 3^+, 4^+, 5^-, 6^+)$ (obtained from Output 1 via reflection $(1,2,3,4,5,6) \to (2,1,6,5,4,3)$)

## 2. SLP Schema & Cost Metrics

A submission JSON has top-level keys `"benchmark_id": "six-gluon-amplitude-slp-v1"` and `"submissions"`, mapping each tier ID to `{"nodes": [...], "outputs": [...]}`.

Each node in `"nodes"` is a topological DAG instruction:
- `{"op": "input", "name": "ang_1_2"}` (or `sq_i_j`, depth `0`)
- `{"op": "const", "value": <int>}` (depth `0`)
- `{"op": "neg", "args": [i]}` (`0 <= i < idx`)
- `{"op": "add" | "sub" | "mul" | "div", "args": [i, j]}` (`0 <= i, j < idx`)

Metrics computed by `src/slp.py` and verified by `src/check.py`:
- **`num_mul_div`** *(primary cost)*: count of non-trivial `mul` (excluding multiplication by `0, 1, -1`) and non-trivial `div` (excluding division by `1, -1`).
- **`num_add_sub`** *(secondary tie-breaker)*: count of `add` and `sub` instructions.
- **`circuit_depth`**: longest path from any `input`/`const` to any output.

The verifier `src/check.py` enforces DAG acyclicity, valid opcode/operand bounds, finite-field division safety, and exact finite-field agreement against `src/oracle.py` across 192 deterministic kinematic points (64 non-singular $\mathbb{F}_p$ points per prime over three large primes $p_1 = 2^{61}-1$, $p_2 = 2^{31}-1$, $p_3 = 2^{31}-19$) on the exact 6-particle momentum-conservation variety. Multi-prime finite-field agreement provides strong probabilistic evidence on the variety rather than a formal symbolic denominator-cleared identity proof; an optional `--seed` flag supports fresh withheld-seed multi-prime checks.

## 3. Baseline vs. Challenger Operation Counts

`scripts/optimize_slp.py` combines general algebraic SLP optimization (peephole simplification, fraction cancellation, momentum-conservation canonicalization, common-denominator factoring, global CSE, and DCE) with **dual-conformal R-invariant synthesis** on `tier3_nmhv_all_sectors` (expressing all three NMHV sectors in the 3-term basis $\{R_1, R_3, R_5\}$ via $(1)+(3)+(5) = (2)+(4)+(6)$ with $R_5(123)=0$, shared helicity-independent denominators $D_1, D_3, D_5$, shared 3-brackets, and inverse factoring).

| Tier | Baseline `num_mul_div` | Challenger `num_mul_div` | Baseline `num_add_sub` | Challenger `num_add_sub` | Baseline Depth | Challenger Depth |
|---|---:|---:|---:|---:|---:|---:|
| `tier1_mhv_single` | 8 | 7 | 0 | 0 | 6 | 6 |
| `tier2_nmhv_split` | 30 | 26 | 9 | 8 | 11 | 8 |
| `tier3_nmhv_all_sectors` | 136 | 66 | 41 | 17 | 13 | 10 |
| **Total** | **174** | **99** | **50** | **25** | — | — |

## 4. Reproducibility Commands

```bash
# Regenerate baselines_submission.json and instances.json
python3 -m scripts.build_baselines

# Run algebraic optimizer to regenerate challenger_submission.json
python3 -m scripts.optimize_slp

# Verify submissions against the F_p oracle (64 points x 3 primes; optional --seed for withheld-seed checks)
python3 -m src.check baselines_submission.json
python3 -m src.check challenger_submission.json
python3 -m src.check challenger_submission.json --seed 10000

# Run full unit & integration test suite
python3 -m unittest discover -s tests -v
```
