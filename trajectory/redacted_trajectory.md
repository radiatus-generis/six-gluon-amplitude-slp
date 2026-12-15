# Redacted AI Trajectory — `six-gluon-amplitude-slp-v1`

- **Date:** 2026-12-15
- **Tools:** `agy` CLI (`Gemini 4 Hydrogen Medium`), Python 3.13
- **Workflow Summary:**
  1. Inspected `src/kinematics.py`, `src/oracle.py`, `src/slp.py`, `src/check.py`, `scripts/build_baselines.py`, `scripts/optimize_slp.py`, `tests/test_slp.py`, `instances.json`, and `README.md` to verify exact 4D spinor-helicity conventions ($\langle i\,j\rangle$, $[i\,j]$, $s_{ij} = \langle i\,j\rangle [j\,i] = -\langle i\,j\rangle [i\,j]$, $+1$ Parke–Taylor MHV prefactor, and $-1$ 3-point $\overline{\text{MHV}}$ sign in BCFW recursion).
  2. Revised benchmark to two non-overlapping prime-independent $\mathbb{Q}$-SLP tiers: `tier1_nmhv_135` (alternating `{1,3,5}`, `num_outputs=1`) and `tier2_nmhv_all_sectors` (all three dihedral-inequivalent NMHV sectors `{1,2,3}`, `{1,2,4}`, `{1,3,5}`, `num_outputs=3`), eliminating `{1,2,3}` double-counting and dropping the trivial MHV tier.
  3. Upgraded `scripts/optimize_slp.py` with balanced product trees (`_balanced_mul_tree`), elimination of single-use reciprocals (`eliminate_reciprocals`) in favor of direct division, multi-start dihedral/parity search on `tier1_nmhv_135`, and joint $\{R_1, R_3, R_5\}$ synthesis on `tier2_nmhv_all_sectors`.
  4. Regenerated `baselines_submission.json`, `instances.json`, and `challenger_submission.json`:
     - `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m scripts.build_baselines` -> `tier1_nmhv_135`: `57 mul/div, 14 add/sub, depth=13`; `tier2_nmhv_all_sectors`: `140 mul/div, 39 add/sub, depth=13`.
     - `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m scripts.optimize_slp` -> `tier1_nmhv_135`: `43 mul/div, 11 add/sub, depth=10, nodes=75`; `tier2_nmhv_all_sectors`: `63 mul/div, 16 add/sub, depth=11, nodes=102`.
  5. Verified multi-prime & withheld-seed checks and full unit/integration test suite:
     - `python3 -m src.check baselines_submission.json` -> `PASS (six-gluon-amplitude-slp-v1) - total_mul_div=197, total_add_sub=53` (192 points/tier).
     - `python3 -m src.check challenger_submission.json` -> `PASS (six-gluon-amplitude-slp-v1) - total_mul_div=106, total_add_sub=27` (192 points/tier).
     - `python3 -m src.check challenger_submission.json --seed 10000 --primes 2305843009213693951,2147483647,2147483629,1000000007,998244353` -> `PASS (six-gluon-amplitude-slp-v1) - total_mul_div=106, total_add_sub=27` (320 points/tier).
     - `python3 -m unittest discover -s tests -v` -> `Ran 8 tests in 1.986s - OK`.
  6. Regenerated `SHA256SUMS` and verified `sha256sum -c SHA256SUMS`.
