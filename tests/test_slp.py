"""Unit and integration tests for six-gluon-amplitude-slp-v1."""

from __future__ import annotations

import copy
import json
import unittest
from fractions import Fraction
from pathlib import Path

from src.check import VerificationError, verify_submission, verify_tier
from src.kinematics import PRIMES, mod_inv, sample_kinematics
from src.oracle import (
    eval_bcfw_general,
    eval_nmhv_123,
    eval_nmhv_124,
    eval_nmhv_125,
    eval_tier1_mhv,
)
from src.slp import evaluate_slp

ROOT = Path(__file__).resolve().parent.parent


class TestKinematicsAndOracle(unittest.TestCase):
    """Verify spinor-helicity identities and physical symmetries of the F_p oracle."""

    def test_momentum_conservation_and_schouten(self) -> None:
        for p in PRIMES:
            for seed in range(5):
                kin = sample_kinematics(p, seed)
                self.assertTrue(kin.check_momentum_conservation())
                # Schouten identity for angle brackets: <12><34> + <13><42> + <14><23> == 0
                ang_schouten = (
                    kin.ang(1, 2) * kin.ang(3, 4)
                    + kin.ang(1, 3) * kin.ang(4, 2)
                    + kin.ang(1, 4) * kin.ang(2, 3)
                ) % p
                self.assertEqual(ang_schouten, 0)
                # Schouten identity for square brackets: [12][34] + [13][42] + [14][23] == 0
                sq_schouten = (
                    kin.sq(1, 2) * kin.sq(3, 4)
                    + kin.sq(1, 3) * kin.sq(4, 2)
                    + kin.sq(1, 4) * kin.sq(2, 3)
                ) % p
                self.assertEqual(sq_schouten, 0)

    def test_little_group_scaling_covariance(self) -> None:
        t_vals = [3, 5, 7, 11, 13, 17]
        cases = [
            ((-1, -1, 1, 1, 1, 1), eval_tier1_mhv),
            ((-1, -1, -1, 1, 1, 1), eval_nmhv_123),
            ((-1, -1, 1, -1, 1, 1), eval_nmhv_124),
            ((-1, -1, 1, 1, -1, 1), eval_nmhv_125),
        ]
        for p in PRIMES:
            kin = sample_kinematics(p, 2)
            kin_scaled = kin.scale_little_group(t_vals)
            for hels, fn in cases:
                val = fn(kin)
                val_scaled = fn(kin_scaled)
                factor = 1
                for t, h in zip(t_vals, hels):
                    # A_6 -> t_i^{-2 h_i} A_6
                    if h == -1:
                        factor = (factor * t * t) % p
                    else:
                        inv_t = mod_inv(t, p)
                        factor = (factor * inv_t * inv_t) % p
                self.assertEqual(val_scaled, (factor * val) % p)

    def test_cyclic_invariance_and_reflection_symmetry(self) -> None:
        for p in PRIMES:
            kin = sample_kinematics(p, 3)
            # Cyclic shift by 1: (1-,2-,3+,4+,5+,6+) -> (2-,3+,4+,5+,6+,1-)
            kin_c1 = kin.cyclic_shift(1)
            self.assertEqual(
                eval_tier1_mhv(kin),
                eval_bcfw_general(
                    kin_c1.lambdas, kin_c1.tilde_lambdas, (-1, 1, 1, 1, 1, -1), p
                ),
            )
            # Reflection symmetry: (-1)^6 = +1 for 6 gluons
            kin_rev = kin.reverse_order()
            self.assertEqual(
                eval_nmhv_123(kin),
                eval_bcfw_general(
                    kin_rev.lambdas, kin_rev.tilde_lambdas, (1, 1, 1, -1, -1, -1), p
                ),
            )
            # Dihedral reflection (1,2,3,4,5,6) -> (2,1,6,5,4,3) relates {1,2,4} and {1,2,5}
            perm_refl = [1, 0, 5, 4, 3, 2]
            kin_dihedral = type(kin)(
                [kin.lambdas[idx] for idx in perm_refl],
                [kin.tilde_lambdas[idx] for idx in perm_refl],
                p,
            )
            self.assertEqual(eval_nmhv_125(kin), eval_nmhv_124(kin_dihedral))

    def test_two_channel_bcfw_equivalence_spurious_pole_cancellation(self) -> None:
        """Compare independent BCFW shift channels [1,2>-shift vs [3,4>-shift vs closed-form."""
        sectors = [
            ((-1, -1, 1, 1, 1, 1), eval_tier1_mhv, (0, 1), (2, 3)),
            ((-1, -1, -1, 1, 1, 1), eval_nmhv_123, (0, 1), (2, 3)),
            ((-1, -1, 1, -1, 1, 1), eval_nmhv_124, (0, 1), (4, 5)),
            ((-1, -1, 1, 1, -1, 1), eval_nmhv_125, (0, 1), (2, 3)),
        ]
        for p in PRIMES[:2]:
            for seed in range(4):
                kin = sample_kinematics(p, seed)
                for hels, fn, ch1, ch2 in sectors:
                    v_cf = fn(kin)
                    v_ch1 = eval_bcfw_general(kin.lambdas, kin.tilde_lambdas, hels, p, ch1)
                    v_ch2 = eval_bcfw_general(kin.lambdas, kin.tilde_lambdas, hels, p, ch2)
                    self.assertEqual(v_cf, v_ch1)
                    self.assertEqual(v_cf, v_ch2)


class TestVerifierAndSubmissions(unittest.TestCase):
    """Verify baselines_submission.json, challenger_submission.json, and verifier rejections."""

    def test_baselines_and_challenger_pass(self) -> None:
        baseline = json.loads((ROOT / "baselines_submission.json").read_text(encoding="utf-8"))
        challenger = json.loads((ROOT / "challenger_submission.json").read_text(encoding="utf-8"))

        rep_base = verify_submission(baseline)
        rep_chal = verify_submission(challenger)
        self.assertEqual(rep_base["status"], "PASS")
        self.assertEqual(rep_chal["status"], "PASS")

        # Challenger must strictly improve mul_div on every tier
        for tid in ("tier1_mhv_single", "tier2_nmhv_split", "tier3_nmhv_all_sectors"):
            self.assertLess(
                rep_chal["tiers"][tid]["num_mul_div"],
                rep_base["tiers"][tid]["num_mul_div"],
            )

        # Fresh withheld-seed check
        rep_withheld = verify_submission(challenger, points_per_prime=8, start_seed=10000)
        self.assertEqual(rep_withheld["status"], "PASS")

    def test_three_way_agreement_bcfw_closed_form_and_slps(self) -> None:
        """Verify 3-way agreement: general recursive BCFW == closed-form == baseline SLP == challenger SLP."""
        baseline = json.loads((ROOT / "baselines_submission.json").read_text(encoding="utf-8"))
        challenger = json.loads((ROOT / "challenger_submission.json").read_text(encoding="utf-8"))

        for p in PRIMES:
            for seed in range(3):
                kin = sample_kinematics(p, seed)
                env = kin.to_primitives()

                # Tier 1: MHV (1-,2-,3+,4+,5+,6+)
                mhv_cf = eval_tier1_mhv(kin)
                mhv_bcfw = eval_bcfw_general(
                    kin.lambdas, kin.tilde_lambdas, (-1, -1, 1, 1, 1, 1), p
                )
                mhv_base = evaluate_slp(baseline["submissions"]["tier1_mhv_single"], env, p)[0]
                mhv_chal = evaluate_slp(challenger["submissions"]["tier1_mhv_single"], env, p)[0]
                self.assertEqual(mhv_cf, mhv_bcfw)
                self.assertEqual(mhv_cf, mhv_base)
                self.assertEqual(mhv_cf, mhv_chal)

                # Tier 2: NMHV {1,2,3}
                nmhv123_cf = eval_nmhv_123(kin)
                nmhv123_bcfw = eval_bcfw_general(
                    kin.lambdas, kin.tilde_lambdas, (-1, -1, -1, 1, 1, 1), p
                )
                nmhv123_base = evaluate_slp(baseline["submissions"]["tier2_nmhv_split"], env, p)[0]
                nmhv123_chal = evaluate_slp(challenger["submissions"]["tier2_nmhv_split"], env, p)[0]
                self.assertEqual(nmhv123_cf, nmhv123_bcfw)
                self.assertEqual(nmhv123_cf, nmhv123_base)
                self.assertEqual(nmhv123_cf, nmhv123_chal)

                # Tier 3: NMHV {1,2,3}, {1,2,4}, {1,2,5}
                t3_cf = (nmhv123_cf, eval_nmhv_124(kin), eval_nmhv_125(kin))
                t3_bcfw = (
                    nmhv123_bcfw,
                    eval_bcfw_general(kin.lambdas, kin.tilde_lambdas, (-1, -1, 1, -1, 1, 1), p),
                    eval_bcfw_general(kin.lambdas, kin.tilde_lambdas, (-1, -1, 1, 1, -1, 1), p),
                )
                t3_base = tuple(evaluate_slp(baseline["submissions"]["tier3_nmhv_all_sectors"], env, p))
                t3_chal = tuple(evaluate_slp(challenger["submissions"]["tier3_nmhv_all_sectors"], env, p))
                self.assertEqual(t3_cf, t3_bcfw)
                self.assertEqual(t3_cf, t3_base)
                self.assertEqual(t3_cf, t3_chal)

    def test_collinear_factorization_1_parallel_2(self) -> None:
        """Verify near-collinear (1 || 2) factorization over Q on baseline and challenger SLPs."""
        def eval_slp_rational(slp: dict, env: dict[str, Fraction]) -> list[Fraction]:
            vals: list[Fraction] = []
            for node in slp["nodes"]:
                op = node["op"]
                if op == "input":
                    vals.append(env[node["name"]])
                elif op == "const":
                    vals.append(Fraction(node["value"]))
                elif op == "neg":
                    vals.append(-vals[node["args"][0]])
                elif op == "add":
                    vals.append(vals[node["args"][0]] + vals[node["args"][1]])
                elif op == "sub":
                    vals.append(vals[node["args"][0]] - vals[node["args"][1]])
                elif op == "mul":
                    vals.append(vals[node["args"][0]] * vals[node["args"][1]])
                elif op == "div":
                    vals.append(vals[node["args"][0]] / vals[node["args"][1]])
            return [vals[i] for i in slp["outputs"]]

        def br(u: tuple[Fraction, Fraction], v: tuple[Fraction, Fraction]) -> Fraction:
            return u[0] * v[1] - u[1] * v[0]

        # Build a 5-point momentum-conserving configuration (P, 3, 4, 5, 6) over Q
        lam_P = (Fraction(2), Fraction(1))
        lam_3 = (Fraction(1), Fraction(3))
        lam_4 = (Fraction(4), Fraction(1))
        lam_5 = (Fraction(1), Fraction(2))
        lam_6 = (Fraction(3), Fraction(5))
        ang56 = br(lam_5, lam_6)

        tlam_P = (Fraction(1), Fraction(2))
        tlam_3 = (Fraction(2), Fraction(1))
        tlam_4 = (Fraction(3), Fraction(4))

        lams_5pt = [lam_P, lam_3, lam_4]
        tlams_5pt_first3 = [tlam_P, tlam_3, tlam_4]
        tlam_5_0 = tuple(
            sum(br(lam_6, lams_5pt[i]) * tlams_5pt_first3[i][db] for i in range(3)) / ang56
            for db in (0, 1)
        )
        tlam_6_0 = tuple(
            -sum(br(lam_5, lams_5pt[i]) * tlams_5pt_first3[i][db] for i in range(3)) / ang56
            for db in (0, 1)
        )

        # Split P -> 1 + 2 in anti-holomorphic collinear limit [1 2] = O(eps)
        b1, b2 = Fraction(1, 3), Fraction(2, 3)
        lam_1 = (Fraction(1), Fraction(0))
        lam_2 = ((lam_P[0] - b1 * lam_1[0]) / b2, (lam_P[1] - b1 * lam_1[1]) / b2)
        t_eta = (Fraction(1), Fraction(-1))
        eps = Fraction(1, 10**8)

        tlam_1 = (b1 * tlam_P[0], b1 * tlam_P[1])
        tlam_2 = (b2 * tlam_P[0] + eps * t_eta[0], b2 * tlam_P[1] + eps * t_eta[1])
        tlam_5 = (
            tlam_5_0[0] + eps * br(lam_6, lam_2) / ang56 * t_eta[0],
            tlam_5_0[1] + eps * br(lam_6, lam_2) / ang56 * t_eta[1],
        )
        tlam_6 = (
            tlam_6_0[0] - eps * br(lam_5, lam_2) / ang56 * t_eta[0],
            tlam_6_0[1] - eps * br(lam_5, lam_2) / ang56 * t_eta[1],
        )

        lams6 = [lam_1, lam_2, lam_3, lam_4, lam_5, lam_6]
        tlams6 = [tlam_1, tlam_2, tlam_3, tlam_4, tlam_5, tlam_6]

        # Verify exact 6-point momentum conservation over Q
        for a in (0, 1):
            for db in (0, 1):
                self.assertEqual(sum(lams6[i][a] * tlams6[i][db] for i in range(6)), 0)

        env_q: dict[str, Fraction] = {}
        for i in range(1, 6):
            for j in range(i + 1, 7):
                env_q[f"ang_{i}_{j}"] = br(lams6[i - 1], lams6[j - 1])
                env_q[f"sq_{i}_{j}"] = br(tlams6[i - 1], tlams6[j - 1])

        sq12 = env_q["sq_1_2"]
        # 5-point MHV amplitude A_5(P-, 3-, 4+, 5+, 6+)
        a5_mhv = (br(lam_P, lam_3) ** 4) / (
            br(lam_P, lam_3) * br(lam_3, lam_4) * br(lam_4, lam_5) * ang56 * br(lam_6, lam_P)
        )
        expected_residue = -a5_mhv / (b1 * b2)

        baseline = json.loads((ROOT / "baselines_submission.json").read_text(encoding="utf-8"))
        challenger = json.loads((ROOT / "challenger_submission.json").read_text(encoding="utf-8"))

        for sub in (baseline, challenger):
            mhv_val = eval_slp_rational(sub["submissions"]["tier1_mhv_single"], env_q)[0]
            self.assertLess(abs(sq12 * mhv_val), Fraction(1, 10**6))

            nmhv_val = eval_slp_rational(sub["submissions"]["tier2_nmhv_split"], env_q)[0]
            self.assertLess(abs(sq12 * nmhv_val - expected_residue), Fraction(1, 10**6))

            t3_val = eval_slp_rational(sub["submissions"]["tier3_nmhv_all_sectors"], env_q)[0]
            self.assertLess(abs(sq12 * t3_val - expected_residue), Fraction(1, 10**6))

    def test_verifier_rejects_subtly_wrong_slps(self) -> None:
        challenger = json.loads((ROOT / "challenger_submission.json").read_text(encoding="utf-8"))

        # 1. Wrong sign on output
        bad_sign = copy.deepcopy(challenger["submissions"]["tier1_mhv_single"])
        bad_sign["nodes"].append({"op": "neg", "args": [bad_sign["outputs"][0]]})
        bad_sign["outputs"] = [len(bad_sign["nodes"]) - 1]
        with self.assertRaises(VerificationError):
            verify_tier("tier1_mhv_single", bad_sign, points_per_prime=4)

        # 2. Non-DAG / cyclic reference (arg >= node index)
        bad_dag = copy.deepcopy(challenger["submissions"]["tier1_mhv_single"])
        bad_dag["nodes"][0] = {"op": "neg", "args": [0]}
        with self.assertRaises(VerificationError):
            verify_tier("tier1_mhv_single", bad_dag, points_per_prime=4)

        # 3. Division by Schouten-zero denominator (<12><34> + <13><42> + <14><23> == 0)
        bad_div = {
            "nodes": [
                {"op": "input", "name": "ang_1_2"},
                {"op": "input", "name": "ang_3_4"},
                {"op": "input", "name": "ang_1_3"},
                {"op": "input", "name": "ang_2_4"},
                {"op": "input", "name": "ang_1_4"},
                {"op": "input", "name": "ang_2_3"},
                {"op": "mul", "args": [0, 1]},
                {"op": "mul", "args": [2, 3]},
                {"op": "mul", "args": [4, 5]},
                {"op": "sub", "args": [6, 7]},
                {"op": "add", "args": [9, 8]},
                {"op": "div", "args": [0, 10]},
            ],
            "outputs": [11],
        }
        with self.assertRaises(VerificationError):
            verify_tier("tier1_mhv_single", bad_div, points_per_prime=4)

        # 4. Wrong output count for tier3
        bad_outs = copy.deepcopy(challenger["submissions"]["tier3_nmhv_all_sectors"])
        bad_outs["outputs"] = bad_outs["outputs"][:2]
        with self.assertRaises(VerificationError):
            verify_tier("tier3_nmhv_all_sectors", bad_outs, points_per_prime=4)


if __name__ == "__main__":
    unittest.main()
