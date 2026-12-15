"""Unit and integration tests for six-gluon-amplitude-slp-v1."""

from __future__ import annotations

import copy
import json
import unittest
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
