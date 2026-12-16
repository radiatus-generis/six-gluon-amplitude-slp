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
    eval_nmhv_135,
    eval_tier1_mhv,
)
from src.slp import MAX_CONST_ABS, evaluate_slp, evaluate_slp_rational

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
            ((-1, 1, -1, 1, -1, 1), eval_nmhv_135),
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
            # Z_3 cyclic shift by 2 preserves alternating sector {1,3,5}
            kin_c2 = kin.cyclic_shift(2)
            self.assertEqual(eval_nmhv_135(kin), eval_nmhv_135(kin_c2))

    def test_two_channel_bcfw_equivalence_spurious_pole_cancellation(self) -> None:
        """Compare independent BCFW shift channels [1,2>-shift vs [3,4>-shift vs closed-form."""
        sectors = [
            ((-1, -1, 1, 1, 1, 1), eval_tier1_mhv, (0, 1), (2, 3)),
            ((-1, -1, -1, 1, 1, 1), eval_nmhv_123, (0, 1), (2, 3)),
            ((-1, -1, 1, -1, 1, 1), eval_nmhv_124, (0, 1), (4, 5)),
            ((-1, -1, 1, 1, -1, 1), eval_nmhv_125, (0, 1), (2, 3)),
            ((-1, 1, -1, 1, -1, 1), eval_nmhv_135, (0, 1), (2, 3)),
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
        for tid in ("tier1_nmhv_135", "tier2_nmhv_123_124"):
            self.assertLess(
                rep_chal["tiers"][tid]["num_mul_div"],
                rep_base["tiers"][tid]["num_mul_div"],
            )

        # Verify exact reference challenger bounds (mul_div, total)
        t1 = rep_chal["tiers"]["tier1_nmhv_135"]
        t2 = rep_chal["tiers"]["tier2_nmhv_123_124"]
        self.assertEqual((t1["num_mul_div"], t1["num_mul_div"] + t1["num_add_sub"]), (42, 53))
        self.assertEqual((t2["num_mul_div"], t2["num_mul_div"] + t2["num_add_sub"]), (48, 62))
        self.assertEqual(
            (rep_chal["total_mul_div"], rep_chal["total_mul_div"] + rep_chal["total_add_sub"]),
            (90, 115),
        )

        # Fresh withheld-seed and multi-prime checks (prime-independent Q-SLP)
        extra_primes = (1000000007, 998244353)
        for seed in (10000, 424242):
            rep_withheld = verify_submission(
                challenger, points_per_prime=8, primes=PRIMES + extra_primes, start_seed=seed
            )
            self.assertEqual(rep_withheld["status"], "PASS")

    def test_three_way_agreement_bcfw_closed_form_and_slps(self) -> None:
        """Verify 3-way agreement: general recursive BCFW == closed-form == baseline SLP == challenger SLP."""
        baseline = json.loads((ROOT / "baselines_submission.json").read_text(encoding="utf-8"))
        challenger = json.loads((ROOT / "challenger_submission.json").read_text(encoding="utf-8"))

        for p in PRIMES:
            for seed in range(3):
                kin = sample_kinematics(p, seed)
                env = kin.to_primitives()

                # Tier 1: Alternating NMHV {1,3,5}
                nmhv135_cf = eval_nmhv_135(kin)
                nmhv135_bcfw = eval_bcfw_general(
                    kin.lambdas, kin.tilde_lambdas, (-1, 1, -1, 1, -1, 1), p
                )
                nmhv135_base = evaluate_slp(baseline["submissions"]["tier1_nmhv_135"], env, p)[0]
                nmhv135_chal = evaluate_slp(challenger["submissions"]["tier1_nmhv_135"], env, p)[0]
                self.assertEqual(nmhv135_cf, nmhv135_bcfw)
                self.assertEqual(nmhv135_cf, nmhv135_base)
                self.assertEqual(nmhv135_cf, nmhv135_chal)

                # Tier 2: Joint NMHV {1,2,3}, {1,2,4} (strictly disjoint from tier1 {1,3,5})
                t2_cf = (eval_nmhv_123(kin), eval_nmhv_124(kin))
                t2_bcfw = (
                    eval_bcfw_general(kin.lambdas, kin.tilde_lambdas, (-1, -1, -1, 1, 1, 1), p),
                    eval_bcfw_general(kin.lambdas, kin.tilde_lambdas, (-1, -1, 1, -1, 1, 1), p),
                )
                t2_base = tuple(evaluate_slp(baseline["submissions"]["tier2_nmhv_123_124"], env, p))
                t2_chal = tuple(evaluate_slp(challenger["submissions"]["tier2_nmhv_123_124"], env, p))
                self.assertEqual(t2_cf, t2_bcfw)
                self.assertEqual(t2_cf, t2_base)
                self.assertEqual(t2_cf, t2_chal)

    def test_collinear_factorization_1_parallel_2(self) -> None:
        """Verify near-collinear (1 || 2) factorization over Q on baseline and challenger SLPs."""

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

        t1_base = evaluate_slp_rational(baseline["submissions"]["tier1_nmhv_135"], env_q)
        t1_chal = evaluate_slp_rational(challenger["submissions"]["tier1_nmhv_135"], env_q)
        self.assertEqual(t1_base, t1_chal)

        t2_base = evaluate_slp_rational(baseline["submissions"]["tier2_nmhv_123_124"], env_q)
        t2_chal = evaluate_slp_rational(challenger["submissions"]["tier2_nmhv_123_124"], env_q)
        self.assertEqual(t2_base, t2_chal)
        self.assertLess(abs(sq12 * t2_chal[0] - expected_residue), Fraction(1, 10**6))

    def test_verifier_rejects_subtly_wrong_slps(self) -> None:
        challenger = json.loads((ROOT / "challenger_submission.json").read_text(encoding="utf-8"))

        # 1. Wrong sign on output
        bad_sign = copy.deepcopy(challenger["submissions"]["tier1_nmhv_135"])
        bad_sign["nodes"].append({"op": "neg", "args": [bad_sign["outputs"][0]]})
        bad_sign["outputs"] = [len(bad_sign["nodes"]) - 1]
        with self.assertRaises(VerificationError):
            verify_tier("tier1_nmhv_135", bad_sign, points_per_prime=4)

        # 2. Non-DAG / cyclic reference (arg >= node index)
        bad_dag = copy.deepcopy(challenger["submissions"]["tier1_nmhv_135"])
        bad_dag["nodes"][0] = {"op": "neg", "args": [0]}
        with self.assertRaises(VerificationError):
            verify_tier("tier1_nmhv_135", bad_dag, points_per_prime=4)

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
            verify_tier("tier1_nmhv_135", bad_div, points_per_prime=4)

        # 4. Wrong output count for tier2
        bad_outs = copy.deepcopy(challenger["submissions"]["tier2_nmhv_123_124"])
        bad_outs["outputs"] = bad_outs["outputs"][:1]
        with self.assertRaises(VerificationError):
            verify_tier("tier2_nmhv_123_124", bad_outs, points_per_prime=4)

        # 5. Constant exceeding MAX_CONST_ABS (|c| <= 1_000_000)
        bad_const = copy.deepcopy(challenger["submissions"]["tier1_nmhv_135"])
        c_idx = len(bad_const["nodes"])
        bad_const["nodes"].append({"op": "const", "value": MAX_CONST_ABS + 1})
        out_idx = bad_const["outputs"][0]
        bad_const["nodes"].append({"op": "add", "args": [out_idx, c_idx]})
        bad_const["outputs"] = [c_idx + 1]
        with self.assertRaises(VerificationError):
            verify_tier("tier1_nmhv_135", bad_const, points_per_prime=2)

    def test_verifier_rejects_crt_crafted_non_q_slp(self) -> None:
        """A CRT-crafted SLP tuned to the 3 hardcoded PRIMES (with |c| <= 10^6) must be rejected."""
        challenger = json.loads((ROOT / "challenger_submission.json").read_text(encoding="utf-8"))
        crt_slp = copy.deepcopy(challenger["submissions"]["tier1_nmhv_135"])
        nodes = crt_slp["nodes"]
        orig_out = crt_slp["outputs"][0]

        def add_node(node: dict) -> int:
            nodes.append(node)
            return len(nodes) - 1

        # Construct p1 * p2 * p3 using only constants <= 524288 <= MAX_CONST_ABS:
        # p1 = 2^61 - 1 = 524288^3 * 16 - 1
        c524288 = add_node({"op": "const", "value": 524288})
        c16 = add_node({"op": "const", "value": 16})
        c1 = add_node({"op": "const", "value": 1})
        p1_a = add_node({"op": "mul", "args": [c524288, c524288]})
        p1_b = add_node({"op": "mul", "args": [p1_a, c524288]})
        p1_c = add_node({"op": "mul", "args": [p1_b, c16]})
        p1 = add_node({"op": "sub", "args": [p1_c, c1]})

        # p2 = 2^31 - 1 = 65536 * 32768 - 1, p3 = 2^31 - 19 = 65536 * 32768 - 19
        c65536 = add_node({"op": "const", "value": 65536})
        c32768 = add_node({"op": "const", "value": 32768})
        c19 = add_node({"op": "const", "value": 19})
        pow2_31 = add_node({"op": "mul", "args": [c65536, c32768]})
        p2 = add_node({"op": "sub", "args": [pow2_31, c1]})
        p3 = add_node({"op": "sub", "args": [pow2_31, c19]})

        p12 = add_node({"op": "mul", "args": [p1, p2]})
        p123 = add_node({"op": "mul", "args": [p12, p3]})
        new_out = add_node({"op": "add", "args": [orig_out, p123]})
        crt_slp["outputs"] = [new_out]

        # Passes if restricted strictly to the 3 hardcoded PRIMES with no Q check
        rep_hardcoded_only = verify_tier(
            "tier1_nmhv_135", crt_slp, points_per_prime=4, primes=PRIMES, rational_points=0
        )
        self.assertEqual(rep_hardcoded_only["status"], "PASS")

        # Rejected by default verify_tier (fresh random 61-bit primes + exact Q evaluation)
        with self.assertRaises(VerificationError):
            verify_tier("tier1_nmhv_135", crt_slp, points_per_prime=4)

        # Also rejected by exact Q evaluation alone even if primes=PRIMES is passed
        with self.assertRaises(VerificationError):
            verify_tier("tier1_nmhv_135", crt_slp, points_per_prime=4, primes=PRIMES)


if __name__ == "__main__":
    unittest.main()
