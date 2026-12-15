"""Deterministic verifier for six-gluon-amplitude-slp-v1 submissions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.kinematics import PRIMES, sample_kinematics
from src.oracle import ORACLE_BY_TIER
from src.slp import SLPValidationError, compute_metrics, evaluate_slp, validate_slp

BENCHMARK_ID = "six-gluon-amplitude-slp-v1"
EXPECTED_OUTPUTS: Dict[str, int] = {
    "tier1_mhv_single": 1,
    "tier2_nmhv_split": 1,
    "tier3_nmhv_all_sectors": 3,
}
DEFAULT_POINTS_PER_PRIME = 64


class VerificationError(Exception):
    """Raised when a submission fails structural, division-safety, or oracle checks."""


def verify_tier(
    tier_id: str,
    slp: Dict[str, Any],
    points_per_prime: int = DEFAULT_POINTS_PER_PRIME,
    primes: Tuple[int, ...] = PRIMES,
) -> Dict[str, Any]:
    """Verify a single tier's SLP against the exact F_p oracle and return metrics."""
    if tier_id not in ORACLE_BY_TIER:
        raise VerificationError(f"Unknown tier_id: {tier_id!r}")

    expected_n_out = EXPECTED_OUTPUTS[tier_id]
    try:
        validate_slp(slp, expected_num_outputs=expected_n_out)
    except SLPValidationError as exc:
        raise VerificationError(f"[{tier_id}] Structural validation failed: {exc}") from exc

    oracle_fn = ORACLE_BY_TIER[tier_id]
    checked_points = 0

    for p in primes:
        valid_for_p = 0
        seed = 0
        while valid_for_p < points_per_prime:
            kin = sample_kinematics(p, seed)
            seed += 1
            try:
                expected = oracle_fn(kin)
            except ZeroDivisionError:
                # Discard singular kinematic points where physical denominators vanish
                continue

            valid_for_p += 1
            env = kin.to_primitives()
            try:
                actual = evaluate_slp(slp, env, p)
            except ZeroDivisionError as exc:
                raise VerificationError(
                    f"[{tier_id}] Division by zero in SLP at prime={p}, seed={seed - 1}"
                ) from exc

            if actual != expected:
                raise VerificationError(
                    f"[{tier_id}] Oracle mismatch at prime={p}, seed={seed - 1}: "
                    f"expected {expected}, got {actual}"
                )
            checked_points += 1

    metrics = compute_metrics(slp)
    return {
        "tier_id": tier_id,
        "status": "PASS",
        "checked_points": checked_points,
        **metrics.to_dict(),
    }


def verify_submission(
    submission: Dict[str, Any],
    points_per_prime: int = DEFAULT_POINTS_PER_PRIME,
    primes: Tuple[int, ...] = PRIMES,
) -> Dict[str, Any]:
    """Verify all tiers in a submission dictionary."""
    if not isinstance(submission, dict):
        raise VerificationError("Submission must be a JSON object")
    if submission.get("benchmark_id") != BENCHMARK_ID:
        raise VerificationError(
            f"Expected benchmark_id={BENCHMARK_ID!r}, got {submission.get('benchmark_id')!r}"
        )
    subs = submission.get("submissions")
    if not isinstance(subs, dict):
        raise VerificationError("Submission must contain 'submissions' object")

    missing = [t for t in EXPECTED_OUTPUTS if t not in subs]
    if missing:
        raise VerificationError(f"Missing tiers in submission: {missing}")

    results: Dict[str, Any] = {}
    total_mul_div = 0
    total_add_sub = 0
    for tier_id in EXPECTED_OUTPUTS:
        res = verify_tier(tier_id, subs[tier_id], points_per_prime=points_per_prime, primes=primes)
        results[tier_id] = res
        total_mul_div += res["num_mul_div"]
        total_add_sub += res["num_add_sub"]

    return {
        "benchmark_id": BENCHMARK_ID,
        "status": "PASS",
        "total_mul_div": total_mul_div,
        "total_add_sub": total_add_sub,
        "tiers": results,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a six-gluon-amplitude-slp-v1 submission.")
    parser.add_argument("submission_path", type=Path, help="Path to submission JSON file")
    parser.add_argument(
        "--points",
        type=int,
        default=DEFAULT_POINTS_PER_PRIME,
        help=f"Valid F_p points per prime (default: {DEFAULT_POINTS_PER_PRIME})",
    )
    args = parser.parse_args(argv)

    try:
        data = json.loads(args.submission_path.read_text(encoding="utf-8"))
        report = verify_submission(data, points_per_prime=args.points)
    except (OSError, json.JSONDecodeError, VerificationError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    print(f"PASS ({report['benchmark_id']}) - total_mul_div={report['total_mul_div']}, total_add_sub={report['total_add_sub']}")
    for tier_id, res in report["tiers"].items():
        print(
            f"  {tier_id}: mul_div={res['num_mul_div']}, "
            f"add_sub={res['num_add_sub']}, depth={res['circuit_depth']}, "
            f"nodes={res['num_nodes']}, points={res['checked_points']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
