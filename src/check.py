"""Deterministic verifier for six-gluon-amplitude-slp-v1 submissions.

Checks DAG acyclicity, opcode/operand bounds, integer constant magnitude bounds
(|c| <= 1_000_000), finite-field division safety, exact finite-field agreement
against the F_p oracle across the 3 deterministic reference primes plus fresh
randomized 61-bit primes (via secrets/os.urandom), and exact rational evaluation
over Q (fractions.Fraction) on the 6-particle momentum-conservation variety.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.kinematics import (
    PRIMES,
    random_61bit_prime,
    sample_kinematics,
    sample_kinematics_rational,
)
from src.oracle import ORACLE_BY_TIER, ORACLE_RATIONAL_BY_TIER
from src.slp import (
    SLPValidationError,
    compute_metrics,
    evaluate_slp,
    evaluate_slp_rational,
    validate_slp,
)

BENCHMARK_ID = "six-gluon-amplitude-slp-v1"
EXPECTED_OUTPUTS: Dict[str, int] = {
    "tier1_nmhv_135": 1,
    "tier2_nmhv_123_124": 2,
}
DEFAULT_POINTS_PER_PRIME = 64
DEFAULT_RANDOM_PRIMES = 2
DEFAULT_RATIONAL_POINTS = 8


class VerificationError(Exception):
    """Raised when a submission fails structural, division-safety, or oracle checks."""


def _resolve_primes(
    primes: Tuple[int, ...] | None, random_primes: int
) -> Tuple[int, ...]:
    if primes is not None:
        return primes
    chosen = list(PRIMES)
    for _ in range(random_primes):
        chosen.append(random_61bit_prime(exclude=chosen))
    return tuple(chosen)


def verify_tier(
    tier_id: str,
    slp: Dict[str, Any],
    points_per_prime: int = DEFAULT_POINTS_PER_PRIME,
    primes: Tuple[int, ...] | None = None,
    start_seed: int = 0,
    random_primes: int = DEFAULT_RANDOM_PRIMES,
    rational_points: int = DEFAULT_RATIONAL_POINTS,
) -> Dict[str, Any]:
    """Verify a single tier's SLP against F_p and exact Q oracles and return metrics."""
    if tier_id not in ORACLE_BY_TIER:
        raise VerificationError(f"Unknown tier_id: {tier_id!r}")

    expected_n_out = EXPECTED_OUTPUTS[tier_id]
    try:
        validate_slp(slp, expected_num_outputs=expected_n_out)
    except SLPValidationError as exc:
        raise VerificationError(f"[{tier_id}] Structural validation failed: {exc}") from exc

    active_primes = _resolve_primes(primes, random_primes)
    oracle_fn = ORACLE_BY_TIER[tier_id]
    checked_points = 0

    for p in active_primes:
        valid_for_p = 0
        seed = start_seed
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

    # Exact Q (fractions.Fraction) evaluation to close prime-independence / CRT loopholes
    oracle_q_fn = ORACLE_RATIONAL_BY_TIER[tier_id]
    checked_rational_points = 0
    q_seed = start_seed
    while checked_rational_points < rational_points:
        kin_q = sample_kinematics_rational(q_seed)
        q_seed += 1
        try:
            expected_q = oracle_q_fn(kin_q)
        except ZeroDivisionError:
            continue

        env_q = kin_q.to_primitives()
        try:
            actual_q = evaluate_slp_rational(slp, env_q)
        except ZeroDivisionError as exc:
            raise VerificationError(
                f"[{tier_id}] Division by zero in Q-SLP at seed={q_seed - 1}"
            ) from exc

        if actual_q != expected_q:
            raise VerificationError(
                f"[{tier_id}] Exact Q oracle mismatch at seed={q_seed - 1}: "
                f"expected {expected_q}, got {actual_q}"
            )
        checked_rational_points += 1

    metrics = compute_metrics(slp)
    return {
        "tier_id": tier_id,
        "status": "PASS",
        "checked_points": checked_points,
        "checked_rational_points": checked_rational_points,
        "num_primes": len(active_primes),
        **metrics.to_dict(),
    }


def verify_submission(
    submission: Dict[str, Any],
    points_per_prime: int = DEFAULT_POINTS_PER_PRIME,
    primes: Tuple[int, ...] | None = None,
    start_seed: int = 0,
    random_primes: int = DEFAULT_RANDOM_PRIMES,
    rational_points: int = DEFAULT_RATIONAL_POINTS,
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

    active_primes = _resolve_primes(primes, random_primes)
    results: Dict[str, Any] = {}
    total_mul_div = 0
    total_add_sub = 0
    for tier_id in EXPECTED_OUTPUTS:
        res = verify_tier(
            tier_id,
            subs[tier_id],
            points_per_prime=points_per_prime,
            primes=active_primes,
            start_seed=start_seed,
            random_primes=0,
            rational_points=rational_points,
        )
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
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Starting kinematic seed (default: 0; use a non-zero seed for fresh withheld-seed checks)",
    )
    parser.add_argument(
        "--primes",
        type=str,
        default=None,
        help="Optional comma-separated list of primes to verify modulo (default: 3 built-in primes + 2 fresh random 61-bit primes)",
    )
    parser.add_argument(
        "--random-primes",
        type=int,
        default=DEFAULT_RANDOM_PRIMES,
        help=f"Number of fresh random 61-bit primes when --primes is omitted (default: {DEFAULT_RANDOM_PRIMES})",
    )
    parser.add_argument(
        "--rational-points",
        type=int,
        default=DEFAULT_RATIONAL_POINTS,
        help=f"Exact Q (fractions.Fraction) points to verify (default: {DEFAULT_RATIONAL_POINTS})",
    )
    args = parser.parse_args(argv)

    primes = (
        tuple(int(p.strip()) for p in args.primes.split(",") if p.strip())
        if args.primes
        else None
    )

    try:
        data = json.loads(args.submission_path.read_text(encoding="utf-8"))
        report = verify_submission(
            data,
            points_per_prime=args.points,
            primes=primes,
            start_seed=args.seed,
            random_primes=args.random_primes,
            rational_points=args.rational_points,
        )
    except (OSError, json.JSONDecodeError, VerificationError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    print(
        f"PASS ({report['benchmark_id']}) - total_mul_div={report['total_mul_div']}, "
        f"total_add_sub={report['total_add_sub']}"
    )
    for tier_id, res in report["tiers"].items():
        print(
            f"  {tier_id}: mul_div={res['num_mul_div']}, "
            f"add_sub={res['num_add_sub']}, depth={res['circuit_depth']}, "
            f"nodes={res['num_nodes']}, points={res['checked_points']}, "
            f"q_points={res['checked_rational_points']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
