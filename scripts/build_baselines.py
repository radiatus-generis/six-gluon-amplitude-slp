"""Generate baselines_submission.json and instances.json for six-gluon-amplitude-slp-v1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from src.check import BENCHMARK_ID, verify_submission
from src.kinematics import PRIMITIVE_NAMES, PRIMES

ROOT = Path(__file__).resolve().parent.parent


class SLPBuilder:
    """Imperative builder for straight-line programs (no automatic CSE, for textbook baselines)."""

    def __init__(self) -> None:
        self.nodes: List[Dict[str, Any]] = []

    def input(self, name: str) -> int:
        idx = len(self.nodes)
        self.nodes.append({"op": "input", "name": name})
        return idx

    def const(self, value: int) -> int:
        idx = len(self.nodes)
        self.nodes.append({"op": "const", "value": value})
        return idx

    def neg(self, a: int) -> int:
        idx = len(self.nodes)
        self.nodes.append({"op": "neg", "args": [a]})
        return idx

    def add(self, a: int, b: int) -> int:
        idx = len(self.nodes)
        self.nodes.append({"op": "add", "args": [a, b]})
        return idx

    def sub(self, a: int, b: int) -> int:
        idx = len(self.nodes)
        self.nodes.append({"op": "sub", "args": [a, b]})
        return idx

    def mul(self, a: int, b: int) -> int:
        idx = len(self.nodes)
        self.nodes.append({"op": "mul", "args": [a, b]})
        return idx

    def div(self, a: int, b: int) -> int:
        idx = len(self.nodes)
        self.nodes.append({"op": "div", "args": [a, b]})
        return idx

    def ang(self, i: int, j: int) -> int:
        assert i != j
        if i < j:
            return self.input(f"ang_{i}_{j}")
        return self.neg(self.input(f"ang_{j}_{i}"))

    def sq(self, i: int, j: int) -> int:
        assert i != j
        if i < j:
            return self.input(f"sq_{i}_{j}")
        return self.neg(self.input(f"sq_{j}_{i}"))

    def s2(self, i: int, j: int) -> int:
        # s_{ij} = <i j> [j i]
        return self.mul(self.ang(i, j), self.sq(j, i))

    def s3(self, i: int, j: int, k: int) -> int:
        return self.add(self.add(self.s2(i, j), self.s2(j, k)), self.s2(i, k))

    def bra_P_ket(self, i: int, subset: Sequence[int], j: int) -> int:
        terms = [self.mul(self.ang(i, k), self.sq(k, j)) for k in subset]
        acc = terms[0]
        for t in terms[1:]:
            acc = self.add(acc, t)
        return acc

    def pow_int(self, a: int, exp: int) -> int:
        assert exp >= 1
        if exp == 1:
            return a
        if exp == 2:
            return self.mul(a, a)
        if exp == 3:
            return self.mul(self.mul(a, a), a)
        if exp == 4:
            sq = self.mul(a, a)
            return self.mul(sq, sq)
        acc = a
        for _ in range(exp - 1):
            acc = self.mul(acc, a)
        return acc

    def prod(self, factors: Sequence[int]) -> int:
        acc = factors[0]
        for f in factors[1:]:
            acc = self.mul(acc, f)
        return acc

    def build(self, outputs: Sequence[int]) -> Dict[str, Any]:
        return {"nodes": self.nodes, "outputs": list(outputs)}


def build_mhv_single(b: SLPBuilder) -> int:
    """Textbook Parke-Taylor A_6(1-, 2-, 3+, 4+, 5+, 6+)."""
    num = b.pow_int(b.ang(1, 2), 4)
    den = b.prod(
        [
            b.ang(1, 2),
            b.ang(2, 3),
            b.ang(3, 4),
            b.ang(4, 5),
            b.ang(5, 6),
            b.ang(6, 1),
        ]
    )
    return b.div(num, den)


def build_nmhv_123(b: SLPBuilder) -> int:
    """Textbook 2-term BCFW for A_6(1-, 2-, 3-, 4+, 5+, 6+)."""
    t1_num = b.pow_int(b.bra_P_ket(1, (2, 3), 4), 3)
    t1_den = b.prod(
        [
            b.s3(2, 3, 4),
            b.sq(2, 3),
            b.sq(3, 4),
            b.ang(5, 6),
            b.ang(6, 1),
            b.bra_P_ket(5, (3, 4), 2),
        ]
    )
    t1 = b.div(t1_num, t1_den)

    t2_num = b.pow_int(b.bra_P_ket(3, (4, 5), 6), 3)
    t2_den = b.prod(
        [
            b.s3(3, 4, 5),
            b.ang(3, 4),
            b.ang(4, 5),
            b.sq(6, 1),
            b.sq(1, 2),
            b.bra_P_ket(5, (3, 4), 2),
        ]
    )
    t2 = b.div(t2_num, t2_den)
    return b.add(t1, t2)


def build_nmhv_124_permuted(b: SLPBuilder, perm: Tuple[int, ...]) -> int:
    """Textbook 3-term BCFW for A_6(1-, 2-, 3+, 4-, 5+, 6+) under 1-based perm."""
    def p(i: int) -> int:
        return perm[i - 1]

    def bra_P_ket_p(i: int, subset: Tuple[int, ...], j: int) -> int:
        return b.bra_P_ket(p(i), tuple(p(k) for k in subset), p(j))

    t1_num = b.pow_int(bra_P_ket_p(4, (1, 2), 6), 4)
    t1_den = b.prod(
        [
            b.s3(p(3), p(4), p(5)),
            b.sq(p(1), p(2)),
            b.sq(p(1), p(6)),
            b.ang(p(3), p(4)),
            b.ang(p(4), p(5)),
            bra_P_ket_p(3, (1, 2), 6),
            bra_P_ket_p(5, (3, 4), 2),
        ]
    )
    t1 = b.div(t1_num, t1_den)

    t2_num = b.mul(b.pow_int(b.ang(p(1), p(2)), 3), b.pow_int(b.sq(p(5), p(6)), 3))
    t2_den = b.prod(
        [
            b.s3(p(1), p(2), p(3)),
            b.ang(p(2), p(3)),
            b.sq(p(4), p(5)),
            bra_P_ket_p(3, (1, 2), 6),
            bra_P_ket_p(1, (2, 3), 4),
        ]
    )
    t2 = b.div(t2_num, t2_den)

    t3_num = b.pow_int(bra_P_ket_p(1, (5, 6), 3), 4)
    t3_den = b.prod(
        [
            b.s3(p(5), p(6), p(1)),
            b.ang(p(1), p(6)),
            b.ang(p(5), p(6)),
            b.sq(p(2), p(3)),
            b.sq(p(3), p(4)),
            bra_P_ket_p(1, (2, 3), 4),
            bra_P_ket_p(5, (3, 4), 2),
        ]
    )
    t3 = b.div(t3_num, t3_den)

    return b.sub(b.add(t1, t2), t3)


def build_nmhv_135(b: SLPBuilder) -> int:
    """Textbook Z_3-symmetric 3-term BCFW for A_6(1-, 2+, 3-, 4+, 5-, 6+)."""
    t1_num = b.mul(b.pow_int(b.ang(1, 3), 4), b.pow_int(b.sq(4, 6), 4))
    t1_den = b.prod(
        [
            b.s3(1, 2, 3),
            b.ang(1, 2),
            b.ang(2, 3),
            b.sq(4, 5),
            b.sq(5, 6),
            b.bra_P_ket(1, (2, 3), 4),
            b.bra_P_ket(3, (1, 2), 6),
        ]
    )
    t1 = b.div(t1_num, t1_den)

    t2_num = b.mul(b.pow_int(b.ang(3, 5), 4), b.pow_int(b.sq(6, 2), 4))
    t2_den = b.prod(
        [
            b.s3(3, 4, 5),
            b.ang(3, 4),
            b.ang(4, 5),
            b.sq(6, 1),
            b.sq(1, 2),
            b.bra_P_ket(3, (4, 5), 6),
            b.bra_P_ket(5, (3, 4), 2),
        ]
    )
    t2 = b.div(t2_num, t2_den)

    t3_num = b.mul(b.pow_int(b.ang(5, 1), 4), b.pow_int(b.sq(2, 4), 4))
    t3_den = b.prod(
        [
            b.s3(5, 6, 1),
            b.ang(5, 6),
            b.ang(6, 1),
            b.sq(2, 3),
            b.sq(3, 4),
            b.bra_P_ket(5, (6, 1), 2),
            b.bra_P_ket(1, (5, 6), 4),
        ]
    )
    t3 = b.div(t3_num, t3_den)

    return b.add(b.add(t1, t2), t3)


def build_baselines() -> Dict[str, Any]:
    b1 = SLPBuilder()
    out1 = build_nmhv_135(b1)

    b2 = SLPBuilder()
    out2_123 = build_nmhv_123(b2)
    out2_124 = build_nmhv_124_permuted(b2, (1, 2, 3, 4, 5, 6))
    out2_135 = build_nmhv_135(b2)

    return {
        "benchmark_id": BENCHMARK_ID,
        "submissions": {
            "tier1_nmhv_135": b1.build([out1]),
            "tier2_nmhv_all_sectors": b2.build([out2_123, out2_124, out2_135]),
        },
    }


def main() -> None:
    baseline_sub = build_baselines()
    report = verify_submission(baseline_sub)

    baseline_path = ROOT / "baselines_submission.json"
    baseline_path.write_text(json.dumps(baseline_sub, indent=2) + "\n", encoding="utf-8")

    instances_data = {
        "benchmark_id": BENCHMARK_ID,
        "description": (
            "Minimal-Operation Prime-Independent Q-SLP Evaluation of Six-Gluon "
            "Tree-Level NMHV Scattering Amplitudes in 4D Spinor-Helicity Variables "
            "(integer constants, generically nonzero intermediate denominators, verified mod primes p)."
        ),
        "primes": list(PRIMES),
        "points_per_prime": 64,
        "primitive_inputs": list(PRIMITIVE_NAMES),
        "tiers": [
            {
                "tier_id": "tier1_nmhv_135",
                "title": "Alternating Six-Gluon NMHV Amplitude {1,3,5} (Z_3-Symmetric 3-Term Cancellation)",
                "helicities": [[-1, 1, -1, 1, -1, 1]],
                "num_outputs": 1,
                "baseline_metrics": {
                    "num_mul_div": report["tiers"]["tier1_nmhv_135"]["num_mul_div"],
                    "num_add_sub": report["tiers"]["tier1_nmhv_135"]["num_add_sub"],
                    "circuit_depth": report["tiers"]["tier1_nmhv_135"]["circuit_depth"],
                },
            },
            {
                "tier_id": "tier2_nmhv_all_sectors",
                "title": (
                    "Joint Evaluation of All Three Dihedral-Inequivalent Six-Gluon NMHV Sectors "
                    "({1,2,3}, {1,2,4}, {1,3,5})"
                ),
                "helicities": [
                    [-1, -1, -1, 1, 1, 1],
                    [-1, -1, 1, -1, 1, 1],
                    [-1, 1, -1, 1, -1, 1],
                ],
                "num_outputs": 3,
                "baseline_metrics": {
                    "num_mul_div": report["tiers"]["tier2_nmhv_all_sectors"]["num_mul_div"],
                    "num_add_sub": report["tiers"]["tier2_nmhv_all_sectors"]["num_add_sub"],
                    "circuit_depth": report["tiers"]["tier2_nmhv_all_sectors"]["circuit_depth"],
                },
            },
        ],
    }

    instances_path = ROOT / "instances.json"
    instances_path.write_text(json.dumps(instances_data, indent=2) + "\n", encoding="utf-8")

    print("Generated baselines_submission.json and instances.json")
    for tid, res in report["tiers"].items():
        print(
            f"  {tid}: num_mul_div={res['num_mul_div']}, "
            f"num_add_sub={res['num_add_sub']}, depth={res['circuit_depth']}"
        )


if __name__ == "__main__":
    main()
