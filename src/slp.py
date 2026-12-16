"""Straight-Line Program (SLP) representation, validation, evaluation, and cost metrics."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Tuple

from src.kinematics import PRIMITIVE_NAMES, mod_inv

VALID_OPS = frozenset({"input", "const", "neg", "add", "sub", "mul", "div"})
PRIMITIVE_SET = frozenset(PRIMITIVE_NAMES)
MAX_CONST_ABS = 10**6


class SLPValidationError(ValueError):
    """Raised when an SLP violates structural, DAG, or opcode constraints."""


@dataclass(frozen=True)
class SLPMetrics:
    """Deterministic cost metrics for an SLP."""

    num_mul_div: int
    num_add_sub: int
    circuit_depth: int
    num_nodes: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "num_mul_div": self.num_mul_div,
            "num_add_sub": self.num_add_sub,
            "circuit_depth": self.circuit_depth,
            "num_nodes": self.num_nodes,
        }


def validate_slp(slp: Dict[str, Any], expected_num_outputs: int | None = None) -> None:
    """Validate SLP structure, DAG acyclicity (strict topological order), and operand bounds."""
    if not isinstance(slp, dict):
        raise SLPValidationError("SLP must be a JSON object")
    if "nodes" not in slp or "outputs" not in slp:
        raise SLPValidationError("SLP must contain 'nodes' and 'outputs'")

    nodes = slp["nodes"]
    outputs = slp["outputs"]
    if not isinstance(nodes, list) or len(nodes) == 0:
        raise SLPValidationError("'nodes' must be a non-empty list")
    if not isinstance(outputs, list) or len(outputs) == 0:
        raise SLPValidationError("'outputs' must be a non-empty list")
    if expected_num_outputs is not None and len(outputs) != expected_num_outputs:
        raise SLPValidationError(
            f"Expected {expected_num_outputs} outputs, got {len(outputs)}"
        )

    n = len(nodes)
    for idx, node in enumerate(nodes):
        if not isinstance(node, dict) or "op" not in node:
            raise SLPValidationError(f"Node {idx} must be an object with 'op'")
        op = node["op"]
        if op not in VALID_OPS:
            raise SLPValidationError(f"Node {idx} has invalid op {op!r}")

        if op == "input":
            name = node.get("name")
            if name not in PRIMITIVE_SET:
                raise SLPValidationError(
                    f"Node {idx} input name {name!r} is not a valid primitive"
                )
        elif op == "const":
            val = node.get("value")
            if isinstance(val, bool) or not isinstance(val, int):
                raise SLPValidationError(
                    f"Node {idx} const value must be an int, got {type(val).__name__}"
                )
            if abs(val) > MAX_CONST_ABS:
                raise SLPValidationError(
                    f"Node {idx} const value {val} exceeds |c| <= {MAX_CONST_ABS}"
                )
        elif op == "neg":
            args = node.get("args")
            if not isinstance(args, list) or len(args) != 1:
                raise SLPValidationError(f"Node {idx} 'neg' requires 1 arg")
            a = args[0]
            if isinstance(a, bool) or not isinstance(a, int) or not (0 <= a < idx):
                raise SLPValidationError(
                    f"Node {idx} 'neg' arg {a!r} out of DAG bounds [0, {idx})"
                )
        else:
            # add, sub, mul, div
            args = node.get("args")
            if not isinstance(args, list) or len(args) != 2:
                raise SLPValidationError(f"Node {idx} '{op}' requires 2 args")
            for a in args:
                if isinstance(a, bool) or not isinstance(a, int) or not (0 <= a < idx):
                    raise SLPValidationError(
                        f"Node {idx} '{op}' arg {a!r} out of DAG bounds [0, {idx})"
                    )

    for out_pos, out_idx in enumerate(outputs):
        if (
            isinstance(out_idx, bool)
            or not isinstance(out_idx, int)
            or not (0 <= out_idx < n)
        ):
            raise SLPValidationError(
                f"Output {out_pos} index {out_idx!r} out of bounds [0, {n})"
            )


def compute_metrics(slp: Dict[str, Any]) -> SLPMetrics:
    """Compute exact deterministic cost metrics for a validated SLP."""
    validate_slp(slp)
    nodes = slp["nodes"]
    outputs = slp["outputs"]

    const_vals: Dict[int, int] = {}
    depths: List[int] = [0] * len(nodes)
    num_mul_div = 0
    num_add_sub = 0

    for idx, node in enumerate(nodes):
        op = node["op"]
        if op == "input":
            depths[idx] = 0
        elif op == "const":
            const_vals[idx] = node["value"]
            depths[idx] = 0
        elif op == "neg":
            depths[idx] = depths[node["args"][0]] + 1
        elif op in ("add", "sub"):
            a, b = node["args"]
            depths[idx] = max(depths[a], depths[b]) + 1
            num_add_sub += 1
        elif op == "mul":
            a, b = node["args"]
            depths[idx] = max(depths[a], depths[b]) + 1
            trivial = (
                (a in const_vals and const_vals[a] in (-1, 0, 1))
                or (b in const_vals and const_vals[b] in (-1, 0, 1))
            )
            if not trivial:
                num_mul_div += 1
        elif op == "div":
            a, b = node["args"]
            depths[idx] = max(depths[a], depths[b]) + 1
            trivial = b in const_vals and const_vals[b] in (-1, 1)
            if not trivial:
                num_mul_div += 1

    circuit_depth = max(depths[out_idx] for out_idx in outputs)
    return SLPMetrics(
        num_mul_div=num_mul_div,
        num_add_sub=num_add_sub,
        circuit_depth=circuit_depth,
        num_nodes=len(nodes),
    )


def evaluate_slp(slp: Dict[str, Any], env: Dict[str, int], p: int) -> Tuple[int, ...]:
    """Evaluate a validated SLP over F_p given primitive bracket values in env."""
    nodes = slp["nodes"]
    vals: List[int] = [0] * len(nodes)
    for idx, node in enumerate(nodes):
        op = node["op"]
        if op == "input":
            vals[idx] = env[node["name"]] % p
        elif op == "const":
            vals[idx] = node["value"] % p
        elif op == "neg":
            vals[idx] = (-vals[node["args"][0]]) % p
        elif op == "add":
            a, b = node["args"]
            vals[idx] = (vals[a] + vals[b]) % p
        elif op == "sub":
            a, b = node["args"]
            vals[idx] = (vals[a] - vals[b]) % p
        elif op == "mul":
            a, b = node["args"]
            vals[idx] = (vals[a] * vals[b]) % p
        elif op == "div":
            a, b = node["args"]
            vals[idx] = (vals[a] * mod_inv(vals[b], p)) % p
    return tuple(vals[out_idx] for out_idx in slp["outputs"])


def evaluate_slp_rational(
    slp: Dict[str, Any], env: Dict[str, Fraction]
) -> Tuple[Fraction, ...]:
    """Evaluate a validated SLP over Q (exact fractions.Fraction) given primitive bracket values."""
    nodes = slp["nodes"]
    vals: List[Fraction] = [Fraction(0)] * len(nodes)
    for idx, node in enumerate(nodes):
        op = node["op"]
        if op == "input":
            vals[idx] = env[node["name"]]
        elif op == "const":
            vals[idx] = Fraction(node["value"])
        elif op == "neg":
            vals[idx] = -vals[node["args"][0]]
        elif op == "add":
            a, b = node["args"]
            vals[idx] = vals[a] + vals[b]
        elif op == "sub":
            a, b = node["args"]
            vals[idx] = vals[a] - vals[b]
        elif op == "mul":
            a, b = node["args"]
            vals[idx] = vals[a] * vals[b]
        elif op == "div":
            a, b = node["args"]
            if vals[b] == 0:
                raise ZeroDivisionError("Division by zero in Q-SLP evaluation")
            vals[idx] = vals[a] / vals[b]
    return tuple(vals[out_idx] for out_idx in slp["outputs"])
