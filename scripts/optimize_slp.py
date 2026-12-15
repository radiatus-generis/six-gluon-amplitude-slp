"""Algebraic & Dual-Conformal R-Invariant SLP optimizer for six-gluon-amplitude-slp-v1.

Implements:
1. Peephole & constant folding / identity simplification
2. Sign canonicalization & commutative normalization
3. Multiplicative fraction cancellation (cancelling common numerator/denominator factors)
4. Denominator factoring in sums of fractions (e.g. A/(B*G) + C/(D*G) -> (A/B + C/D)/G)
5. Momentum-conservation canonicalization on 6-point spinor-helicity invariants
6. Dual-conformal R-invariant synthesis for multi-sector 6-gluon NMHV amplitudes
   (exploiting the 6-term identity (1)+(3)+(5) = (2)+(4)+(6), shared helicity-independent
   denominators D_1, D_3, D_5, shared 3-brackets, and shared Mandelstams s_{ijk})
7. Global Common Subexpression Elimination (CSE) & Dead Code Elimination (DCE)
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.check import verify_submission
from src.slp import compute_metrics

ROOT = Path(__file__).resolve().parent.parent


class OptBuilder:
    """DAG builder with built-in peephole simplification and hash-consed CSE."""

    def __init__(self) -> None:
        self.nodes: List[Dict[str, Any]] = []
        self.cse: Dict[Tuple[Any, ...], int] = {}
        self.consts: Dict[int, int] = {}

    def _emit(self, key: Tuple[Any, ...], node: Dict[str, Any]) -> int:
        if key in self.cse:
            return self.cse[key]
        idx = len(self.nodes)
        self.nodes.append(node)
        self.cse[key] = idx
        if node["op"] == "const":
            self.consts[idx] = node["value"]
        return idx

    def input(self, name: str) -> int:
        return self._emit(("input", name), {"op": "input", "name": name})

    def const(self, value: int) -> int:
        return self._emit(("const", value), {"op": "const", "value": value})

    def neg(self, a: int) -> int:
        if a in self.consts:
            return self.const(-self.consts[a])
        node = self.nodes[a]
        if node["op"] == "neg":
            return node["args"][0]
        if node["op"] == "sub":
            return self.sub(node["args"][1], node["args"][0])
        return self._emit(("neg", a), {"op": "neg", "args": [a]})

    def _strip_neg(self, a: int) -> Tuple[int, int]:
        """Return (sign, unsigned_node_idx) where sign in {1, -1}."""
        if a in self.consts and self.consts[a] < 0:
            return -1, self.const(-self.consts[a])
        if self.nodes[a]["op"] == "neg":
            return -1, self.nodes[a]["args"][0]
        return 1, a

    def add(self, a: int, b: int) -> int:
        if a in self.consts and b in self.consts:
            return self.const(self.consts[a] + self.consts[b])
        if a in self.consts and self.consts[a] == 0:
            return b
        if b in self.consts and self.consts[b] == 0:
            return a
        sa, ua = self._strip_neg(a)
        sb, ub = self._strip_neg(b)
        if ua == ub and sa != sb:
            return self.const(0)
        if sa == 1 and sb == -1:
            return self.sub(ua, ub)
        if sa == -1 and sb == 1:
            return self.sub(ub, ua)
        if sa == -1 and sb == -1:
            return self.neg(self.add(ua, ub))
        x, y = (a, b) if a <= b else (b, a)
        return self._emit(("add", x, y), {"op": "add", "args": [x, y]})

    def sub(self, a: int, b: int) -> int:
        if a in self.consts and b in self.consts:
            return self.const(self.consts[a] - self.consts[b])
        if b in self.consts and self.consts[b] == 0:
            return a
        if a in self.consts and self.consts[a] == 0:
            return self.neg(b)
        if a == b:
            return self.const(0)
        sb, ub = self._strip_neg(b)
        if sb == -1:
            return self.add(a, ub)
        sa, ua = self._strip_neg(a)
        if sa == -1:
            return self.neg(self.add(ua, b))
        return self._emit(("sub", a, b), {"op": "sub", "args": [a, b]})

    def mul(self, a: int, b: int) -> int:
        if a in self.consts and b in self.consts:
            return self.const(self.consts[a] * self.consts[b])
        if (a in self.consts and self.consts[a] == 0) or (
            b in self.consts and self.consts[b] == 0
        ):
            return self.const(0)
        if a in self.consts and self.consts[a] == 1:
            return b
        if b in self.consts and self.consts[b] == 1:
            return a
        if a in self.consts and self.consts[a] == -1:
            return self.neg(b)
        if b in self.consts and self.consts[b] == -1:
            return self.neg(a)
        sa, ua = self._strip_neg(a)
        sb, ub = self._strip_neg(b)
        sign = sa * sb
        x, y = (ua, ub) if ua <= ub else (ub, ua)
        prod = self._emit(("mul", x, y), {"op": "mul", "args": [x, y]})
        return prod if sign == 1 else self.neg(prod)

    def div(self, a: int, b: int) -> int:
        if a in self.consts and self.consts[a] == 0:
            return self.const(0)
        if b in self.consts and self.consts[b] == 1:
            return a
        if b in self.consts and self.consts[b] == -1:
            return self.neg(a)
        if a == b:
            return self.const(1)
        sa, ua = self._strip_neg(a)
        sb, ub = self._strip_neg(b)
        if ua == ub:
            return self.const(sa * sb)
        sign = sa * sb
        q = self._emit(("div", ua, ub), {"op": "div", "args": [ua, ub]})
        return q if sign == 1 else self.neg(q)


def _dce(nodes: List[Dict[str, Any]], outputs: List[int]) -> Dict[str, Any]:
    """Topological Dead Code Elimination keeping only nodes reachable from outputs."""
    used = set(outputs)
    stack = list(outputs)
    while stack:
        cur = stack.pop()
        for arg in nodes[cur].get("args", []):
            if arg not in used:
                used.add(arg)
                stack.append(arg)

    kept = sorted(used)
    old_to_new = {old: new for new, old in enumerate(kept)}
    final_nodes: List[Dict[str, Any]] = []
    for old in kept:
        n = dict(nodes[old])
        if "args" in n:
            n["args"] = [old_to_new[a] for a in n["args"]]
        final_nodes.append(n)
    final_outputs = [old_to_new[o] for o in outputs]
    return {"nodes": final_nodes, "outputs": final_outputs}


def _flatten_mul(nodes: List[Dict[str, Any]], idx: int) -> Tuple[int, List[int]]:
    node = nodes[idx]
    op = node["op"]
    if op == "neg":
        s, f = _flatten_mul(nodes, node["args"][0])
        return -s, f
    if op == "mul":
        s1, f1 = _flatten_mul(nodes, node["args"][0])
        s2, f2 = _flatten_mul(nodes, node["args"][1])
        return s1 * s2, f1 + f2
    return 1, [idx]


def _extract_fraction(
    nodes: List[Dict[str, Any]], idx: int
) -> Tuple[int, Counter[int], Counter[int]]:
    node = nodes[idx]
    op = node["op"]
    if op == "neg":
        s, num, den = _extract_fraction(nodes, node["args"][0])
        return -s, num, den
    if op == "div":
        s1, n1, d1 = _extract_fraction(nodes, node["args"][0])
        s2, n2, d2 = _extract_fraction(nodes, node["args"][1])
        num = n1 + d2
        den = d1 + n2
        common = num & den
        num -= common
        den -= common
        return s1 * s2, num, den
    if op == "mul":
        s1, n1, d1 = _extract_fraction(nodes, node["args"][0])
        s2, n2, d2 = _extract_fraction(nodes, node["args"][1])
        num = n1 + n2
        den = d1 + d2
        common = num & den
        num -= common
        den -= common
        return s1 * s2, num, den
    return 1, Counter([idx]), Counter()


def _emit_product(b: OptBuilder, factors: Counter[int]) -> int:
    if not factors:
        return b.const(1)
    reduced: List[int] = []
    for k in sorted(factors.keys()):
        cnt = factors[k]
        if cnt == 1:
            reduced.append(k)
        elif cnt == 2:
            reduced.append(b.mul(k, k))
        elif cnt == 3:
            reduced.append(b.mul(b.mul(k, k), k))
        elif cnt == 4:
            sq = b.mul(k, k)
            reduced.append(b.mul(sq, sq))
        else:
            acc = k
            for _ in range(cnt - 1):
                acc = b.mul(acc, k)
            reduced.append(acc)
    acc = reduced[0]
    for r in reduced[1:]:
        acc = b.mul(acc, r)
    return acc


def _detect_s3(nodes: List[Dict[str, Any]], idx: int) -> Optional[Tuple[int, int, int]]:
    terms: List[int] = []
    stack = [idx]
    while stack:
        cur = stack.pop()
        n = nodes[cur]
        if n["op"] == "add":
            stack.append(n["args"][0])
            stack.append(n["args"][1])
        else:
            terms.append(cur)
    if len(terms) != 3:
        return None
    pairs: List[Tuple[int, int]] = []
    for t in terms:
        s, facs = _flatten_mul(nodes, t)
        if len(facs) != 2:
            return None
        n0, n1 = nodes[facs[0]], nodes[facs[1]]
        if n0["op"] != "input" or n1["op"] != "input":
            return None
        names = sorted([n0["name"], n1["name"]])
        if not (names[0].startswith("ang_") and names[1].startswith("sq_")):
            return None
        _, a1, a2 = names[0].split("_")
        _, s1, s2 = names[1].split("_")
        if (a1, a2) != (s1, s2) or s != -1:
            return None
        pairs.append((int(a1), int(a2)))
    verts = sorted({v for pr in pairs for v in pr})
    if len(verts) != 3:
        return None
    expected = [(verts[0], verts[1]), (verts[0], verts[2]), (verts[1], verts[2])]
    if sorted(pairs) != expected:
        return None
    return (verts[0], verts[1], verts[2])


def _detect_bra_P_ket(
    nodes: List[Dict[str, Any]], idx: int
) -> Optional[Tuple[int, Tuple[int, ...], int, int]]:
    n = nodes[idx]
    if n["op"] != "add":
        return None
    t0, t1 = n["args"]
    parsed: List[Tuple[int, int, int, int]] = []
    for t in (t0, t1):
        s, facs = _flatten_mul(nodes, t)
        if len(facs) != 2:
            return None
        n0, n1 = nodes[facs[0]], nodes[facs[1]]
        if n0["op"] != "input" or n1["op"] != "input":
            return None
        if n0["name"].startswith("ang_") and n1["name"].startswith("sq_"):
            na, ns = n0["name"], n1["name"]
        elif n1["name"].startswith("ang_") and n0["name"].startswith("sq_"):
            na, ns = n1["name"], n0["name"]
        else:
            return None
        _, a1s, a2s = na.split("_")
        _, s1s, s2s = ns.split("_")
        a1, a2 = int(a1s), int(a2s)
        s1, s2 = int(s1s), int(s2s)
        common = {a1, a2} & {s1, s2}
        if len(common) != 1:
            return None
        k = next(iter(common))
        i = a2 if a1 == k else a1
        j = s2 if s1 == k else s1
        sgn = s
        if i > k:
            sgn = -sgn
        if k > j:
            sgn = -sgn
        parsed.append((sgn, i, j, k))

    if parsed[0][0] != parsed[1][0]:
        return None
    if parsed[0][1] != parsed[1][1] or parsed[0][2] != parsed[1][2]:
        return None
    return (parsed[0][0], tuple(sorted([parsed[0][3], parsed[1][3]])), parsed[0][1], parsed[0][2])


def _canonical_s3_emitter(b: OptBuilder, verts: Tuple[int, int, int]) -> int:
    comp = tuple(sorted(set(range(1, 7)) - set(verts)))
    canon = min(verts, comp)
    a, c, d = canon
    t1 = b.mul(b.input(f"ang_{a}_{c}"), b.input(f"sq_{a}_{c}"))
    t2 = b.mul(b.input(f"ang_{c}_{d}"), b.input(f"sq_{c}_{d}"))
    t3 = b.mul(b.input(f"ang_{a}_{d}"), b.input(f"sq_{a}_{d}"))
    return b.neg(b.add(b.add(t1, t2), t3))


def _canonical_bra_P_ket_emitter(
    b: OptBuilder, sgn: int, subset: Tuple[int, ...], i: int, j: int
) -> int:
    comp = tuple(sorted(set(range(1, 7)) - set(subset) - {i, j}))
    if len(comp) == 2 and comp < subset:
        use_sub = comp
        use_sgn = -sgn
    else:
        use_sub = subset
        use_sgn = sgn

    terms: List[int] = []
    for k in use_sub:
        if i < k:
            ang_ik = b.input(f"ang_{i}_{k}")
            s_a = 1
        else:
            ang_ik = b.input(f"ang_{k}_{i}")
            s_a = -1
        if k < j:
            sq_kj = b.input(f"sq_{k}_{j}")
            s_b = 1
        else:
            sq_kj = b.input(f"sq_{j}_{k}")
            s_b = -1
        prod = b.mul(ang_ik, sq_kj)
        if s_a * s_b == -1:
            prod = b.neg(prod)
        terms.append(prod)
    res = b.add(terms[0], terms[1])
    return res if use_sgn == 1 else b.neg(res)


def optimize_slp_generic(slp: Dict[str, Any]) -> Dict[str, Any]:
    """General algebraic SLP optimizer: peephole, momentum canonicalization,
    fraction cancellation, denominator factoring, CSE, and DCE.
    """
    b1 = OptBuilder()
    remap1: List[int] = []
    for node in slp["nodes"]:
        op = node["op"]
        if op == "input":
            remap1.append(b1.input(node["name"]))
        elif op == "const":
            remap1.append(b1.const(node["value"]))
        elif op == "neg":
            remap1.append(b1.neg(remap1[node["args"][0]]))
        elif op == "add":
            res = b1.add(remap1[node["args"][0]], remap1[node["args"][1]])
            s3_v = _detect_s3(b1.nodes, res)
            if s3_v is not None:
                res = _canonical_s3_emitter(b1, s3_v)
            else:
                bpk = _detect_bra_P_ket(b1.nodes, res)
                if bpk is not None:
                    res = _canonical_bra_P_ket_emitter(b1, *bpk)
            remap1.append(res)
        elif op == "sub":
            remap1.append(b1.sub(remap1[node["args"][0]], remap1[node["args"][1]]))
        elif op == "mul":
            remap1.append(b1.mul(remap1[node["args"][0]], remap1[node["args"][1]]))
        elif op == "div":
            remap1.append(b1.div(remap1[node["args"][0]], remap1[node["args"][1]]))

    outs1 = [remap1[o] for o in slp["outputs"]]

    b2 = OptBuilder()
    nodes1 = b1.nodes
    remap2: List[int] = [0] * len(nodes1)
    for idx, node in enumerate(nodes1):
        op = node["op"]
        if op == "input":
            remap2[idx] = b2.input(node["name"])
        elif op == "const":
            remap2[idx] = b2.const(node["value"])
        elif op == "neg":
            remap2[idx] = b2.neg(remap2[node["args"][0]])
        elif op in ("add", "sub"):
            a_orig, c_orig = node["args"]
            sa, na, da = _extract_fraction(nodes1, a_orig)
            sc, nc, dc = _extract_fraction(nodes1, c_orig)
            if op == "sub":
                sc = -sc
            common_den = da & dc
            if common_den and (da - common_den or dc - common_den):
                da_rem = da - common_den
                dc_rem = dc - common_den
                term_a = _emit_product(b2, Counter({remap2[k]: v for k, v in na.items()}))
                if da_rem:
                    den_a = _emit_product(b2, Counter({remap2[k]: v for k, v in da_rem.items()}))
                    term_a = b2.div(term_a, den_a)
                if sa == -1:
                    term_a = b2.neg(term_a)

                term_c = _emit_product(b2, Counter({remap2[k]: v for k, v in nc.items()}))
                if dc_rem:
                    den_c = _emit_product(b2, Counter({remap2[k]: v for k, v in dc_rem.items()}))
                    term_c = b2.div(term_c, den_c)
                if sc == -1:
                    term_c = b2.neg(term_c)

                g_node = _emit_product(b2, Counter({remap2[k]: v for k, v in common_den.items()}))
                remap2[idx] = b2.div(b2.add(term_a, term_c), g_node)
            else:
                if op == "add":
                    remap2[idx] = b2.add(remap2[a_orig], remap2[c_orig])
                else:
                    remap2[idx] = b2.sub(remap2[a_orig], remap2[c_orig])
        elif op in ("mul", "div"):
            s, num, den = _extract_fraction(nodes1, idx)
            num_r = Counter({remap2[k]: v for k, v in num.items()})
            den_r = Counter({remap2[k]: v for k, v in den.items()})
            common = num_r & den_r
            num_r -= common
            den_r -= common
            num_node = _emit_product(b2, num_r)
            if den_r:
                den_node = _emit_product(b2, den_r)
                res = b2.div(num_node, den_node)
            else:
                res = num_node
            remap2[idx] = res if s == 1 else b2.neg(res)

    outs2 = [remap2[o] for o in outs1]
    return _dce(b2.nodes, outs2)


class _SpinorHelpers:
    """Shared spinor-helicity primitive and canonical 3-bracket/Mandelstam emitters."""

    def __init__(self, builder: OptBuilder, conj: bool = False) -> None:
        self.b = builder
        self.conj = conj

    def ang(self, i: int, j: int) -> int:
        prefix = "sq" if self.conj else "ang"
        return (
            self.b.input(f"{prefix}_{i}_{j}")
            if i < j
            else self.b.neg(self.b.input(f"{prefix}_{j}_{i}"))
        )

    def sq(self, i: int, j: int) -> int:
        prefix = "ang" if self.conj else "sq"
        return (
            self.b.input(f"{prefix}_{i}_{j}")
            if i < j
            else self.b.neg(self.b.input(f"{prefix}_{j}_{i}"))
        )

    def s3(self, i: int, j: int, k: int) -> int:
        verts = tuple(sorted((i, j, k)))
        comp = tuple(sorted(set(range(1, 7)) - set(verts)))
        a, c, d = min(verts, comp)
        return self.b.neg(
            self.b.add(
                self.b.add(
                    self.b.mul(self.ang(a, c), self.sq(a, c)),
                    self.b.mul(self.ang(c, d), self.sq(c, d)),
                ),
                self.b.mul(self.ang(a, d), self.sq(a, d)),
            )
        )

    def bpk(self, i: int, sub: Tuple[int, int], j: int) -> int:
        sub_t = tuple(sorted(sub))
        comp = tuple(sorted(set(range(1, 7)) - set(sub_t) - {i, j}))
        use_sub, sgn = (comp, -1) if (len(comp) == 2 and comp < sub_t) else (sub_t, 1)
        res = self.b.add(
            self.b.mul(self.ang(i, use_sub[0]), self.sq(use_sub[0], j)),
            self.b.mul(self.ang(i, use_sub[1]), self.sq(use_sub[1], j)),
        )
        return res if sgn == 1 else self.b.neg(res)

    def pow3(self, x: int) -> int:
        return self.b.mul(self.b.mul(x, x), x)

    def pow4(self, x: int) -> int:
        x2 = self.b.mul(x, x)
        return self.b.mul(x2, x2)


def _build_tier2_2term_slp(
    perm: Tuple[int, ...], conj: bool, common_den: bool
) -> Dict[str, Any]:
    """Build SLP for a dihedral symmetry of the 2-term BCFW formula for A_6(1-,2-,3-,4+,5+,6+)."""
    b = OptBuilder()
    sh = _SpinorHelpers(b, conj=conj)
    a, bb, c, d, e, f = perm

    b_1_23_4 = sh.bpk(a, (bb, c), d)
    b_5_34_2 = sh.bpk(e, (c, d), bb)
    s234 = sh.s3(bb, c, d)
    b_3_45_6 = sh.bpk(c, (d, e), f)
    s345 = sh.s3(c, d, e)

    n1 = sh.pow3(b_1_23_4)
    n2 = sh.pow3(b_3_45_6)
    d1_rest = b.mul(
        b.mul(s234, sh.sq(bb, c)),
        b.mul(sh.sq(c, d), b.mul(sh.ang(e, f), sh.ang(f, a))),
    )
    d2_rest = b.mul(
        b.mul(s345, sh.ang(c, d)),
        b.mul(sh.ang(d, e), b.mul(sh.sq(f, a), sh.sq(a, bb))),
    )

    if common_den:
        num = b.add(b.mul(n1, d2_rest), b.mul(n2, d1_rest))
        den = b.mul(b_5_34_2, b.mul(d1_rest, d2_rest))
        out = b.div(num, den)
    else:
        out = b.div(b.add(b.div(n1, d1_rest), b.div(n2, d2_rest)), b_5_34_2)
    return _dce(b.nodes, [out])


def synthesize_r_invariant_tier2() -> Dict[str, Any]:
    """Search all 12 dihedral symmetries x parity conjugates of the 2-term BCFW /
    R-invariant (1)+(4) expression for A_6(1-,2-,3-,4+,5+,6+), comparing
    separate-fraction vs. common-denominator combining and generic optimization.
    """
    target_hels = (-1, -1, -1, 1, 1, 1)
    base = (1, 2, 3, 4, 5, 6)
    candidates: List[Dict[str, Any]] = []

    for shift in range(6):
        for refl in (False, True):
            perm = tuple(
                base[(shift - i) % 6] if refl else base[(i + shift) % 6]
                for i in range(6)
            )
            for conj in (False, True):
                sign = -1 if conj else 1
                mapped_hels = tuple(sign * target_hels[idx - 1] for idx in perm)
                if mapped_hels != target_hels:
                    continue
                for common_den in (False, True):
                    raw = _build_tier2_2term_slp(perm, conj, common_den)
                    candidates.append(raw)
                    candidates.append(optimize_slp_generic(raw))

    return min(candidates, key=_score_key)


def synthesize_r_invariant_tier3() -> Dict[str, Any]:
    """Synthesize minimal-operation SLP for tier3_nmhv_all_sectors using the
    6-point dual-conformal R-invariant basis {R_1, R_3, R_5} (via the 6-term
    identity (1)+(3)+(5) = (2)+(4)+(6), where R_5(123) == 0), shared
    helicity-independent denominators, shared 3-brackets, and inverse factoring.
    """
    b = OptBuilder()
    sh = _SpinorHelpers(b)
    ang, sq, s3, bpk, pow3, pow4 = sh.ang, sh.sq, sh.s3, sh.bpk, sh.pow3, sh.pow4

    # 3 canonical 3-brackets shared across all 3 sectors
    b_3_12_6 = bpk(3, (1, 2), 6)  # = -<3|4+5|6]
    b_5_34_2 = bpk(5, (3, 4), 2)  # = -<5|6+1|2]
    b_1_23_4 = bpk(1, (2, 3), 4)  # = -<1|5+6|4]

    # Factor out 1 / b_5_34_2 shared between D_1 and D_3
    inv_b5342 = b.div(b.const(1), b_5_34_2)

    # D_1 = d1_no_3126_5342 * b_5_34_2 * (-b_3_12_6)
    d1_core = b.mul(b.mul(s3(3, 4, 5), sq(1, 2)), b.mul(sq(1, 6), b.mul(ang(3, 4), ang(4, 5))))
    inv_d1_no_3126 = b.div(inv_b5342, d1_core)
    inv_d1 = b.div(inv_d1_no_3126, b.neg(b_3_12_6))

    # D_3 = d3_no_1234_5342 * (-b_5_34_2) * (-b_1_23_4)
    d3_core = b.mul(b.mul(s3(5, 6, 1), sq(3, 4)), b.mul(sq(3, 2), b.mul(ang(5, 6), ang(6, 1))))
    inv_d3_no_1234 = b.div(b.neg(inv_b5342), d3_core)
    inv_d3 = b.div(inv_d3_no_1234, b.neg(b_1_23_4))

    # D_5 = d5_no_12 * ang(1, 2)
    d5_no_12 = b.mul(
        b.mul(b.mul(s3(1, 2, 3), sq(5, 6)), b.mul(sq(5, 4), ang(2, 3))),
        b.mul(b_3_12_6, b_1_23_4),
    )
    inv_d5_no_12 = b.div(b.const(1), d5_no_12)

    # Sector 1: A_6(1-, 2-, 3-, 4+, 5+, 6+) = -(R_1(123) + R_3(123))
    r1_123 = b.mul(pow3(b.neg(b_3_12_6)), inv_d1_no_3126)
    r3_123 = b.mul(pow3(b.neg(b_1_23_4)), inv_d3_no_1234)
    a123 = b.neg(b.add(r1_123, r3_123))

    # Shared prefactor <1 2>^3 * inv_d5_no_12 for R_5(124) and R_5(125)
    a12_3_inv_d5 = b.mul(pow3(ang(1, 2)), inv_d5_no_12)

    # Sector 2: A_6(1-, 2-, 3+, 4-, 5+, 6+) = -(R_1(124) + R_3(124) + R_5(124))
    r1_124 = b.mul(pow4(bpk(4, (1, 2), 6)), inv_d1)
    r3_124 = b.mul(pow4(bpk(1, (5, 6), 3)), inv_d3)
    r5_124 = b.mul(pow4(sq(5, 6)), a12_3_inv_d5)
    a124 = b.neg(b.add(b.add(r1_124, r3_124), r5_124))

    # Sector 3: A_6(1-, 2-, 3+, 4+, 5-, 6+) = -(R_1(125) + R_3(125) + R_5(125))
    r1_125 = b.mul(pow4(bpk(5, (1, 2), 6)), inv_d1)
    r3_125 = b.mul(pow4(b.mul(ang(5, 1), sq(3, 4))), inv_d3)
    r5_125 = b.mul(pow4(sq(6, 4)), a12_3_inv_d5)
    a125 = b.neg(b.add(b.add(r1_125, r3_125), r5_125))

    return _dce(b.nodes, [a123, a124, a125])


def synthesize_r_invariant_tier3_even() -> Dict[str, Any]:
    """Synthesize SLP for tier3_nmhv_all_sectors using the complementary
    6-point dual-conformal R-invariant basis {R_2, R_4, R_6}.
    """
    b = OptBuilder()
    sh = _SpinorHelpers(b)
    ang, sq, s3, bpk, pow3, pow4 = sh.ang, sh.sq, sh.s3, sh.bpk, sh.pow3, sh.pow4

    b_4_23_1 = bpk(4, (2, 3), 1)
    b_6_45_3 = bpk(6, (4, 5), 3)
    b_2_61_5 = bpk(2, (6, 1), 5)

    inv_b6453 = b.div(b.const(1), b_6_45_3)
    d2_no_s3 = b.mul(
        b.mul(sq(2, 3), sq(2, 1)),
        b.mul(b.mul(ang(4, 5), ang(5, 6)), b.neg(b_4_23_1)),
    )
    inv_d2_no_s3 = b.div(inv_b6453, d2_no_s3)
    inv_d2 = b.div(inv_d2_no_s3, s3(4, 5, 6))

    d4_core = b.mul(
        b.mul(s3(6, 1, 2), sq(4, 5)),
        b.mul(sq(4, 3), b.mul(ang(6, 1), ang(1, 2))),
    )
    inv_d4 = b.div(b.neg(inv_b6453), b.mul(d4_core, b_2_61_5))

    d6_core = b.mul(
        b.mul(s3(2, 3, 4), sq(6, 1)),
        b.mul(sq(6, 5), b.mul(ang(2, 3), ang(3, 4))),
    )
    inv_d6 = b.div(b.const(1), b.mul(d6_core, b.mul(b_4_23_1, b.neg(b_2_61_5))))

    r2_123 = b.mul(pow3(s3(4, 5, 6)), inv_d2_no_s3)
    r4_123 = b.mul(pow4(bpk(3, (1, 2), 6)), inv_d4)
    r6_123 = b.mul(pow4(b.mul(ang(2, 3), sq(5, 6))), inv_d6)
    a123 = b.neg(b.add(b.add(r2_123, r4_123), r6_123))

    r2_124 = b.mul(pow4(bpk(4, (1, 2), 3)), inv_d2)
    r4_124 = b.mul(pow4(bpk(4, (1, 2), 6)), inv_d4)
    r6_124 = b.mul(pow4(b.mul(ang(2, 4), sq(5, 6))), inv_d6)
    a124 = b.neg(b.add(b.add(r2_124, r4_124), r6_124))

    r2_125 = b.mul(pow4(bpk(5, (1, 2), 3)), inv_d2)
    r4_125 = b.mul(pow4(bpk(5, (1, 2), 6)), inv_d4)
    r6_125 = b.mul(pow4(bpk(2, (1, 5), 6)), inv_d6)
    a125 = b.neg(b.add(b.add(r2_125, r4_125), r6_125))

    return _dce(b.nodes, [a123, a124, a125])


def _score_key(slp: Dict[str, Any]) -> Tuple[int, int, int]:
    m = compute_metrics(slp)
    return (m.num_mul_div, m.num_add_sub, m.circuit_depth)


def optimize_tier(tier_id: str, baseline_slp: Dict[str, Any]) -> Dict[str, Any]:
    candidates = [optimize_slp_generic(baseline_slp)]
    if tier_id == "tier2_nmhv_split":
        candidates.append(synthesize_r_invariant_tier2())
    elif tier_id == "tier3_nmhv_all_sectors":
        odd_slp = synthesize_r_invariant_tier3()
        even_slp = synthesize_r_invariant_tier3_even()
        candidates.extend([odd_slp, optimize_slp_generic(odd_slp), even_slp, optimize_slp_generic(even_slp)])
    return min(candidates, key=_score_key)


def main() -> None:
    baseline_path = ROOT / "baselines_submission.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    challenger = {
        "benchmark_id": baseline["benchmark_id"],
        "submissions": {
            tier_id: optimize_tier(tier_id, slp)
            for tier_id, slp in baseline["submissions"].items()
        },
    }

    report = verify_submission(challenger)
    challenger_path = ROOT / "challenger_submission.json"
    challenger_path.write_text(json.dumps(challenger, indent=2) + "\n", encoding="utf-8")

    print("Generated and verified challenger_submission.json:")
    for tid, res in report["tiers"].items():
        print(
            f"  {tid}: num_mul_div={res['num_mul_div']}, "
            f"num_add_sub={res['num_add_sub']}, depth={res['circuit_depth']}, "
            f"nodes={res['num_nodes']}"
        )


if __name__ == "__main__":
    main()
