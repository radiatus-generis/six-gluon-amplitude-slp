"""Exact F_p reference evaluators (oracles) for 6-gluon tree-level amplitudes.

Conventions:
- <i j> = lambda_i^1 lambda_j^2 - lambda_i^2 lambda_j^1
- [i j] = tilde_lambda_i^1 tilde_lambda_j^2 - tilde_lambda_i^2 tilde_lambda_j^1
- s_{ij} = <i j> [j i] = -<i j> [i j]
- MHV (n >= 3, two negative helicities at 1-based positions i, j):
    A_n = <i j>^4 / (<1 2> <2 3> ... <n 1>)
- Anti-MHV (n = 3, two positive helicities at 1-based positions i, j):
    A_3 = -[i j]^3 / ([j k] [k i])  where k is the negative-helicity leg.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Callable, Dict, List, Sequence, Tuple

from src.kinematics import (
    RationalSpinorKinematics,
    SpinorKinematics,
    bracket,
    mod_inv,
)

Helicity = int  # +1 or -1


def eval_mhv_parke_taylor(kin: SpinorKinematics, neg_legs: Tuple[int, int]) -> int:
    """Evaluate 6-gluon MHV amplitude A_6 with negative helicities at 1-based neg_legs."""
    p = kin.p
    i, j = neg_legs
    num = pow(kin.ang(i, j), 4, p)
    den = 1
    for k in range(1, 7):
        nxt = 1 if k == 6 else k + 1
        den = (den * kin.ang(k, nxt)) % p
    return (num * mod_inv(den, p)) % p


def eval_tier1_mhv(kin: SpinorKinematics) -> int:
    """Evaluate A_6(1-, 2-, 3+, 4+, 5+, 6+)."""
    return eval_mhv_parke_taylor(kin, (1, 2))


def _eval_3pt(
    lams: List[Tuple[int, int]],
    tlams: List[Tuple[int, int]],
    hels: Tuple[Helicity, ...],
    p: int,
) -> int:
    """Evaluate 3-point gluon amplitude."""
    neg = [idx for idx, h in enumerate(hels) if h == -1]
    pos = [idx for idx, h in enumerate(hels) if h == 1]
    if len(neg) == 2 and len(pos) == 1:
        i, j = neg[0], neg[1]
        a12 = bracket(lams[0], lams[1], p)
        a23 = bracket(lams[1], lams[2], p)
        a31 = bracket(lams[2], lams[0], p)
        den = (a12 * a23 * a31) % p
        if den == 0:
            return 0
        num = pow(bracket(lams[i], lams[j], p), 4, p)
        return (num * mod_inv(den, p)) % p
    if len(pos) == 2 and len(neg) == 1:
        i, j = pos[0], pos[1]
        s12 = bracket(tlams[0], tlams[1], p)
        s23 = bracket(tlams[1], tlams[2], p)
        s31 = bracket(tlams[2], tlams[0], p)
        den = (s12 * s23 * s31) % p
        if den == 0:
            return 0
        num = (-pow(bracket(tlams[i], tlams[j], p), 4, p)) % p
        return (num * mod_inv(den, p)) % p
    return 0


def _det_momentum(
    lams: List[Tuple[int, int]],
    tlams: List[Tuple[int, int]],
    p: int,
) -> int:
    """Return det(P) = -P^2 = sum_{i<j} <i j>[i j] mod p."""
    acc = 0
    m = len(lams)
    for i in range(m):
        for j in range(i + 1, m):
            acc = (acc + bracket(lams[i], lams[j], p) * bracket(tlams[i], tlams[j], p)) % p
    return acc


def _s_invariant(
    lams: List[Tuple[int, int]],
    tlams: List[Tuple[int, int]],
    p: int,
) -> int:
    """Return P^2 = -det(P) = sum_{i<j} <i j>[j i] mod p."""
    return (-_det_momentum(lams, tlams, p)) % p


def eval_bcfw_general(
    lams: List[Tuple[int, int]],
    tlams: List[Tuple[int, int]],
    hels: Tuple[Helicity, ...],
    p: int,
    shift_pair: Tuple[int, int] | None = None,
) -> int:
    """Evaluate color-ordered n-point gluon tree amplitude via general BCFW recursion.

    Uses [a, b>-shift (0-based indices a, b):
        tilde_lambda_a(z) = tilde_lambda_a - z * tilde_lambda_b
        lambda_b(z) = lambda_b + z * lambda_a
    Valid when (h_a, h_b) != (+1, -1) (i.e. (-,+), (-,-), or (+,+)).
    """
    n = len(hels)
    neg_count = sum(1 for h in hels if h == -1)
    pos_count = n - neg_count
    if neg_count <= 1 or pos_count <= 1:
        if n == 3 and (neg_count == 2 or pos_count == 2):
            return _eval_3pt(lams, tlams, hels, p)
        return 0
    if n == 3:
        return _eval_3pt(lams, tlams, hels, p)
    if neg_count == 2:
        # MHV shortcut
        neg = [idx for idx, h in enumerate(hels) if h == -1]
        num = pow(bracket(lams[neg[0]], lams[neg[1]], p), 4, p)
        den = 1
        for k in range(n):
            nxt = (k + 1) % n
            den = (den * bracket(lams[k], lams[nxt], p)) % p
        return (num * mod_inv(den, p)) % p
    if pos_count == 2:
        # Anti-MHV shortcut: (-1)^n * [i j]^4 / ([1 2] [2 3] ... [n 1])
        pos = [idx for idx, h in enumerate(hels) if h == 1]
        sign = 1 if n % 2 == 0 else -1
        num = (sign * pow(bracket(tlams[pos[0]], tlams[pos[1]], p), 4, p)) % p
        den = 1
        for k in range(n):
            nxt = (k + 1) % n
            den = (den * bracket(tlams[k], tlams[nxt], p)) % p
        return (num * mod_inv(den, p)) % p

    # Choose a valid adjacent shift pair [a, b> if not provided: (h_a, h_b) != (+1, -1)
    if shift_pair is None:
        for a in range(n):
            b = (a + 1) % n
            if not (hels[a] == 1 and hels[b] == -1):
                shift_pair = (a, b)
                break
        if shift_pair is None:
            raise ValueError("No valid adjacent BCFW shift pair found")

    a, b = shift_pair
    if hels[a] == 1 and hels[b] == -1:
        raise ValueError(f"Invalid [+, -> BCFW shift for legs ({a}, {b})")

    # Rotate cyclic ordering so that a = 0 and b is at some index b_rot > 0
    lams_r = lams[a:] + lams[:a]
    tlams_r = tlams[a:] + tlams[:a]
    hels_r = hels[a:] + hels[:a]
    b_rot = (b - a) % n

    # Partition into contiguous cyclic intervals L (containing 0, not b_rot) and R (containing b_rot, not 0).
    # L = r[start:] + r[:end+1], R = r[end+1:start] with 0 <= end < b_rot < start <= n
    total = 0
    for end in range(0, b_rot):
        for start in range(b_rot + 1, n + 1):
            len_L = (n - start) + (end + 1)
            len_R = start - (end + 1)
            if len_L < 2 or len_R < 2:
                continue
            lams_L = lams_r[start:] + lams_r[: end + 1]
            tlams_L = tlams_r[start:] + tlams_r[: end + 1]
            hels_L = hels_r[start:] + hels_r[: end + 1]
            lams_R = lams_r[end + 1 : start]
            tlams_R = tlams_r[end + 1 : start]
            hels_R = hels_r[end + 1 : start]

            b_in_R = b_rot - (end + 1)
            a_in_L = n - start  # index of leg 0 inside L

            s_L = _s_invariant(lams_L, tlams_L, p)
            # <a | P_L | b] = sum_{k in L} <a k> [k b]
            bra_P_ket = 0
            for k in range(len_L):
                bra_P_ket = (
                    bra_P_ket
                    + bracket(lams_L[a_in_L], lams_L[k], p)
                    * bracket(tlams_L[k], tlams_R[b_in_R], p)
                ) % p

            if bra_P_ket == 0:
                continue

            z = (s_L * mod_inv(bra_P_ket, p)) % p

            # Shifted spinors: tilde_lambda_a(z) = tilde_lambda_a - z * tilde_lambda_b
            #                  lambda_b(z) = lambda_b + z * lambda_a
            ta_z = (
                (tlams_L[a_in_L][0] - z * tlams_R[b_in_R][0]) % p,
                (tlams_L[a_in_L][1] - z * tlams_R[b_in_R][1]) % p,
            )
            lb_z = (
                (lams_R[b_in_R][0] + z * lams_L[a_in_L][0]) % p,
                (lams_R[b_in_R][1] + z * lams_L[a_in_L][1]) % p,
            )

            # Internal momentum P_L(z): |P> = P_L | b], |P] = <a | P_L / <a | P_L | b]
            lam_P_0 = 0
            lam_P_1 = 0
            for k in range(len_L):
                kb = bracket(tlams_L[k], tlams_R[b_in_R], p)
                lam_P_0 = (lam_P_0 + lams_L[k][0] * kb) % p
                lam_P_1 = (lam_P_1 + lams_L[k][1] * kb) % p
            lam_P = (lam_P_0, lam_P_1)

            inv_den = mod_inv(bra_P_ket, p)
            tlam_P_0 = 0
            tlam_P_1 = 0
            for k in range(len_L):
                ak = bracket(lams_L[a_in_L], lams_L[k], p)
                tlam_P_0 = (tlam_P_0 + ak * tlams_L[k][0]) % p
                tlam_P_1 = (tlam_P_1 + ak * tlams_L[k][1]) % p
            tlam_P = ((tlam_P_0 * inv_den) % p, (tlam_P_1 * inv_den) % p)

            # Analytic continuation for -P: |-P> = -|P>, |-P] = |P]
            lam_negP = ((-lam_P[0]) % p, (-lam_P[1]) % p)
            tlam_negP = tlam_P

            lams_L_shift = list(lams_L)
            tlams_L_shift = list(tlams_L)
            tlams_L_shift[a_in_L] = ta_z

            lams_R_shift = list(lams_R)
            lams_R_shift[b_in_R] = lb_z
            tlams_R_shift = list(tlams_R)

            inv_sL = mod_inv(s_L, p)
            for h_P in (-1, 1):
                amp_L = eval_bcfw_general(
                    lams_L_shift + [lam_P],
                    tlams_L_shift + [tlam_P],
                    hels_L + (h_P,),
                    p,
                )
                if amp_L == 0:
                    continue
                amp_R = eval_bcfw_general(
                    [lam_negP] + lams_R_shift,
                    [tlam_negP] + tlams_R_shift,
                    (-h_P,) + hels_R,
                    p,
                )
                if amp_R == 0:
                    continue
                total = (total + amp_L * inv_sL * amp_R) % p

    return total


def eval_amplitude_bcfw(
    kin: SpinorKinematics,
    helicities: Tuple[Helicity, ...],
    shift_pair: Tuple[int, int] | None = None,
) -> int:
    """Evaluate 6-gluon amplitude for arbitrary helicity tuple via BCFW recursion."""
    return eval_bcfw_general(kin.lambdas, kin.tilde_lambdas, helicities, kin.p, shift_pair)


def eval_tier2_nmhv_split(kin: SpinorKinematics) -> int:
    """Evaluate A_6(1-, 2-, 3-, 4+, 5+, 6+) using the closed-form 2-term BCFW formula."""
    return eval_nmhv_123(kin)


def eval_nmhv_123(kin: SpinorKinematics) -> int:
    """Closed-form 2-term BCFW formula for A_6(1-, 2-, 3-, 4+, 5+, 6+) ([3,4>-shift)."""
    p = kin.p
    ang, sq = kin.ang, kin.sq

    b_1_23_4 = kin.bra_P_ket(1, (2, 3), 4)
    b_5_34_2 = kin.bra_P_ket(5, (3, 4), 2)
    s234 = kin.s3(2, 3, 4)
    t1_den = (s234 * sq(2, 3) * sq(3, 4) * ang(5, 6) * ang(6, 1) * b_5_34_2) % p
    t1 = (pow(b_1_23_4, 3, p) * mod_inv(t1_den, p)) % p

    b_3_45_6 = kin.bra_P_ket(3, (4, 5), 6)
    s345 = kin.s3(3, 4, 5)
    t2_den = (s345 * ang(3, 4) * ang(4, 5) * sq(6, 1) * sq(1, 2) * b_5_34_2) % p
    t2 = (pow(b_3_45_6, 3, p) * mod_inv(t2_den, p)) % p

    return (t1 + t2) % p


def eval_nmhv_124(kin: SpinorKinematics) -> int:
    """Closed-form 3-term BCFW formula for A_6(1-, 2-, 3+, 4-, 5+, 6+) ([1,6>-shift)."""
    p = kin.p
    ang, sq = kin.ang, kin.sq

    b_4_12_6 = kin.bra_P_ket(4, (1, 2), 6)
    b_3_12_6 = kin.bra_P_ket(3, (1, 2), 6)
    b_5_34_2 = kin.bra_P_ket(5, (3, 4), 2)
    s345 = kin.s3(3, 4, 5)
    t1_den = (s345 * sq(1, 2) * sq(1, 6) * ang(3, 4) * ang(4, 5) * b_3_12_6 * b_5_34_2) % p
    t1 = (pow(b_4_12_6, 4, p) * mod_inv(t1_den, p)) % p

    b_1_23_4 = kin.bra_P_ket(1, (2, 3), 4)
    s123 = kin.s3(1, 2, 3)
    t2_den = (s123 * ang(2, 3) * sq(4, 5) * b_3_12_6 * b_1_23_4) % p
    t2 = (pow(ang(1, 2), 3, p) * pow(sq(5, 6), 3, p) * mod_inv(t2_den, p)) % p

    b_1_56_3 = kin.bra_P_ket(1, (5, 6), 3)
    s561 = kin.s3(5, 6, 1)
    t3_den = (s561 * ang(1, 6) * ang(5, 6) * sq(2, 3) * sq(3, 4) * b_1_23_4 * b_5_34_2) % p
    t3 = (pow(b_1_56_3, 4, p) * mod_inv(t3_den, p)) % p

    return (t1 + t2 - t3) % p


def eval_nmhv_125(kin: SpinorKinematics) -> int:
    """Closed-form 3-term BCFW formula for A_6(1-, 2-, 3+, 4+, 5-, 6+) via reflection."""
    # Reflection (1,2,3,4,5,6) -> (2,1,6,5,4,3) maps (1-,2-,3+,4-,5+,6+) to (1-,2-,3+,4+,5-,6+)
    perm = (1, 0, 5, 4, 3, 2)
    kin_ref = SpinorKinematics(
        [kin.lambdas[i] for i in perm],
        [kin.tilde_lambdas[i] for i in perm],
        kin.p,
    )
    return eval_nmhv_124(kin_ref)


def eval_nmhv_135(kin: SpinorKinematics) -> int:
    """Closed-form Z_3-symmetric 3-term formula for A_6(1-, 2+, 3-, 4+, 5-, 6+)."""
    p = kin.p
    ang, sq = kin.ang, kin.sq

    b_1_23_4 = kin.bra_P_ket(1, (2, 3), 4)
    b_3_12_6 = kin.bra_P_ket(3, (1, 2), 6)
    b_3_45_6 = kin.bra_P_ket(3, (4, 5), 6)
    b_5_34_2 = kin.bra_P_ket(5, (3, 4), 2)
    b_5_61_2 = kin.bra_P_ket(5, (6, 1), 2)
    b_1_56_4 = kin.bra_P_ket(1, (5, 6), 4)

    t1_den = (kin.s3(1, 2, 3) * ang(1, 2) * ang(2, 3) * sq(4, 5) * sq(5, 6) * b_1_23_4 * b_3_12_6) % p
    t1 = (pow(ang(1, 3), 4, p) * pow(sq(4, 6), 4, p) * mod_inv(t1_den, p)) % p

    t2_den = (kin.s3(3, 4, 5) * ang(3, 4) * ang(4, 5) * sq(6, 1) * sq(1, 2) * b_3_45_6 * b_5_34_2) % p
    t2 = (pow(ang(3, 5), 4, p) * pow(sq(6, 2), 4, p) * mod_inv(t2_den, p)) % p

    t3_den = (kin.s3(5, 6, 1) * ang(5, 6) * ang(6, 1) * sq(2, 3) * sq(3, 4) * b_5_61_2 * b_1_56_4) % p
    t3 = (pow(ang(5, 1), 4, p) * pow(sq(2, 4), 4, p) * mod_inv(t3_den, p)) % p

    return (t1 + t2 + t3) % p


def eval_tier2_nmhv_123_124(kin: SpinorKinematics) -> Tuple[int, int]:
    """Evaluate the two remaining dihedral-inequivalent 6-gluon NMHV sectors ({1,2,3}, {1,2,4})."""
    return (eval_nmhv_123(kin), eval_nmhv_124(kin))


def eval_nmhv_123_rational(kin: RationalSpinorKinematics) -> Fraction:
    """Exact Q evaluator for A_6(1-, 2-, 3-, 4+, 5+, 6+) ([3,4>-shift)."""
    ang, sq = kin.ang, kin.sq
    b_1_23_4 = kin.bra_P_ket(1, (2, 3), 4)
    b_5_34_2 = kin.bra_P_ket(5, (3, 4), 2)
    t1_den = kin.s3(2, 3, 4) * sq(2, 3) * sq(3, 4) * ang(5, 6) * ang(6, 1) * b_5_34_2
    t2_den = kin.s3(3, 4, 5) * ang(3, 4) * ang(4, 5) * sq(6, 1) * sq(1, 2) * b_5_34_2
    if t1_den == 0 or t2_den == 0:
        raise ZeroDivisionError("Zero denominator in Q oracle for {1,2,3}")
    t1 = (b_1_23_4**3) / t1_den
    t2 = (kin.bra_P_ket(3, (4, 5), 6) ** 3) / t2_den
    return t1 + t2


def eval_nmhv_124_rational(kin: RationalSpinorKinematics) -> Fraction:
    """Exact Q evaluator for A_6(1-, 2-, 3+, 4-, 5+, 6+) ([1,6>-shift)."""
    ang, sq = kin.ang, kin.sq
    b_4_12_6 = kin.bra_P_ket(4, (1, 2), 6)
    b_3_12_6 = kin.bra_P_ket(3, (1, 2), 6)
    b_5_34_2 = kin.bra_P_ket(5, (3, 4), 2)
    b_1_23_4 = kin.bra_P_ket(1, (2, 3), 4)
    b_1_56_3 = kin.bra_P_ket(1, (5, 6), 3)

    t1_den = kin.s3(3, 4, 5) * sq(1, 2) * sq(1, 6) * ang(3, 4) * ang(4, 5) * b_3_12_6 * b_5_34_2
    t2_den = kin.s3(1, 2, 3) * ang(2, 3) * sq(4, 5) * b_3_12_6 * b_1_23_4
    t3_den = kin.s3(5, 6, 1) * ang(1, 6) * ang(5, 6) * sq(2, 3) * sq(3, 4) * b_1_23_4 * b_5_34_2
    if t1_den == 0 or t2_den == 0 or t3_den == 0:
        raise ZeroDivisionError("Zero denominator in Q oracle for {1,2,4}")

    t1 = (b_4_12_6**4) / t1_den
    t2 = ((ang(1, 2) ** 3) * (sq(5, 6) ** 3)) / t2_den
    t3 = (b_1_56_3**4) / t3_den
    return t1 + t2 - t3


def eval_nmhv_135_rational(kin: RationalSpinorKinematics) -> Fraction:
    """Exact Q evaluator for A_6(1-, 2+, 3-, 4+, 5-, 6+)."""
    ang, sq = kin.ang, kin.sq
    b_1_23_4 = kin.bra_P_ket(1, (2, 3), 4)
    b_3_12_6 = kin.bra_P_ket(3, (1, 2), 6)
    b_3_45_6 = kin.bra_P_ket(3, (4, 5), 6)
    b_5_34_2 = kin.bra_P_ket(5, (3, 4), 2)
    b_5_61_2 = kin.bra_P_ket(5, (6, 1), 2)
    b_1_56_4 = kin.bra_P_ket(1, (5, 6), 4)

    t1_den = kin.s3(1, 2, 3) * ang(1, 2) * ang(2, 3) * sq(4, 5) * sq(5, 6) * b_1_23_4 * b_3_12_6
    t2_den = kin.s3(3, 4, 5) * ang(3, 4) * ang(4, 5) * sq(6, 1) * sq(1, 2) * b_3_45_6 * b_5_34_2
    t3_den = kin.s3(5, 6, 1) * ang(5, 6) * ang(6, 1) * sq(2, 3) * sq(3, 4) * b_5_61_2 * b_1_56_4
    if t1_den == 0 or t2_den == 0 or t3_den == 0:
        raise ZeroDivisionError("Zero denominator in Q oracle for {1,3,5}")

    t1 = ((ang(1, 3) ** 4) * (sq(4, 6) ** 4)) / t1_den
    t2 = ((ang(3, 5) ** 4) * (sq(6, 2) ** 4)) / t2_den
    t3 = ((ang(5, 1) ** 4) * (sq(2, 4) ** 4)) / t3_den
    return t1 + t2 + t3


ORACLE_BY_TIER: Dict[str, Callable[[SpinorKinematics], Tuple[int, ...]]] = {
    "tier1_nmhv_135": lambda kin: (eval_nmhv_135(kin),),
    "tier2_nmhv_123_124": eval_tier2_nmhv_123_124,
}

ORACLE_RATIONAL_BY_TIER: Dict[
    str, Callable[[RationalSpinorKinematics], Tuple[Fraction, ...]]
] = {
    "tier1_nmhv_135": lambda kin: (eval_nmhv_135_rational(kin),),
    "tier2_nmhv_123_124": lambda kin: (
        eval_nmhv_123_rational(kin),
        eval_nmhv_124_rational(kin),
    ),
}
