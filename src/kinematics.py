"""Spinor-helicity kinematics over prime finite fields F_p."""

from __future__ import annotations

import hashlib
import random
import secrets
from fractions import Fraction
from typing import Dict, Iterable, List, Tuple

PRIMES: Tuple[int, ...] = (
    (1 << 61) - 1,      # 2305843009213693951 (Mersenne prime M61)
    (1 << 31) - 1,      # 2147483647 (Mersenne prime M31)
    (1 << 31) - 19,     # 2147483629
)

ANGLE_NAMES: Tuple[str, ...] = tuple(
    f"ang_{i}_{j}" for i in range(1, 6) for j in range(i + 1, 7)
)
SQUARE_NAMES: Tuple[str, ...] = tuple(
    f"sq_{i}_{j}" for i in range(1, 6) for j in range(i + 1, 7)
)
PRIMITIVE_NAMES: Tuple[str, ...] = ANGLE_NAMES + SQUARE_NAMES


def mod_inv(a: int, p: int) -> int:
    """Return multiplicative inverse of a modulo prime p."""
    a_mod = a % p
    if a_mod == 0:
        raise ZeroDivisionError("Zero has no modular inverse")
    return pow(a_mod, p - 2, p)


def bracket(u: Tuple[int, int], v: Tuple[int, int], p: int) -> int:
    """Compute 2-spinor antisymmetric contraction u^1 v^2 - u^2 v^1 mod p."""
    return (u[0] * v[1] - u[1] * v[0]) % p


class SpinorKinematics:
    """Massless 6-particle 4D spinor-helicity configuration over F_p."""

    def __init__(
        self,
        lambdas: List[Tuple[int, int]],
        tilde_lambdas: List[Tuple[int, int]],
        p: int,
    ) -> None:
        if len(lambdas) != 6 or len(tilde_lambdas) != 6:
            raise ValueError("Expected exactly 6 particles")
        self.p = p
        self.lambdas = [(x % p, y % p) for x, y in lambdas]
        self.tilde_lambdas = [(x % p, y % p) for x, y in tilde_lambdas]

    def ang(self, i: int, j: int) -> int:
        """Return <i j> mod p for 1-based particle indices i, j."""
        return bracket(self.lambdas[i - 1], self.lambdas[j - 1], self.p)

    def sq(self, i: int, j: int) -> int:
        """Return [i j] mod p for 1-based particle indices i, j."""
        return bracket(self.tilde_lambdas[i - 1], self.tilde_lambdas[j - 1], self.p)

    def s2(self, i: int, j: int) -> int:
        """Return Mandelstam invariant s_{ij} = <i j>[j i] = -<i j>[i j] mod p."""
        return (self.ang(i, j) * self.sq(j, i)) % self.p

    def s3(self, i: int, j: int, k: int) -> int:
        """Return 3-particle Mandelstam invariant s_{ijk} = s_{ij} + s_{jk} + s_{ik} mod p."""
        return (self.s2(i, j) + self.s2(j, k) + self.s2(i, k)) % self.p

    def bra_P_ket(self, i: int, subset: Tuple[int, ...], j: int) -> int:
        """Return <i | P_subset | j] = sum_{k in subset} <i k>[k j] mod p."""
        p = self.p
        acc = 0
        for k in subset:
            acc = (acc + self.ang(i, k) * self.sq(k, j)) % p
        return acc

    def check_momentum_conservation(self) -> bool:
        """Verify sum_{i=1}^6 lambda_i^alpha tilde_lambda_i^{dot_beta} == 0 mod p."""
        p = self.p
        for alpha in (0, 1):
            for dot_beta in (0, 1):
                total = sum(
                    self.lambdas[i][alpha] * self.tilde_lambdas[i][dot_beta]
                    for i in range(6)
                ) % p
                if total != 0:
                    return False
        return True

    def to_primitives(self) -> Dict[str, int]:
        """Return dict mapping all 30 primitive bracket names to values in F_p."""
        env: Dict[str, int] = {}
        for i in range(1, 6):
            for j in range(i + 1, 7):
                env[f"ang_{i}_{j}"] = self.ang(i, j)
                env[f"sq_{i}_{j}"] = self.sq(i, j)
        return env

    def scale_little_group(self, t_values: List[int]) -> "SpinorKinematics":
        """Apply little-group scaling lambda_i -> t_i lambda_i, tilde_lambda_i -> t_i^{-1} tilde_lambda_i."""
        p = self.p
        new_lam: List[Tuple[int, int]] = []
        new_tlam: List[Tuple[int, int]] = []
        for idx in range(6):
            t = t_values[idx] % p
            t_inv = mod_inv(t, p)
            l0, l1 = self.lambdas[idx]
            tl0, tl1 = self.tilde_lambdas[idx]
            new_lam.append(((l0 * t) % p, (l1 * t) % p))
            new_tlam.append(((tl0 * t_inv) % p, (tl1 * t_inv) % p))
        return SpinorKinematics(new_lam, new_tlam, p)

    def cyclic_shift(self, shift: int = 1) -> "SpinorKinematics":
        """Cyclically shift particle labels: new particle i gets old particle (i + shift - 1) mod 6 + 1."""
        s = shift % 6
        return SpinorKinematics(
            self.lambdas[s:] + self.lambdas[:s],
            self.tilde_lambdas[s:] + self.tilde_lambdas[:s],
            self.p,
        )

    def reverse_order(self) -> "SpinorKinematics":
        """Reverse particle ordering (1,2,3,4,5,6) -> (6,5,4,3,2,1)."""
        return SpinorKinematics(
            list(reversed(self.lambdas)),
            list(reversed(self.tilde_lambdas)),
            self.p,
        )


def sample_kinematics(p: int, seed: int) -> SpinorKinematics:
    """Deterministically sample a generic 6-point massless kinematic point over F_p.

    Samples lambda_1..lambda_6 and tilde_lambda_1..tilde_lambda_4 uniformly,
    requiring <5 6> != 0 mod p, then solves for tilde_lambda_5, tilde_lambda_6
    on the exact momentum-conservation variety.
    """
    digest = hashlib.sha256(f"six-gluon-kinematics:{p}:{seed}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest, "big"))

    while True:
        lambdas = [(rng.randrange(p), rng.randrange(p)) for _ in range(6)]
        ang56 = bracket(lambdas[4], lambdas[5], p)
        if ang56 == 0:
            continue
        tilde_1_to_4 = [(rng.randrange(p), rng.randrange(p)) for _ in range(4)]

        inv_ang56 = mod_inv(ang56, p)
        # Solve sum_{i=1}^6 lambda_i^alpha tilde_lambda_i^{dot_beta} = 0
        # tilde_lambda_5^{dot_beta} = (1 / <56>) sum_{i=1}^4 <6 i> tilde_lambda_i^{dot_beta}
        # tilde_lambda_6^{dot_beta} = -(1 / <56>) sum_{i=1}^4 <5 i> tilde_lambda_i^{dot_beta}
        tl5 = [0, 0]
        tl6 = [0, 0]
        for i in range(4):
            ang6i = bracket(lambdas[5], lambdas[i], p)
            ang5i = bracket(lambdas[4], lambdas[i], p)
            for db in (0, 1):
                tl5[db] = (tl5[db] + ang6i * tilde_1_to_4[i][db]) % p
                tl6[db] = (tl6[db] - ang5i * tilde_1_to_4[i][db]) % p

        tl5_t = ((tl5[0] * inv_ang56) % p, (tl5[1] * inv_ang56) % p)
        tl6_t = ((tl6[0] * inv_ang56) % p, (tl6[1] * inv_ang56) % p)
        kin = SpinorKinematics(lambdas, tilde_1_to_4 + [tl5_t, tl6_t], p)
        return kin


def _is_prime_64(n: int) -> bool:
    """Deterministic Miller-Rabin primality test for all 64-bit integers."""
    if n < 2:
        return False
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for b in bases:
        if n == b:
            return True
        if n % b == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in bases:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def random_61bit_prime(exclude: Iterable[int] = ()) -> int:
    """Sample a fresh cryptographic 61-bit prime using secrets (os.urandom)."""
    excluded = set(exclude)
    while True:
        candidate = secrets.randbits(61) | (1 << 60) | 1
        if candidate not in excluded and _is_prime_64(candidate):
            return candidate


def bracket_rational(
    u: Tuple[Fraction, Fraction], v: Tuple[Fraction, Fraction]
) -> Fraction:
    """Compute exact 2-spinor antisymmetric contraction u^1 v^2 - u^2 v^1 over Q."""
    return u[0] * v[1] - u[1] * v[0]


class RationalSpinorKinematics:
    """Massless 6-particle 4D spinor-helicity configuration over Q (fractions.Fraction)."""

    def __init__(
        self,
        lambdas: List[Tuple[Fraction, Fraction]],
        tilde_lambdas: List[Tuple[Fraction, Fraction]],
    ) -> None:
        if len(lambdas) != 6 or len(tilde_lambdas) != 6:
            raise ValueError("Expected exactly 6 particles")
        self.lambdas = lambdas
        self.tilde_lambdas = tilde_lambdas

    def ang(self, i: int, j: int) -> Fraction:
        return bracket_rational(self.lambdas[i - 1], self.lambdas[j - 1])

    def sq(self, i: int, j: int) -> Fraction:
        return bracket_rational(self.tilde_lambdas[i - 1], self.tilde_lambdas[j - 1])

    def s2(self, i: int, j: int) -> Fraction:
        return self.ang(i, j) * self.sq(j, i)

    def s3(self, i: int, j: int, k: int) -> Fraction:
        return self.s2(i, j) + self.s2(j, k) + self.s2(i, k)

    def bra_P_ket(self, i: int, subset: Tuple[int, ...], j: int) -> Fraction:
        acc = Fraction(0)
        for k in subset:
            acc += self.ang(i, k) * self.sq(k, j)
        return acc

    def check_momentum_conservation(self) -> bool:
        for alpha in (0, 1):
            for dot_beta in (0, 1):
                total = sum(
                    self.lambdas[i][alpha] * self.tilde_lambdas[i][dot_beta]
                    for i in range(6)
                )
                if total != 0:
                    return False
        return True

    def to_primitives(self) -> Dict[str, Fraction]:
        env: Dict[str, Fraction] = {}
        for i in range(1, 6):
            for j in range(i + 1, 7):
                env[f"ang_{i}_{j}"] = self.ang(i, j)
                env[f"sq_{i}_{j}"] = self.sq(i, j)
        return env


def sample_kinematics_rational(seed: int) -> RationalSpinorKinematics:
    """Deterministically sample a generic 6-point massless kinematic point over Q."""
    digest = hashlib.sha256(f"six-gluon-kinematics-Q:{seed}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest, "big"))

    while True:
        lambdas = [
            (Fraction(rng.randint(-50, 50)), Fraction(rng.randint(-50, 50)))
            for _ in range(6)
        ]
        ang56 = bracket_rational(lambdas[4], lambdas[5])
        if ang56 == 0:
            continue
        tilde_1_to_4 = [
            (Fraction(rng.randint(-50, 50)), Fraction(rng.randint(-50, 50)))
            for _ in range(4)
        ]
        tl5 = [Fraction(0), Fraction(0)]
        tl6 = [Fraction(0), Fraction(0)]
        for i in range(4):
            ang6i = bracket_rational(lambdas[5], lambdas[i])
            ang5i = bracket_rational(lambdas[4], lambdas[i])
            for db in (0, 1):
                tl5[db] += ang6i * tilde_1_to_4[i][db]
                tl6[db] -= ang5i * tilde_1_to_4[i][db]

        tl5_t = (tl5[0] / ang56, tl5[1] / ang56)
        tl6_t = (tl6[0] / ang56, tl6[1] / ang56)
        return RationalSpinorKinematics(lambdas, tilde_1_to_4 + [tl5_t, tl6_t])
