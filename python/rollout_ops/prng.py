"""Bit-exact Mulberry32 PRNG shared between Python CLI and TypeScript browser engine."""

from __future__ import annotations

import math


def _imul32(a: int, b: int) -> int:
    return ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) & 0xFFFFFFFF


class SeededRng:
    """Deterministic Mulberry32 generator matching src/engine/prng.ts bit-for-bit."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF

    def next(self) -> float:
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        t = _imul32(self.state ^ (self.state >> 15), 1 | self.state)
        t = (((t + _imul32(t ^ (t >> 7), 61 | t)) & 0xFFFFFFFF) ^ t) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    def uniform(self, low: float, high: float) -> float:
        return low + (high - low) * self.next()

    def rand_int(self, low: int, high_exclusive: int) -> int:
        if high_exclusive <= low:
            return low
        return low + int(math.floor(self.next() * (high_exclusive - low)))

    def normal(self, mean: float = 0.0, std: float = 1.0) -> float:
        u1 = max(self.next(), 1e-12)
        u2 = self.next()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mean + std * z
