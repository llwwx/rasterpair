"""2D affine transforms in (a, b, c, d, e, f) order: X = a*i + b*j + c, Y = d*i + e*j + f."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Affine:
    a: float
    b: float
    c: float
    d: float
    e: float
    f: float

    @classmethod
    def identity(cls) -> Affine:
        return cls(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

    @classmethod
    def translation(cls, tx: float, ty: float) -> Affine:
        return cls(1.0, 0.0, tx, 0.0, 1.0, ty)

    @classmethod
    def from_gdal(cls, gt: tuple[float, ...]) -> Affine:
        c, a, b, f, d, e = gt
        return cls(a, b, c, d, e, f)

    def to_gdal(self) -> tuple[float, ...]:
        return (self.c, self.a, self.b, self.f, self.d, self.e)

    def as_tuple(self) -> tuple[float, ...]:
        return (self.a, self.b, self.c, self.d, self.e, self.f)

    def apply(self, i: float, j: float) -> tuple[float, float]:
        return (self.a * i + self.b * j + self.c, self.d * i + self.e * j + self.f)

    def __mul__(self, other: Affine) -> Affine:
        """Composition: (self * other)(p) == self(other(p))."""
        a, b, c, d, e, f = self.as_tuple()
        A, B, C, D, E, F = other.as_tuple()
        return Affine(
            a * A + b * D,
            a * B + b * E,
            a * C + b * F + c,
            d * A + e * D,
            d * B + e * E,
            d * C + e * F + f,
        )

    @property
    def determinant(self) -> float:
        return self.a * self.e - self.b * self.d

    def inverse(self) -> Affine:
        det = self.determinant
        if det == 0 or not math.isfinite(det):
            raise ZeroDivisionError("singular affine transform")
        ia = self.e / det
        ib = -self.b / det
        id_ = -self.d / det
        ie = self.a / det
        return Affine(ia, ib, -(ia * self.c + ib * self.f), id_, ie, -(id_ * self.c + ie * self.f))

    def is_close(self, other: Affine, tol: float = 1e-9) -> bool:
        return all(abs(x - y) <= tol * max(1.0, abs(x), abs(y)) for x, y in zip(self.as_tuple(), other.as_tuple()))

    @property
    def pixel_size(self) -> tuple[float, float]:
        return (math.hypot(self.a, self.d), math.hypot(self.b, self.e))
