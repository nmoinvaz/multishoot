"""Time steps with their exact derivative, closed orbits and growth rates in double-double, backed by the Rust crate
multishoot.

A system y' = f(y) is given as Python functions: ``rhs(y)`` returns f and ``jacobian(y)`` its derivative. y is a float64
array of shape (2, n), the hi and the lo parts of n double-double numbers of about 32 digits, and the functions return
arrays of that kind, or plain float64 ones, which limit the accuracy to theirs. The pairs of the package multidouble are
such arrays to numpy, so its results pass as they are. A single number is a float or a pair (hi, lo).

- ``evolve``: the solution after a time, by steps of order 8 chosen by their error;
- ``linearize``: the exact derivative of given steps by the start and by the time;
- ``closed_orbit``: an orbit that returns to itself, or to its negative, and its unknown period, by multiple shooting;
  the result's ``multipliers`` are the growth of small disturbances around it, and ``time_drift`` says how well the
  equations fix its time;
- ``spectrum``, ``resample``: a periodic field's Fourier coefficients, and its values on another grid.

An exception raised in a function ends the run and is raised again from the call. The boundary-value engine of the Rust
crate needs equations compiled with it, and has no part here.
"""

import numpy as np

from ._multishoot import closed_orbit, evolve, linearize, resample, spectrum

__all__ = ["closed_orbit", "evolve", "linearize", "resample", "spectrum"]


def _f64(v, name):
    """v as a contiguous float64 array for the Rust functions. A dtype that float64 cannot hold is refused, since its
    digits would be lost without a word: split such numbers into parts first."""
    if isinstance(v, np.ma.MaskedArray):
        raise TypeError(f"{name} must not have masked values")
    a = np.asarray(v)
    if a.dtype.kind not in "biuf" or (a.dtype.kind == "f" and a.dtype.itemsize > 8):
        raise TypeError(f"{name} must be float64 numbers, not {a.dtype}")
    if a.dtype.kind in "iu" and a.size and (a.max() > 2**53 or a.min() < -(2**53)):
        raise TypeError(f"{name} must not have integers beyond 2**53, which float64 rounds")
    if a.ndim == 0:
        raise TypeError(f"{name} must be an array, not a single number")
    a = np.ascontiguousarray(a, dtype=np.float64)
    return a if a.flags.aligned else a.copy()
