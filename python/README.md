# multishoot for Python

Time steps with their exact derivative, closed orbits and growth rates in double-double, backed by the Rust crate
[multishoot](https://github.com/nmoinvaz/multishoot).

A system y' = f(y) is given as Python functions: `rhs(y)` returns f and `jacobian(y)` its derivative. y is a float64
array of shape `(2, n)`, the hi and the lo parts of n double-double numbers of about 32 digits.

```python
import multishoot as msh
import numpy as np


# the circle r = 1, which every solution of r' = r (1 - r^2), theta' = 1 approaches
def rhs(y):
    x, v = y[0]
    s = 1 - x * x - v * v
    return np.array([x * s - v, v * s + x])


def jacobian(y):
    x, v = y[0]
    s = 1 - x * x - v * v
    return np.array([[s - 2 * x * x, -2 * x * v - 1], [1 - 2 * x * v, s - 2 * v * v]])


orbit = msh.closed_orbit(rhs, jacobian, [[1.2, 0.0], [0.1, 0.9], [-1.0, 0.1], [0.0, -1.1]], 6.0)
print(orbit.converged, orbit.time[0])  # True 6.283185307...
growth = orbit.multipliers(2)
print([m.rate[0] for m in growth.values])  # 0 along the orbit, and -2 across it
```

These functions compute in float64, so the answer has its 16 digits. For all 32, return arrays of shape `(2, n)` and
`(2, n, n)`, for instance with the arithmetic of the package
[multidouble](https://github.com/nmoinvaz/multidouble/tree/main/python).

Install it from a clone with `pip install ./python`, which needs a Rust toolchain.

- `evolve(rhs, y0, t, *, jacobian=None, rtol=1e-12, atol=1e-14, stable=5.0, ...)`: the solution after the time t, by
  steps of order 8 chosen by their error. The result has `end`, `steps` and the steps `refused`. With a Jacobian the
  steps are also kept within the method's stability, which a stiff system needs before its steps are linearized.
- `linearize(rhs, jacobian, y0, t, steps)`: the end of given steps, and its exact derivatives by the start and by the
  time.
- `closed_orbit(rhs, jacobian, starts, time, *, closing="same", ...)`: an orbit that returns to itself and its unknown
  period, by multiple shooting from guesses at the starts of equal pieces. `closing="negative"` is for one that returns
  as -y, with `time` half the period. `converged`, `at_floor`, `correction` and `step_error` say how well it is solved.
  A period counts as found only when starts on both sides of it return to it.
- `orbit.multipliers(count)`: the factors by which small disturbances grow once around the orbit, the largest first, each
  with its `rate`, its `residual` and whether it has `settled`.
- `orbit.time_drift(count=3)`: how far the time can move while the residual stays small, along each of the equations'
  weakest directions and at `most`. The residual left times `most` bounds the time's error, often by far.
- `spectrum(f, parity="full")`, `resample(f, points, parity="full")`: a periodic field's Fourier coefficients, and its
  values on another grid. `"odd"` and `"even"` are for fields with such harmonics only, held on half the grid.

An exception raised in a function ends the run and is raised again from the call. Complex, masked, object and long double
arrays are refused, since float64 would drop part of them without a word.

The boundary-value engine of the Rust crate carries its equations as Taylor series through compiled code, so it has no
part in this package.
