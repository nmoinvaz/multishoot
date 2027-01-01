"""The bindings on systems whose solutions are known. Each check has a control: the same check on a worse input fails."""

import math
import pathlib
import re
import threading

import mpmath as mp
import multidouble as md
import multishoot as msh
import numpy as np
import pytest

mp.mp.dps = 60
README = pathlib.Path(__file__).parent.parent / "README.md"


def value(x):
    """the exact sum of a pair"""
    return mp.mpf(float(x[0])) + mp.mpf(float(x[1]))


def mul(a, b):
    return np.array(md.mul(*a, *b))


def add(a, b):
    return np.array(md.add(*a, *b))


def one(x):
    return np.array([[x], [0.0]])


class Circle:
    """r' = r (1 - r^2), theta' = 1 in double-double: the orbit r = 1 has the period 2 pi and the multipliers 1 and
    exp(-4 pi)"""

    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after

    @staticmethod
    def parts(y):
        x, v = y[:, :1], y[:, 1:]
        return x, v, add(one(1.0), -add(mul(x, x), mul(v, v)))

    def rhs(self, y):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise KeyError("mine")
        x, v, s = self.parts(y)
        return np.hstack([add(mul(x, s), -v), add(mul(v, s), x)])

    def jacobian(self, y):
        x, v, s = self.parts(y)
        xv = -2 * mul(x, v)
        rows = [[add(s, -2 * mul(x, x)), add(xv, one(-1.0))], [add(xv, one(1.0)), add(s, -2 * mul(v, v))]]
        return np.array([[[rows[i][j][q, 0] for j in range(2)] for i in range(2)] for q in range(2)])


FINE = {"rtol": 1e-22, "atol": 1e-24}
ORBIT = {"rtol": 1e-18, "atol": 1e-20}


def rotation_error(rhs, **kw):
    """the distance of evolve's end from (cos 1, sin 1)"""
    p = msh.evolve(rhs, [1.0, 0.0], 1.0, **kw)
    return float(max(abs(value(p.end[:, 0]) - mp.cos(1)), abs(value(p.end[:, 1]) - mp.sin(1)))), p


def turn(y):
    return np.array([-y[:, 1], y[:, 0]]).T


def test_evolve_has_the_digits_asked_for():
    """y' = (-y2, y1) over the time 1, to 1e-20. Controls: a loose tolerance, and the same f rounded to float64, miss
    that bound."""
    e, p = rotation_error(turn, **FINE)
    assert e <= 1e-20 and p.steps[0] == 0 and p.steps[-1] == 1 and p.radius == 0
    assert p.end.shape == (2, 2)
    assert rotation_error(turn)[0] > 1e-20
    assert 1e-20 < rotation_error(lambda y: turn(y)[0], **FINE)[0] <= 1e-14
    bounded = msh.evolve(
        turn, [1.0, 0.0], (100.0, 0.0), jacobian=lambda y: np.array([[0.0, -1], [1, 0]]), rtol=1, atol=1
    )
    assert 0.9 <= bounded.radius <= 1.1 and len(bounded.steps) - 1 >= 16


def test_evolve_says_where_it_cannot_go_on():
    """y' = y^2 from 1 leaves every bound at the time 1"""
    with pytest.raises(ValueError, match="0\\.5"):
        msh.evolve(lambda y: mul(y, y), [1.0], 2.0)


def test_linearize_is_the_derivative_of_the_steps():
    """The matrix of the rotation by 1, and f at the end as the derivative by the time, to 1e-20 on evolve's steps. Control:
    eight equal steps miss both, and still have the derivative of their own end."""
    j = np.array([[0.0, -1.0], [1.0, 0.0]])
    steps = msh.evolve(turn, [1.0, 0.0], 1.0, **FINE).steps

    def miss(steps):
        end, by_start, by_time = msh.linearize(turn, lambda y: j, [1.0, 0.0], 1.0, steps)
        want = [[mp.cos(1), -mp.sin(1)], [mp.sin(1), mp.cos(1)]]
        m = max(abs(value(by_start[:, a, b]) - want[a][b]) for a in range(2) for b in range(2))
        # the system is linear, so its first column is the end itself
        assert np.allclose(by_start[0, :, 0], end[0], rtol=0, atol=1e-28)
        slope = max(abs(value(by_time[:, a]) - value(turn(end)[:, a])) for a in range(2))
        return m, slope

    fine, coarse = miss(steps), miss(8)
    assert max(fine) <= 1e-20 < min(coarse)
    for bad in (0, [0.5, 1.0], [0.0, 0.7, 0.3, 1.0], []):
        with pytest.raises(ValueError):
            msh.linearize(turn, lambda y: j, [1.0, 0.0], 1.0, bad)


@pytest.mark.parametrize("closing, time", [("same", 2 * mp.pi), ("negative", mp.pi)])
def test_closed_orbit_finds_the_period(closing, time):
    """from a start up to 20 % off, to 1e-16. Control: looser time steps miss that."""
    c = Circle()
    at = [(1.2 * math.cos(float(time) * k / 3), 0.9 * math.sin(float(time) * k / 3)) for k in range(3)]

    def run(**kw):
        return msh.closed_orbit(c.rhs, c.jacobian, at, 0.95 * float(time), closing=closing, **kw)

    o = run(**ORBIT)
    assert o.converged and not o.at_rest and abs(value(o.time) - time) <= 1e-16
    assert o.correction <= 1e-20 and o.step_error <= 2 and o.matrices >= 1 and len(o.starts) == 3

    def off_circle(o):
        return max(abs(value(s[:, 0]) ** 2 + value(s[:, 1]) ** 2 - 1) for s in o.starts)

    assert off_circle(o) <= 1e-16
    loose = run(rtol=1e-8, atol=1e-10)
    assert loose.converged and abs(value(loose.time) - time) > 1e-16 and off_circle(loose) > 1e-16


def test_multipliers_are_the_growth_around_the_orbit():
    """1 along the orbit and exp(-4 pi) across it, the rate -2 to 1e-15. Control: one turn with one of
    the two directions settles nothing."""
    c = Circle()
    o = msh.closed_orbit(c.rhs, c.jacobian, [[1.1, 0.0], [-0.9, 0.1]], 6.0, **ORBIT)
    m = o.multipliers(2)
    assert m.converged and m.neutral <= 1e-15 and [v.settled for v in m.values] == [True, True]
    assert abs(value(m.values[0].re) - 1) <= 1e-15 and abs(value(m.values[1].rate) + 2) <= 1e-15
    loose = msh.closed_orbit(c.rhs, c.jacobian, [[1.1, 0.0], [-0.9, 0.1]], 6.0, rtol=1e-8, atol=1e-10).multipliers(2)
    assert abs(value(loose.values[1].rate) + 2) > 1e-15
    short = o.multipliers(1, extra=0, turns=1)
    assert not short.converged and not short.values[0].settled and short.neutral is None


def test_time_drift_is_the_planted_one():
    """The circle at the angular speed 1 + a with a' = -e a. A residual of norm 1 moves the time by at most
    sqrt(2) / e with two pieces, to 1e-5 at e = 1e-7. Controls: it is not that of
    an e 0.1 % off, and at e = 1, below 10, other directions count as much."""

    def drift(e):
        def rhs(y):
            (x, v, a), s = y[0], 1 - y[0, 0] ** 2 - y[0, 1] ** 2
            return np.array([x * s - v * (1 + a), v * s + x * (1 + a), -e * a])

        def jacobian(y):
            (x, v, a), s = y[0], 1 - y[0, 0] ** 2 - y[0, 1] ** 2
            return np.array(
                [[s - 2 * x * x, -2 * x * v - 1 - a, -v], [1 + a - 2 * x * v, s - 2 * v * v, x], [0, 0, -e]]
            )

        return msh.closed_orbit(rhs, jacobian, [[1.0, 0, 0], [-1.0, 0, 0]], 2 * math.pi).time_drift(2)

    def planted(d, e):
        most = math.isclose(d.most, math.sqrt(2) / e, rel_tol=1e-5)
        return most and math.isclose(d.along[0], d.most, rel_tol=1e-6) and d.sigma[0] < d.sigma[1] and d.rest < 10

    d = drift(1e-7)
    assert planted(d, 1e-7) and not planted(d, 1.001e-7) and not planted(drift(1.0), 1.0)
    assert drift(1.0).most < 10


def test_exceptions_come_back_from_the_threads():
    """the caller's own exception, from the first call or from the middle of a solve on several pieces"""
    for after in (0, 40, 200):
        c = Circle(after)
        with pytest.raises(KeyError, match="mine"):
            msh.closed_orbit(c.rhs, c.jacobian, [[1.1, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], 6.0)
        assert c.calls <= after + 4


def test_a_solve_that_finds_nothing_says_so():
    """y' = -y has no closed orbit but the point at rest"""
    try:
        o = msh.closed_orbit(lambda y: -y, lambda y: -np.eye(2), [[1.0, 0.5]], 1.0)
    except ValueError:
        return
    assert not o.converged


def test_wrong_shapes_and_types_are_refused():
    c = Circle()
    with pytest.raises(ValueError, match="2 entries, not 3"):
        msh.evolve(lambda y: np.zeros(3), [1.0, 0.0], 1.0)
    with pytest.raises(ValueError, match="the Jacobian"):
        msh.closed_orbit(c.rhs, lambda y: np.eye(3), [[1.1, 0.0]], 6.0)
    with pytest.raises(TypeError, match="complex"):
        msh.evolve(lambda y: y * 1j, [1.0, 0.0], 1.0)
    with pytest.raises(TypeError, match="object"):
        msh.evolve(turn, [mp.mpf(1), mp.mpf(0)], 1.0)
    with pytest.raises(ValueError):
        msh.closed_orbit(c.rhs, c.jacobian, [], 6.0)
    with pytest.raises(ValueError, match="closing"):
        msh.closed_orbit(c.rhs, c.jacobian, [[1.0, 0.0]], 6.0, closing="other")


def test_empty_systems_and_lost_digits_are_refused():
    """an empty system, and integers that float64 would round. Control: 2^53 itself is taken."""
    empty = np.zeros((2, 0))
    with pytest.raises(ValueError, match="no unknowns"):
        msh.linearize(lambda y: y, lambda y: np.zeros((0, 0)), empty, 1.0, 1)
    with pytest.raises(ValueError, match="no unknowns"):
        msh.evolve(lambda y: y, empty, 1.0, jacobian=lambda y: np.zeros((0, 0)))
    with pytest.raises(ValueError, match="no unknowns"):
        msh.closed_orbit(lambda y: y, lambda y: np.zeros((0, 0)), [empty], 1.0)
    with pytest.raises(TypeError, match="2\\*\\*53"):
        msh.evolve(lambda y: 0 * y, [2**53 + 1], 1.0)
    assert msh.evolve(lambda y: 0 * y, [2**53], 1.0).end[0, 0] == 2.0**53


def test_runs_at_the_same_time_keep_their_own_exceptions():
    """Four threads ask one orbit for its multipliers, and the function fails once: one call raises, and the other three
    get the answer of a call alone."""
    c, left = Circle(), [None]

    def rhs(y):
        if left[0] is not None:
            left[0] -= 1
            if left[0] == 0:
                raise KeyError("mine")
        return c.rhs(y)

    o = msh.closed_orbit(rhs, c.jacobian, [[1.1, 0.0]], 6.0)
    alone = o.multipliers(2).values[1].rate
    got = [None] * 4

    def ask(i):
        try:
            got[i] = o.multipliers(2).values[1].rate
        except KeyError:
            got[i] = "raised"

    left[0] = 30
    threads = [threading.Thread(target=ask, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(got, key=str) == sorted([alone] * 3 + ["raised"], key=str)


@pytest.mark.parametrize("parity, points", [("full", 16), ("odd", 8)])
def test_periodic_fields(parity, points):
    """cos 3 theta + 2 sin theta: its coefficients, and its values on 3 times the points, to 1e-29. Control: read with
    the wrong parity its coefficients are others."""
    period = 2 if parity == "full" else 1

    def field(m):
        t = [period * mp.pi * j / m for j in range(m)]
        f = [mp.cos(3 * x) + 2 * mp.sin(x) for x in t]
        return np.array([[float(x) for x in f], [float(x - mp.mpf(float(x))) for x in f]])

    f = field(points)
    k, a, b = msh.spectrum(f, parity=parity)
    assert list(k) == (list(range(points // 2 + 1)) if parity == "full" else list(range(1, points + 1, 2)))
    assert a.shape == b.shape == (2, len(k))
    want = {3: (1, 0), 1: (0, 2)}
    for i, h in enumerate(k):
        p, q = want.get(h, (0, 0))
        assert abs(value(a[:, i]) - p) <= 1e-29 and abs(value(b[:, i]) - q) <= 1e-29
    assert np.allclose(msh.resample(f, 3 * points, parity=parity)[0], field(3 * points)[0], rtol=0, atol=1e-15)
    miss = np.array(msh.resample(f, 3 * points, parity=parity)) - field(3 * points)
    assert abs(miss.sum(axis=0)).max() <= 1e-29
    wrong = np.array(msh.resample(f, 3 * points, parity="even" if parity == "odd" else "odd")) - field(3 * points)
    assert abs(wrong.sum(axis=0)).max() > 0.1
    if parity == "odd":
        k, a, _ = msh.spectrum(f, parity="full")
        assert abs(a[0, k.index(3)] - 1) > 0.1
    with pytest.raises(ValueError):
        msh.spectrum(f, parity="other")
    with pytest.raises(ValueError):
        msh.resample(f, 0)


def test_the_readme_runs():
    """its example as it stands, with the answers it names"""
    names = {}
    for block in re.findall(r"```python\n(.*?)```", README.read_text(), re.DOTALL):
        exec(block, names)
    assert names["orbit"].converged and abs(names["orbit"].time[0] - 2 * math.pi) <= 1e-9
    along, across = names["growth"].values
    assert abs(along.rate[0]) <= 1e-9 and abs(across.rate[0] + 2) <= 1e-9
