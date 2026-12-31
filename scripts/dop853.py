"""The coefficients of the Runge-Kutta method DOP853 as double-double pairs, src/flow/dop853.rs. Run from the repository
root:  python3 scripts/dop853.py > src/flow/dop853.rs && cargo fmt   (needs mpmath and numpy).

The method is of order 8 in 12 stages with embedded methods of orders 5 and 3 (Hairer, Norsett and Wanner, Solving
Ordinary Differential Equations I, 2nd ed., Springer 1993, section II.10; their program dop853.f). Its coefficients are
published to 30 digits, which meet the 200 order conditions to 3e-29 only. The nearest coefficients that meet them are
found here by the minimum-norm Newton step, whose matrix in f64 is enough since the correction itself is 4e-29.

--control moves one weight of each method by a rounding of f64 and exits 0 only if the check of the conditions fails on
every one of them."""
import sys
from functools import lru_cache

import mpmath as mp
import numpy as np

mp.mp.dps = 60
N = 12
PUBLISHED = {  # row i of a, row 12 is b
    1: {0: "5.26001519587677318785587544488e-2"},
    2: {0: "1.97250569845378994544595329183e-2", 1: "5.91751709536136983633785987549e-2"},
    3: {0: "2.95875854768068491816892993775e-2", 2: "8.87627564304205475450678981324e-2"},
    4: {0: "2.41365134159266685502369798665e-1", 2: "-8.84549479328286085344864962717e-1",
        3: "9.24834003261792003115737966543e-1"},
    5: {0: "3.7037037037037037037037037037e-2", 3: "1.70828608729473871279604482173e-1",
        4: "1.25467687566822425016691814123e-1"},
    6: {0: "3.7109375e-2", 3: "1.70252211019544039314978060272e-1", 4: "6.02165389804559606850219397283e-2",
        5: "-1.7578125e-2"},
    7: {0: "3.70920001185047927108779319836e-2", 3: "1.70383925712239993810214054705e-1",
        4: "1.07262030446373284651809199168e-1", 5: "-1.53194377486244017527936158236e-2",
        6: "8.27378916381402288758473766002e-3"},
    8: {0: "6.24110958716075717114429577812e-1", 3: "-3.36089262944694129406857109825",
        4: "-8.68219346841726006818189891453e-1", 5: "2.75920996994467083049415600797e1",
        6: "2.01540675504778934086186788979e1", 7: "-4.34898841810699588477366255144e1"},
    9: {0: "4.77662536438264365890433908527e-1", 3: "-2.48811461997166764192642586468",
        4: "-5.90290826836842996371446475743e-1", 5: "2.12300514481811942347288949897e1",
        6: "1.52792336328824235832596922938e1", 7: "-3.32882109689848629194453265587e1",
        8: "-2.03312017085086261358222928593e-2"},
    10: {0: "-9.3714243008598732571704021658e-1", 3: "5.18637242884406370830023853209",
        4: "1.09143734899672957818500254654", 5: "-8.14978701074692612513997267357",
        6: "-1.85200656599969598641566180701e1", 7: "2.27394870993505042818970056734e1",
        8: "2.49360555267965238987089396762", 9: "-3.0467644718982195003823669022"},
    11: {0: "2.27331014751653820792359768449", 3: "-1.05344954667372501984066689879e1",
        4: "-2.00087205822486249909675718444", 5: "-1.79589318631187989172765950534e1",
        6: "2.79488845294199600508499808837e1", 7: "-2.85899827713502369474065508674",
        8: "-8.87285693353062954433549289258", 9: "1.23605671757943030647266201528e1",
        10: "6.43392746015763530355970484046e-1"},
    12: {0: "5.42937341165687622380535766363e-2", 5: "4.45031289275240888144113950566",
        6: "1.89151789931450038304281599044", 7: "-5.8012039600105847814672114227",
        8: "3.1116436695781989440891606237e-1", 9: "-1.52160949662516078556178806805e-1",
        10: "2.01365400804030348374776537501e-1", 11: "4.47106157277725905176885569043e-2"},
}
FIFTH = {  # b minus the weights of the embedded method of order 5
    0: "0.1312004499419488073250102996e-1", 5: "-0.1225156446376204440720569753e+1",
    6: "-0.4957589496572501915214079952", 7: "0.1664377182454986536961530415e+1",
    8: "-0.3503288487499736816886487290", 9: "0.3341791187130174790297318841",
    10: "0.8192320648511571246570742613e-1", 11: "-0.2235530786388629525884427845e-1",
}
THIRD = {0: mp.mpf(31) / 127, 8: "0.733846688281611857341361741547", 11: mp.mpf(3) / 136}  # weights of order 3


@lru_cache(None)
def trees(k):
    """the rooted trees of k nodes, each the sorted tuple of its subtrees"""
    if k == 1:
        return ((),)
    out = set()

    def split(left, largest, parts):
        if left == 0:
            out.add(tuple(sorted(parts)))
        for s in range(min(left, largest), 0, -1):
            for t in trees(s):
                split(left - s, s, parts + [t])

    split(k - 1, k - 1, [])
    return tuple(sorted(out))


def nodes(t):
    return 1 + sum(map(nodes, t))


def density(t):
    g = nodes(t)
    for s in t:
        g *= density(s)
    return g


def weights(a, ts, num):
    """each tree's elementary weight at the stages"""
    memo = {}

    def phi(t):
        if t not in memo:
            v = [num(1)] * N
            for s in t:
                p = phi(s)
                v = [x * sum((a[i][j] * p[j] for j in range(i)), num(0)) for i, x in enumerate(v)]
            memo[t] = v
        return memo[t]

    return [phi(t) for t in ts]


def misses(a, b, ts, num):
    return [sum(x * y for x, y in zip(b, w)) - num(1) / density(t) for t, w in zip(ts, weights(a, ts, num))]


def worst(r):
    return max(map(abs, r))


def holds(name, r, bound):
    """fail unless every order condition holds within the bound"""
    if not worst(r) < bound:
        raise ValueError(f"{name}: worst condition {mp.nstr(worst(r), 3)}, bound {mp.nstr(bound, 3)}")


def check_main(a, b):
    ts = [t for k in range(1, 9) for t in trees(k)]
    holds("order 8", misses(a, b, ts, mp.mpf), mp.mpf(10)**-36)


def check_embedded(a, e, order):
    w = weights(a, [t for k in range(1, order + 1) for t in trees(k)], mp.mpf)
    holds(f"embedded order {order}", [sum(x * y for x, y in zip(e, v)) for v in w], mp.mpf(10)**-33)


def polish(a, b):
    ts = [t for k in range(1, 9) for t in trees(k)]
    assert len(ts) == 200
    free = [(i, j) for i in range(N) for j in range(N) if a[i][j]] + [(N, j) for j in range(N) if b[j]]
    jac = np.zeros((len(ts), len(free)))
    for c, (i, j) in enumerate(free):
        m = [[complex(x) for x in r] for r in a + [b]]
        m[i][j] += 1e-30j
        jac[:, c] = np.array(misses(m[:N], m[N], ts, complex)).imag / 1e-30
    pinv = np.linalg.pinv(jac, rcond=1e-10)
    for _ in range(3):
        r = misses(a, b, ts, mp.mpf)
        s = worst(r)
        print(f"order 8: worst condition {mp.nstr(s, 3)}", file=sys.stderr)
        d = pinv @ np.array([float(x / s) for x in r])
        for (i, j), x in zip(free, d):
            (b if i == N else a[i])[j] -= mp.mpf(x) * s
    check_main(a, b)


def embedded(a, e, order):
    """the weights e nearest to those given, with zero sums over the trees of up to `order` nodes"""
    ts = [t for k in range(1, order + 1) for t in trees(k)]
    use = [j for j in range(N) if e[j]]
    w = weights(a, ts, mp.mpf)
    pinv = np.linalg.pinv(np.array([[float(v[j]) for j in use] for v in w]), rcond=1e-10)
    for _ in range(3):
        r = [sum(x * y for x, y in zip(e, v)) for v in w]
        s = worst(r)
        print(f"embedded order {order}: worst condition {mp.nstr(s, 3)}", file=sys.stderr)
        if s < mp.mpf(10)**-40:
            break
        for j, x in zip(use, pinv @ np.array([float(x / s) for x in r])):
            e[j] -= mp.mpf(x) * s
    check_embedded(a, e, order)
    return e


def pair(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return f"d({hi!r}, {lo!r})" if x else "O"


def control(a, b, e3, e5):
    def moved(v):
        return [v[0] * (1 + mp.mpf(2)**-52)] + v[1:]

    missed = 0
    for check, args in ((check_main, (moved(b),)), (check_embedded, (moved(e3), 3)), (check_embedded, (moved(e5), 5))):
        try:
            check(a, *args)
            missed += 1
            print(f"NOT CAUGHT: {check.__name__}")
        except ValueError as e:
            print(f"caught: {e}")
    sys.exit(missed)


def main():
    a = [[mp.mpf(PUBLISHED.get(i, {}).get(j, 0)) for j in range(N)] for i in range(N)]
    b = [mp.mpf(PUBLISHED[N].get(j, 0)) for j in range(N)]
    polish(a, b)
    e3 = embedded(a, [b[j] - mp.mpf(THIRD.get(j, 0)) for j in range(N)], 3)
    e5 = embedded(a, [mp.mpf(FIFTH.get(j, 0)) for j in range(N)], 5)
    if "--control" in sys.argv[1:]:
        return control(a, b, e3, e5)
    print("//! The coefficients of DOP853 (Hairer, Norsett and Wanner, Solving Ordinary Differential Equations I, 2nd ed.,")
    print("//! section II.10), written by scripts/dop853.py, which refines the published 30 digits until the 200 conditions of")
    print("//! order 8 hold to 1e-36.")
    print("use multidouble::dd::DD;\n")
    print("const fn d(hi: f64, lo: f64) -> DD {\n    DD { hi, lo }\n}")
    print("const O: DD = d(0.0, 0.0);\n")
    print(f"/// stage i is formed at y + dt sum_j A[i][j] k_j\npub const A: [[DD; {N}]; {N}] = [")
    for r in a:
        print("    [" + ", ".join(map(pair, r)) + "],")
    print("];")
    less = "`B` minus the weights of the embedded method of order"
    less = "`B` minus the weights of the embedded method of order"
    for name, doc, v in (("B", "the weights of order 8", b), ("E3", f"{less} 3", e3), ("E5", f"{less} 5", e5)):
        print(f"/// {doc}\npub const {name}: [DD; {N}] = [" + ", ".join(map(pair, v)) + "];")


main()
