"""Design-phase search (before any run of record): V(s) = P + s E, E rank one, s = k/8, k = -8..8.
Want: det V(s) of one sign, the regular plane's start components of one sign, the unit-column frame's decaying
components of one sign, and the arbitrary plane's decaying components changing sign."""
import numpy as np, random, sys
P = np.array([[1, 1, 0, 1], [1, 2, 1, 1], [0, 1, 2, 1], [1, 1, 1, 3]], float)
Z0 = np.array([[1, 0], [.3, .5], [0, 1], [.2, .1]])
F = np.array([[1, 0], [0, 0], [0, 1], [0, 0]], float)
Y0 = np.array([[1, 0], [0, 1], [0, 0], [0, 0]], float)
grid = [k / 8 for k in range(-8, 9)]
random.seed(5)
found = 0
for t in range(300000):
    u = [random.randint(-2, 2) for _ in range(4)]
    v = [random.randint(-2, 2) for _ in range(4)]
    E = np.outer(u, v).astype(float)
    sg, ok = [], True
    for s in grid:
        V = P + s * E
        d = np.linalg.det(V)
        if abs(d) < 0.3:
            ok = False
            break
        Vi = np.linalg.inv(V)
        c = lambda Zm, r: np.linalg.det((Vi @ Zm)[r, :])
        sg.append((d, c(Z0, [2, 3]), c(F, [2, 3]), c(Y0, [0, 1])))
    if not ok:
        continue
    a = np.array(sg)
    if abs(a[:, 1:]).min() < 0.05:
        continue
    s1 = np.sign(a)
    if len(set(s1[:, 0])) == 1 and len(set(s1[:, 2])) == 1 and len(set(s1[:, 3])) == 1 and len(set(s1[:, 1])) > 1:
        print(u, v, s1[:, 1].astype(int).tolist(), s1[0, [0, 2, 3]].tolist(), a[:, 1].round(2).tolist())
        sys.stdout.flush()
        found += 1
        if found >= 6:
            break
print("done", found)
