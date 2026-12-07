"""Tits-form brackets on g2 + su4 + O' (x) H_4(C)'  (the line a_II).
Octonions: e_i e_{i+1} = e_{i+3} (indices mod 7).  Jordan product X.Y = XY+YX,
<X,Y> = tr(XY), (X)' = traceless part.  Bracket on the module:
[a(x)A, b(x)B] = al <A,B> D_{a,b} - be <a,b> [L_A,L_B] + ga/2 [a,b] (x) (A.B)'.
Prints the module component of the Jacobi identity on the witnesses of the
theorem and the null space of the Jacobi system on random elements
(n=4: only alpha=beta=gamma=0; n=3 control: (alpha,beta,gamma^2) ~ (1/3,1,1)).
"""
import numpy as np, sys
rng = np.random.default_rng(2026)
M = np.zeros((8, 8, 8)); M[0, 0, 0] = 1
for i in range(1, 8):
    M[0, i, i] = M[i, 0, i] = 1; M[i, i, 0] = -1
for i in range(7):
    a, b, c = i + 1, (i + 1) % 7 + 1, (i + 3) % 7 + 1
    for x, y, z in [(a, b, c), (b, c, a), (c, a, b)]:
        M[x, y, z] = 1; M[y, x, z] = -1
om = lambda x, y: np.einsum('i,j,ijk->k', x, y, M)
Lo = lambda x: np.einsum('i,ijk->kj', x, M)
Ro = lambda y: np.einsum('j,ijk->ki', y, M)
cm = lambda X, Y: X @ Y - Y @ X
def Dab(a, b):
    return cm(Lo(a), Lo(b)) + cm(Lo(a), Ro(b)) + cm(Ro(a), Ro(b))
e = np.eye(8)
assert np.allclose(om(e[1], e[2]), e[4]) and np.allclose(om(e[4], e[3]), -e[6])

def setup(n):
    basis = []
    for i in range(n):
        E = np.zeros((n, n), complex); E[i, i] = 1; basis.append(E)
    for i in range(n):
        for j in range(i + 1, n):
            E = np.zeros((n, n), complex); E[i, j] = E[j, i] = 1; basis.append(E)
            E = np.zeros((n, n), complex); E[i, j] = 1j; E[j, i] = -1j; basis.append(E)
    return basis

def run(n):
    basis = setup(n); N = len(basis)
    G = np.array([[np.trace(X @ Y).real for Y in basis] for X in basis]); Gi = np.linalg.inv(G)
    vec = lambda X: Gi @ np.array([np.trace(X @ Y).real for Y in basis])
    mat = lambda v: sum(c * B for c, B in zip(v, basis))
    bul = lambda X, Y: X @ Y + Y @ X
    tl = lambda X: X - np.trace(X).real / n * np.eye(n)
    ip = lambda X, Y: np.trace(X @ Y).real
    LJ = lambda A: np.array([vec(bul(A, B)) for B in basis]).T
    def br(x, y, c):
        al, be, ga = c; D1, E1, T1 = x; D2, E2, T2 = y
        D = cm(D1, D2); E = cm(E1, E2); T = []
        for a, A in T2: T += [(D1 @ a, A), (a, mat(E1 @ vec(A)))]
        for a, A in T1: T += [(-(D2 @ a), A), (-a, mat(E2 @ vec(A)))]
        for a, A in T1:
            for b, B in T2:
                D = D + al * ip(A, B) * Dab(a, b)
                E = E - be * (a @ b) * cm(LJ(A), LJ(B))
                T.append((ga / 2 * (om(a, b) - om(b, a)), tl(bul(A, B))))
        return D, E, T
    def flat(x):
        D, E, T = x
        t = sum(np.outer(a, vec(A)) for a, A in T)
        return np.concatenate([D.ravel(), E.ravel(), t.ravel()])
    jac = lambda x, y, z, c: flat(br(br(x, y, c), z, c)) + flat(br(br(y, z, c), x, c)) + flat(br(br(z, x, c), y, c))
    md = lambda a, A: (np.zeros((8, 8)), np.zeros((N, N)), [(a, A)])
    modc = lambda r: r[-8 * N:].reshape(8, N)
    if n == 4:
        print('D_{e1,e2}(e3) =', Dab(e[1], e[2]) @ e[3], '  (expect 2 e6)')
        k = np.diag([1, 1, -1, -1]).astype(complex)
        S01 = np.zeros((4, 4), complex); S01[0, 1] = S01[1, 0] = 1
        h = np.diag([0, 1, -1, 0]).astype(complex)
        for c in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
            m = modc(jac(md(e[1], k), md(e[2], k), md(e[3], k), c))
            print('witness 1, (alpha,beta,gamma)=', c, ' e6-row:', np.round(np.diag(mat(m[6])).real, 9),
                  ' other rows zero:', np.allclose(np.delete(m, 6, 0), 0))
        for c in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
            m = modc(jac(md(e[1], S01), md(e[2], S01), md(e[1], h), c))
            print('witness 2, (alpha,beta,gamma)=', c, ' e2-row:', np.round(mat(m[2]).real, 9).tolist(),
                  ' other rows zero:', np.allclose(np.delete(m, 2, 0), 0))
    pts = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)]
    P = np.array([[a, b, g * g, a * g, b * g] for a, b, g in pts])
    rows = []
    for _ in range(6):
        def r():
            v = rng.standard_normal(8); v[0] = 0
            return md(v, tl(mat(rng.standard_normal(N))))
        x, y, z = r(), r(), r()
        R = np.array([jac(x, y, z, p) for p in pts])
        rows.append(np.linalg.solve(P, R).T)
    A = np.vstack(rows)
    u, s, vt = np.linalg.svd(A)
    print(f'n={n}: singular values in (alpha,beta,gamma^2,alpha*gamma,beta*gamma):', np.array2string(s, precision=3))
    ns = vt[s < 1e-9 * s[0]]
    if len(ns): print('  null vectors:', np.round(ns, 6).tolist())

run(4)
run(3)
