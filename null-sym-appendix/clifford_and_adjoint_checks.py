"""Casimir checks for Cl(16) spinors vs the adjoint of e8, and so(9) under spin(7)."""
import numpy as np, itertools
from functools import reduce
s1=np.array([[0,1],[1,0]],complex); s2=np.array([[0,-1j],[1j,0]]); s3=np.diag([1,-1]).astype(complex); I2=np.eye(2)
def gammas(n): # n even, Euclidean gamma matrices dim 2^(n/2)
    k=n//2; G=[]
    for a in range(k):
        for s in (s1,s2):
            G.append(reduce(np.kron,[s3]*a+[s]+[I2]*(k-a-1)))
    return G
def casimir_spinor(n):
    G=gammas(n); d=G[0].shape[0]
    C=np.zeros((d,d),complex)
    for a,b in itertools.combinations(range(n),2):
        M=0.5*G[a]@G[b]; C+= -M@M
    return C
C=casimir_spinor(16); print('so16 spinor casimir eig', np.unique(np.round(np.linalg.eigvals(C).real,6)))
# vector rep Lambda^k casimir: generators on R^n
def so_gens(n):
    gs=[]
    for a,b in itertools.combinations(range(n),2):
        M=np.zeros((n,n)); M[a,b]=1; M[b,a]=-1; gs.append(M)
    return gs
def wedge2_action(M):
    n=M.shape[0]; idx=list(itertools.combinations(range(n),2)); pos={p:i for i,p in enumerate(idx)}
    A=np.zeros((len(idx),len(idx)))
    for (i,j),c in pos.items():
        # M acts: e_i^e_j -> Me_i ^ e_j + e_i ^ Me_j
        for k in range(n):
            for (u,v,coef) in [(k,j,M[k,i]),(i,k,M[k,j])]:
                if coef==0 or u==v: continue
                if u<v: A[pos[(u,v)],c]+=coef
                else: A[pos[(v,u)],c]-=coef
    return A
n=16; gs=so_gens(n); C2=sum(-wedge2_action(M)@wedge2_action(M) for M in gs)/1  # sum over a<b
print('so16 Lambda2 casimir', np.unique(np.round(np.linalg.eigvals(C2).real,6)))
Cv=sum(-M@M for M in gs); print('so16 vector', np.unique(np.round(np.linalg.eigvals(Cv).real,6)))
# so(7) in so(8) via real spinor; so(9) in so(16)
# so(7) via octonion left multiplication: L_{e_i} i=1..7 real 8x8 antisymmetric, satisfy Clifford; bivectors L_iL_j/2 generate spin(7) on R^8
triples=[(1,2,3),(1,4,5),(1,7,6),(2,4,6),(2,5,7),(3,4,7),(3,6,5)]
T=np.zeros((8,8,8))
T[0,:,:]=np.eye(8)
for a in range(8): T[a,0,a]=1
for a in range(1,8): T[a,a,0]=-1
for (a,b,c) in triples:
    for (x,y,z) in [(a,b,c),(b,c,a),(c,a,b)]:
        T[x,y,z]=1; T[y,x,z]=-1
L=[np.array([[T[i,k,l] for k in range(8)] for l in range(8)]) for i in range(1,8)]
print('octonion L_i Clifford', all(np.allclose(L[a]@L[b]+L[b]@L[a], -2*(a==b)*np.eye(8)) for a in range(7) for b in range(7)))
spin7=[0.5*L[a]@L[b] for a,b in itertools.combinations(range(7),2)]
# embed into so(9) acting on R^8+R
def emb(M,n): A=np.zeros((n,n)); A[:M.shape[0],:M.shape[0]]=M; return A
g9=so_gens(9)
# adjoint action of spin7 on so(9) (36-dim) and casimir
def ad_mat(X,basis):
    B=np.array([b.flatten() for b in basis]).T
    return np.linalg.lstsq(B, np.array([(X@b-b@X).flatten() for b in basis]).T, rcond=None)[0]
Cad=sum(-ad_mat(emb(M,9),g9)@ad_mat(emb(M,9),g9) for M in spin7)
ev=np.round(np.linalg.eigvals(Cad).real,4); print('so9 under spin7 casimir multiplicities', {v:int((ev==v).sum()) for v in np.unique(ev)})
