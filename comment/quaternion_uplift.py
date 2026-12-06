"""Quaternionic uplift: m4, m5, m6 on C x J2(H), corrected uplift by inner derivations."""
import numpy as np, itertools
# biquaternion: 4 complex coeffs (1,i,j,k); I = complex unit
def qmul(a,b):
    a0,a1,a2,a3=a; b0,b1,b2,b3=b
    return np.array([a0*b0-a1*b1-a2*b2-a3*b3, a0*b1+a1*b0+a2*b3-a3*b2, a0*b2-a1*b3+a2*b0+a3*b1, a0*b3+a1*b2-a2*b1+a3*b0])
def hat(a): return np.array([a[0],-a[1],-a[2],-a[3]])
def cc(a): return np.conj(a)
I=1j
one=np.array([1,0,0,0],complex); qi=np.array([0,1,0,0],complex); qj=np.array([0,0,1,0],complex); qk=np.array([0,0,0,1],complex)
P=(one+I*qk)/2; Ps=(one-I*qk)/2
# 2x2 matrices over biquaternions: array shape (2,2,4)
def mm(A,B):
    C=np.zeros((2,2,4),complex)
    for r in range(2):
        for c in range(2):
            for m in range(2): C[r,c]+=qmul(A[r,m],B[m,c])
    return C
def jo(A,B): return (mm(A,B)+mm(B,A))/2
def J(psi):
    A=np.zeros((2,2,4),complex); A[0,1]=psi; A[1,0]=hat(psi); return A
def herm(a,b,q): # complexified hermitian: diag complex scalars
    A=np.zeros((2,2,4),complex); A[0,0]=a*one; A[1,1]=b*one; A[0,1]=q; A[1,0]=hat(q); return A
JP,JPs,JjP,JjPs=J(P),J(Ps),J(qmul(qj,P)),J(qmul(hat(qj),Ps))
def m4(a,v):
    av=jo(a,v)
    return 2*(jo(jo(av,JPs),JP)-jo(jo(av,JjPs),JjP)+jo(jo(av,JP),JPs)-jo(jo(av,JjP),JjPs))
rng=np.random.default_rng(1)
def rc(*s): return rng.normal(size=s)+1j*rng.normal(size=s)
def inS(X): # zero diagonal, lower = hat(upper)
    return np.allclose(X[0,0],0) and np.allclose(X[1,1],0) and np.allclose(X[1,0],hat(X[0,1]))
v=J(rc(4)); 
for name,a in [('generic',herm(*rc(2),rc(4))),('diag',herm(*rc(2),np.zeros(4))),('scalar',herm(1.3,1.3,np.zeros(4))),('offdiag',herm(0,0,rc(4)))]:
    X=m4(a,v); print(name, inS(X), np.round(X[0,0],4))
# identity check: m4(1,v)=v ?
X=m4(herm(1,1,np.zeros(4)),v); print('m4(1,v)=v', np.allclose(X,v))
a=herm(0.7,-0.2,np.zeros(4)); print('diag gives (tr/2) v', np.allclose(m4(a,v), 0.25*v) )
print('--- m5/m6 checks')
def conjm(A,mode): # entrywise: 'hs' = hat+complex conj ; 'h' = hat
    B=np.zeros_like(A)
    for r in range(2):
        for c in range(2):
            x=A[r,c]; x=hat(x)
            if mode=='hs': x=np.conj(x)
            B[r,c]=x
    return B
def m5(a,v): ah=conjm(a,'hs'); return jo(jo(a,v),ah)+jo(a,jo(v,ah))
def m6(a,v): ah=conjm(a,'h'); return jo(jo(a,v),ah)+jo(a,jo(v,ah))
def Bf(x,y): return 0.5*(qmul(x,hat(y))+qmul(y,hat(x)))[0]
# anti-Hermitian vectors h0 I + h.ijk real h
def Jh(h): return J(np.array([1j*h[0],h[1],h[2],h[3]],complex))
for trial in range(3):
    a=herm(*rc(2),rc(4)); t=(a[0,0][0]+a[1,1][0])/2
    v=Jh(rng.normal(size=4)); X=m5(a,v)
    # off-diag part
    up=X[0,1]; antiH=np.allclose(np.conj(hat(up)),-up)
    print('m5 offdiag antiHermitian', antiH, 'diag', np.round(X[0,0][0],3), np.round(X[1,1][0],3))
# rank structure on offdiag: matrix of v->offdiag(m5(a,v)) over C (complex-linear? m5 is complex linear in v)
a=herm(*rc(2),rc(4)); t=(a[0,0][0]+a[1,1][0])/2
M=np.array([m5(a,J(np.eye(4)[k].astype(complex)))[0,1] for k in range(4)]).T
print('rank(M-2|t|^2 I)=',np.linalg.matrix_rank(M-2*abs(t)**2*np.eye(4),tol=1e-9))
M6=np.array([m6(a,J(np.eye(4)[k].astype(complex)))[0,1] for k in range(4)]).T
print('rank(M6-2t^2 I)=',np.linalg.matrix_rank(M6-2*t**2*np.eye(4),tol=1e-9))
# 2-forms: imaginary biquaternions
for trial in range(2):
    F=np.array([0,*rc(3)]); X=m6(a,J(F))
    print('m6 2-form stays', inS(X) and np.allclose(X[0,1][0],0))
# corrected: left mult by i as derivation sum m7(J_i,J_1)+m7(J_k,J_j)
def m7(x,y,z): return jo(x,jo(y,z))-jo(y,jo(x,z))
psi=rc(4)
lhs=m7(J(qi),J(one),J(psi))+m7(J(qk),J(qj),J(psi))
print('L_i via derivations', np.allclose(lhs, J(qmul(qi,psi))))
lhs=m7(J(qj),J(one),J(psi))+m7(J(qi),J(qk),J(psi))
print('L_j via derivations', np.allclose(lhs, J(qmul(qj,psi))))
lhs=m7(J(qk),J(one),J(psi))+m7(J(qj),J(qi),J(psi))
print('L_k via derivations', np.allclose(lhs, J(qmul(qk,psi))))
# right mult by i: R_i: 1->i, i->-1, j->-k, k->j
lhs=m7(J(qi),J(one),J(psi))+m7(J(qj),J(qk),J(psi))
print('R_i via derivations', np.allclose(lhs, J(qmul(psi,qi))))
X=m4(J(Ps),J(P)); print('m4(J(P*),J(P)) =', np.round(X[0,0],4), np.round(X[1,1],4), np.round(X[0,1],4))
x=rc(4); psi=rc(4); t=0.3+0.2j; s=-0.7+0.1j
a=herm(t+s,t-s,x); X=m4(a,J(psi)); print('formula', np.allclose(X[0,1], t*psi), np.allclose(X[0,0][0], 4*Bf(x,psi)), np.allclose(X[1,1][0],4*Bf(x,psi)))
# typo check: hat((c1+c3 j)P) vs c1 P* - c3 jP
c1,c3=rc(2); lhs=hat(qmul(c1*one+c3*qj,P)); print('lower-left of J_psiL = c1P*-c3 jP', np.allclose(lhs, c1*Ps-c3*qmul(qj,P)), ' as printed c1P*-c3P:', np.allclose(lhs,c1*Ps-c3*P))
c2,c4=rc(2); lhs=hat(qmul(c2*one-c4*qj,Ps)); print('J_psiR lower = c2P + c4 jP*', np.allclose(lhs, c2*P+c4*qmul(qj,Ps)), ' printed c2P+c4P*:', np.allclose(lhs,c2*P+c4*Ps))
