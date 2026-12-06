"""Octonionic uplift: Furey ladder operators and the nested-commutator operators on C x J2(O)."""
import numpy as np, itertools
triples=[(1,2,3),(1,4,5),(1,7,6),(2,4,6),(2,5,7),(3,4,7),(3,6,5)]
T=np.zeros((8,8,8))
T[0,:,:]=np.eye(8); 
for a in range(8): T[a,0,a]=1
for a in range(1,8): T[a,a,0]=-1
for (a,b,c) in triples:
    for (x,y,z) in [(a,b,c),(b,c,a),(c,a,b)]:
        T[x,y,z]=1; T[y,x,z]=-1
def om(a,b): return np.einsum('i,j,ijk->k',a,b,T)
def oconj(a): return np.concatenate([[a[0]],-a[1:]])
rng=np.random.default_rng(0)
def rv(): return rng.normal(size=8)+1j*rng.normal(size=8)
x,y=rv(),rv()
print('alternative', np.allclose(om(x,om(x,y)),om(om(x,x),y)), np.allclose(om(om(y,x),x),om(y,om(x,x))))
E=np.eye(8)
e=lambda i:E[i].astype(complex)
I=1j
al=[None]+[0.5*(-e(4+i)+I*e(i)) for i in (1,2,3)]
ad=[None]+[0.5*(e(4+i)+I*e(i)) for i in (1,2,3)]
L=lambda a: np.array([om(a,E[k].astype(complex)) for k in range(8)]).T  # matrix of left mult
A=[None]+[L(al[i]) for i in (1,2,3)]; Ad=[None]+[L(ad[i]) for i in (1,2,3)]
ok=True
for i in (1,2,3):
  for j in (1,2,3):
    ok&=np.allclose(A[i]@Ad[j]+Ad[j]@A[i], (i==j)*np.eye(8))
    ok&=np.allclose(A[i]@A[j]+A[j]@A[i],0)
print('Furey CAR', ok)

print('--- uplift to C x J2(O)')
def om(a,b): return np.einsum('i,j,ijk->k',a,b,T)
def oc(a): return np.concatenate([[a[0]],-a[1:]])
E=np.eye(8); e=lambda i:E[i].astype(complex); I=1j; one=e(0)
# element: (a,b,f) -> matrix [[a,f],[oc(f),b]]
def mat(a,b,f): return [[a*one,f],[oc(f),b*one]]
def mm(X,Y): return [[om(X[r][0],Y[0][c])+om(X[r][1],Y[1][c]) for c in range(2)] for r in range(2)]
def jo(X,Y):
    A=mm(X,Y);B=mm(Y,X); return [[(A[r][c]+B[r][c])/2 for c in range(2)] for r in range(2)]
def vec(X): return np.concatenate([X[0][0],X[1][1],X[0][1],X[1][0]])
def Jf(f): return mat(0,0,f)
def sc(s,X): return [[s*X[r][c] for c in range(2)] for r in range(2)]
def add(X,Y): return [[X[r][c]+Y[r][c] for c in range(2)] for r in range(2)]
def m7(J1,J2,X): return add(jo(J1,jo(J2,X)), sc(-1,jo(J2,jo(J1,X))))
al={0:0.5*(-e(4)+I*one)}; alt0=0.5*(e(4)+I*one)
for i in (1,2,3): al[i]=0.5*(-e(4+i)+I*e(i))
ad={i:0.5*(e(4+i)+I*e(i)) for i in (1,2,3)}
J=lambda f:Jf(f)
JI=lambda f:Jf(I*f)
def m_a(i,X):
    j,k={1:(2,3),2:(3,1),3:(1,2)}[i]
    return sc(2,add(m7(JI(alt0),J(al[i]),X), m7(JI(ad[j]),J(ad[k]),X)))
def m_ad(i,X):
    j,k={1:(2,3),2:(3,1),3:(1,2)}[i]
    return sc(2,add(m7(JI(al[0]),J(ad[i]),X), m7(JI(al[j]),J(al[k]),X)))
# build matrices on 18-dim? use basis of (a,b,f) complex 10 dims: represent X by (a,b,f)
def tovec(X): return np.concatenate([[X[0][0][0]],[X[1][1][0]],X[0][1]])
def fromvec(v): return mat(v[0],v[1],v[2:])
def opmat(op):
    return np.array([tovec(op(fromvec(np.eye(10)[k].astype(complex)))) for k in range(10)]).T
Ma={i:opmat(lambda X,i=i:m_a(i,X)) for i in (1,2,3)}
Md={i:opmat(lambda X,i=i:m_ad(i,X)) for i in (1,2,3)}
Poff=np.diag([0,0]+[1]*8)
res={}
for i in (1,2,3):
  for j in (1,2,3):
    res[('ad',i,j)]=np.allclose(Ma[i]@Md[j]+Md[j]@Ma[i], (i==j)*Poff)
    res[('aa',i,j)]=np.allclose(Ma[i]@Ma[j]+Ma[j]@Ma[i],0)
    res[('dd',i,j)]=np.allclose(Md[i]@Md[j]+Md[j]@Md[i],0)
print(all(res.values()), [k for k,v in res.items() if not v])
Mw=Ma[1]@Ma[2]@Ma[3]; Mwd=Md[3]@Md[2]@Md[1]
print('ww=0',np.allclose(Mw@Mw,0),np.allclose(Mwd@Mwd,0))
# compare m_w m_wd with claimed formula: upper-right = (1/2)[f0(1 - e4 I) + f4(e4 + I)]
X=np.random.default_rng(2).normal(size=10)+0j
Y=fromvec(Mw@Mwd@X)
f=X[2:]
claim=0.5*(f[0]*(one-I*e(4))+f[4]*(e(4)+I*one))
print('claim',np.allclose(Y[0][1],claim)); print(np.round(Y[0][1],3)); print(np.round(claim,3))
# rank / dimension facts
print('rank Mw Mwd', np.linalg.matrix_rank(Mw@Mwd))
# is each m7 op a derivation? check skewness wrt trace form: B(X,Y)=tr(X o Y)/2 scalar part
def Lmat(a): return np.array([om(a,E[k].astype(complex)) for k in range(8)]).T
for i in (1,2,3):
    print(i, np.allclose(Ma[i][2:,2:], Lmat(al[i])), np.allclose(Md[i][2:,2:], Lmat(ad[i])), np.allclose(Ma[i][:2,:],0), np.allclose(Ma[i][:,:2],0))

print('--- table of alpha_1 and alpha_1^dagger')
def om(a,b): return np.einsum('i,j,ijk->k',a,b,T)
def oc(a): return np.concatenate([[a[0]],-a[1:]])
E=np.eye(8); e=lambda i:E[i].astype(complex); I=1j; one=e(0)
def ip(x,y): return 0.5*(om(x,oc(y))+om(y,oc(x)))[0]
al={i:0.5*(-e(4+i)+I*e(i)) for i in (1,2,3)}; ad={i:0.5*(e(4+i)+I*e(i)) for i in (1,2,3)}
a0=0.5*(-e(4)+I*one); at0=0.5*(e(4)+I*one)
def fmt(v):
    names=['1']+['e%d'%k for k in range(1,8)]
    s=[]
    for k in range(8):
        c=v[k]
        if abs(c)<1e-12: continue
        s.append(f"({c.real:+.2g}{c.imag:+.2g}I){names[k]}")
    return ' '.join(s) or '0'
for name,(x,terms) in {'a1':(al[1],[(al[1],I*at0,'+'),(I*at0,al[1],'-'),(ad[3],I*ad[2],'+'),(I*ad[2],ad[3],'-')]),
                       'a1d':(ad[1],[(ad[1],I*a0,'+'),(I*a0,ad[1],'-'),(al[3],I*al[2],'+'),(I*al[2],al[3],'-')])}.items():
    print(name)
    for k in range(8):
        f=e(k); lhs=om(x,f)
        rhs=2*(ip(al[1] if name=='a1' else ad[1],f)*(I*at0 if name=='a1' else I*a0) - ip(I*at0 if name=='a1' else I*a0,f)*(al[1] if name=='a1' else ad[1]) + ip(ad[3] if name=='a1' else al[3],f)*(I*ad[2] if name=='a1' else I*al[2]) - ip(I*ad[2] if name=='a1' else I*al[2],f)*(ad[3] if name=='a1' else al[3]))
        print(k, fmt(lhs), '| ok' if np.allclose(lhs,rhs) else '| MISMATCH '+fmt(rhs))
