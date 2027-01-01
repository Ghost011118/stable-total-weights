from core import *
from scipy.stats import t
from scipy.spatial import ConvexHull
def alternate(n):
 # Convex hull and a separate enumeration with a multinomial probability for each row.
 p=n/n.sum();ix=np.argsort(n,kind='stable');C=np.r_[0,n[ix].cumsum()]
 H=1-(1-C/n.sum())**4
 pts=np.c_[H,np.arange(K+1)/K];v=ConvexHull(pts).vertices
 j=sorted(i for i in v if pts[i,1]>=pts[i,0]-1e-12)
 s=np.empty(K)
 for b,e in zip(j,j[1:]):s[ix[b:e]]=(e-b)/K/(H[e]-H[b])
 assert max(abs(s-np.load('balance.npz')['s']))<1e-11
 R=np.asarray(list(itertools.combinations_with_replacement(range(K),4)))
 N=np.zeros((len(R),K),dtype='int8')
 for i in range(4):N[np.arange(len(R)),R[:,i]]+=1
 prob=24*np.prod(p[R],axis=1)/np.array([1,1,2,6,24])[N].prod(1)
 m=s[R].max(1);use=(N>0)&(s==m[:,None])
 assert abs(prob.sum()-1)<1e-12
 groups=[]
 for d in range(1,5):
  pick=use.sum(1)==d;idx=np.nonzero(use[pick])[1].reshape(-1,d)
  cnt=np.take_along_axis(N[pick],idx,axis=1)
  groups.append((idx,cnt,prob[pick],m[pick]))
 return groups
def verify():
 f=np.load('moments.npz');n=f['n'];p=n/n.sum();groups=alternate(n);la=np.load('duals.npz')
 rows=[];B=read('bounds')
 assert len(B)==17 and [row['point'] for row in B]==['start']+[m+'_'+str(i) for m in ['fixed','minvar4'] for i in range(100,801,100)]
 for row in B:
  name=row['point'];G=f[name+'_G'];v=f[name+'_v'];lam=la[name];assert v.min()>0
  ref=G.mean();val=2*lam.mean()
  for I,nj,pr,m in groups:
   r=I.shape[1];x=np.zeros_like(I,dtype=float)
   A=G[I[:,:,None],I[:,None,:]]
   A[:,np.arange(r),np.arange(r)]+=v[I]/nj
   if r>1:
    # Remove the first class using the sum constraint and solve on the other classes.
    H=A[:,1:,1:]-A[:,1:,:1]-A[:,:1,1:]+A[:,:1,:1]
    rhs=lam[I[:,1:]]-lam[I[:,:1]]-m[:,None]*(A[:,1:,0]-A[:,:1,0])
    x[:,1:]=np.linalg.solve(H,rhs[:,:,None])[:,:,0]
   x[:,0]=m-x.sum(1)
   val+=pr@np.sum(x*((A@x[:,:,None])[:,:,0]-2*lam[I]),axis=1)
  fixed=(((v+G.diagonal())/p).sum()/K**2-ref)/64
  lo=(val-ref)/16;ratio=lo/fixed
  e=abs(ratio-float(row['ratio']))
  assert e<1e-8 and abs(fixed-float(row['fixed']))<1e-9 and abs(lo-float(row['lower']))<1e-9
  rows.append(dict(point=name,ratio=ratio,difference=e))
 save('independent',rows);print('max disagreement',max(r['difference'] for r in rows))
 print('primary pass',all(r['ratio']>1.000001 for r in rows[:9]))
 return rows
def scores():
 d=np.load('predictions.npz');y=d['test'];res=[];comparisons=[]
 omit=np.array([int(r['test']) for r in read('overlap')],dtype=int)
 for test in ['all','drop_exact']:
  mask=np.ones(len(y),bool)
  if test=='drop_exact':mask[omit]=False
  Y=y[mask];by={}
  for m in ['fixed','minvar4','local4','global64']:
   match=np.stack([d[m+str(seed)][mask]==Y for seed in range(401,411)])
   A=match.mean(1)*100;R=np.stack([match[:,Y==i].mean(1) for i in range(K)],axis=1).mean(1)*100
   if test=='all':
    rr=[r for r in read('scores') if r['mode']==m]
    for i,r in enumerate(rr):
     assert abs(A[i]-100*float(r['accuracy']))<1e-8 and abs(R[i]-100*float(r['macro']))<1e-8
   res.append(dict(test=test,n=len(Y),mode=m,macro=R.mean(),accuracy=A.mean()));by[m]=(R,A)
  for m,b in [('minvar4','fixed'),('global64','local4')]:
   for i,metric in enumerate(['macro','accuracy']):
    v=by[m][i]-by[b][i];err=t.ppf(.975,9)*v.std(ddof=1)/np.sqrt(10)
    comparisons.append(dict(test=test,comparison=m+'-'+b,metric=metric,mean=v.mean(),lo=v.mean()-err,hi=v.mean()+err))
 save('summary',res);save('paired',comparisons)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Enable assertions')
 scores();verify()
