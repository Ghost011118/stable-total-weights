from core import *
def calc(G,v,p,c,s,groups):
 z,pr,m,r=groups
 L=np.zeros((K,K));a=np.zeros(K);terms=[];actual=0.
 assert v.min()>0
 for dim in range(1,5):
  f=r==dim;idx=z[f,:dim];pi=pr[f];mass=m[f];d=np.arange(dim)
  A=G[idx[:,:,None],idx[:,None,:]];A[:,d,d]+=v[idx]
  B=np.linalg.inv(A);u=B.sum(2);den=u.sum(1)
  c0=mass[:,None]*u/den[:,None]
  D=B-u[:,:,None]*u[:,None,:]/den[:,None,None]
  a+=np.bincount(idx.ravel(),(pi[:,None]*c0).ravel(),minlength=K)
  L+=np.bincount((idx[:,:,None]*K+idx[:,None,:]).ravel(),(pi[:,None,None]*D).ravel(),minlength=K*K).reshape(K,K)
  t=np.exp(c[idx]);t*=mass[:,None]/t.sum(1,keepdims=True)
  actual+=np.einsum('b,bi,bij,bj',pi,t,A,t)
  terms.append((pi,idx,A,c0,D))
 lam=np.linalg.pinv(L,rcond=1e-10)@(Q-a);dual=2*Q@lam;check=np.zeros(K);mn=1.
 for pi,idx,A,c0,D in terms:
  t=c0+np.einsum('bij,bj->bi',D,lam[idx])
  dual+=pi@(np.einsum('bi,bij,bj->b',t,A,t)-2*(lam[idx]*t).sum(1))
  check+=np.bincount(idx.ravel(),(pi[:,None]*t).ravel(),minlength=K)
  mn=min(mn,np.min(t))
 ref=Q@G@Q;fix=((Q*Q/p)@(v+G.diagonal())-ref)/64
 lo=(dual-ref)/16;imp=(actual-ref)/16
 assert lo<=imp+1e-8 and max(abs(check-Q))<1e-8
 return dict(fixed=fix,lower=lo,ratio=lo/fix,implemented=imp,min_signed=mn,residual=max(abs(check-Q))),lam
def run():
 b=np.load('balance.npz');p=b['n']/b['n'].sum();groups=counts(p);data=np.load('moments.npz');rows=[];lambdas={}
 for key in data:
  if not key.endswith('_G'):continue
  tag=key[:-2];vals,lam=calc(data[key],data[tag+'_v'],p,b['c'],b['s'],groups)
  lambdas[tag]=lam
  print(tag,vals['ratio'],flush=True)
  rows.append(dict(point=tag,**vals))
 save('bounds',rows);np.savez('duals.npz',**lambdas)
if __name__=='__main__':run()
