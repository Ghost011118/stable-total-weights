import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import csv,math,time,hashlib,json,itertools
from pathlib import Path
import numpy as np
K=43;Q=np.ones(K)/K
def save(name,rows):
 with open(name+'.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def read(name):
 with open(name+'.csv',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def hull(p):
 idx=np.argsort(p,kind='stable')
 H=np.r_[0,1-(1-np.cumsum(p[idx]))**4];J=[]
 for i in range(K+1):
  J.append(i)
  while len(J)>2:
   a,j,b=J[-3:]
   if (j-a)*(H[b]-H[j])>(b-j)*(H[j]-H[a]):break
   J.pop(-2)
 s=np.zeros(K)
 for i,j in zip(J,J[1:]):s[idx[i:j]]=(j-i)/K/(H[j]-H[i])
 return s,J
def counts(p):
 s,J=hull(p)
 z=np.asarray(list(itertools.combinations_with_replacement(range(K),4)),dtype=np.int32)
 rep=(z[:,:,None]==z[:,None,:]).sum(2)
 mult=np.where(rep==4,1,np.where(rep==3,4,np.where(rep==2,12,24))).min(1)
 mult[np.all(rep==2,axis=1)]=6
 prob=mult*np.prod(p[z],axis=1)
 assert len(z)==math.comb(46,4) and abs(prob.sum()-1)<1e-10
 z=np.take_along_axis(z,np.argsort(-s[z],axis=1,kind='stable'),axis=1)
 mass=s[z[:,0]];r=(s[z]==mass[:,None]).sum(1)
 return z,prob,mass,r
def fit(n):
 p=n/n.sum();z,pr,m,r=counts(p);s,J=hull(p)
 # Newton scaling in log coordinates, initialized at the unscaled eligible counts.
 c=np.zeros(K);mask=s[z]==m[:,None]
 def eval_scale(c):
  raw=mask*np.exp(c[z])
  w=raw/raw.sum(1,keepdims=True)
  mu=np.bincount(z.ravel(),(pr[:,None]*m[:,None]*w).ravel(),minlength=K)
  return w,mu
 for it in range(80):
  w,mu=eval_scale(c);err=np.max(abs(mu-Q))
  if err<1e-12:break
  H=np.diag(mu)
  for i in range(4):
   for j in range(4):
    H-=np.bincount(z[:,i]*K+z[:,j],pr*m*w[:,i]*w[:,j],minlength=K*K).reshape(K,K)
  d=np.linalg.pinv(H,rcond=1e-10)@(Q-mu)
  t=min(1.,5/max(1e-16,np.max(abs(d))))
  while t>1e-9 and np.max(abs(eval_scale(c+t*d)[1]-Q))>=err:t*=.5
  c+=t*d
 assert err<1e-10
 opt=w*m[:,None];fix=Q[z]/(p[z]*4)
 print('hull',J,'max residual',err,'newton',it,flush=True)
 stat=[]
 for mode,a in [('minvar4',opt),('fixed',fix),('local4',fix/fix.sum(1,keepdims=True))]:
  marginal=np.bincount(z.ravel(),(pr[:,None]*a).ravel(),minlength=K)
  stat.append(dict(mode=mode,tv=sum(abs(marginal-Q))/2,total_var=pr@((a.sum(1)-1)**2),zeros=pr@(a==0).mean(1),sum_sq=pr@(a*a).sum(1)))
 save('rules',stat)
 np.savez('balance.npz',n=n,c=c,s=s)
 return c,s
def coef(mode,labels,p,c,s):
 if mode=='minvar4':
  zz=labels.reshape(-1,4)
  top=s[zz].max(1,keepdims=True)
  raw=(s[zz]==top)*np.exp(c[zz])
  return (top*raw/raw.sum(1,keepdims=True)).reshape(-1,64)/16
 raw=1/p[labels]
 if mode=='fixed':return raw/(64*K)
 if mode=='global64':return raw/raw.sum(1,keepdims=True)
 assert mode=='local4'
 a=raw.reshape(-1,4)
 return (a/a.sum(1,keepdims=True)).reshape(-1,64)/16
def features():
 with np.load('train.npz') as d,np.load('test.npz') as f:
  X,y,Z,l=d['X'].astype(float),d['y'],f['X'].astype(float),f['y']
  print('overlap',len(set(d['hashes'])&set(f['hashes'])),flush=True)
 mean=X.mean(0)
 def trans(x):
  x=x-mean;return np.c_[5*x/np.linalg.norm(x,axis=1,keepdims=True),np.ones(len(x))]
 return trans(X),y,trans(Z),l
def moments(X,y,W):
 C=[];ms=[]
 for i in range(K):
  a=X[y==i];scores=a@W
  d=np.exp(scores-scores.max(1,keepdims=True));d/=d.sum(1,keepdims=True);d[:,i]-=1
  C.append((a.T@d/len(a)).ravel())
  ms.append(((a*a).sum(1)*(d*d).sum(1)).mean())
 C=np.stack(C);G=C@C.T
 return G,np.array(ms)-G.diagonal()
def train():
 print('protocol',hashlib.sha256(Path('protocol.md').read_bytes()).hexdigest(),flush=True)
 X,y,Z,l=features();n=np.bincount(y);p=n/n.sum();c,s=fit(n)
 rec={'test':l.astype('int8')};head={};mom={'n':n};rows=[];one=np.eye(K)
 def capture(tag,W):
  G,v=moments(X,y,W);mom[tag+'_G']=G;mom[tag+'_v']=v;head[tag]=W.copy()
 capture('start',np.zeros((X.shape[1],K)))
 for seed in range(401,411):
  ids=np.random.default_rng(seed).integers(len(y),size=(800,64))
  for mode in ['fixed','minvar4','local4','global64']:
   W=np.zeros((X.shape[1],K));weights=coef(mode,y[ids],p,c,s)
   for j,(idx,w) in enumerate(zip(ids,weights)):
    x=X[idx];h=x@W;v=np.exp(h-h.max(1,keepdims=True));v/=v.sum(1,keepdims=True)
    W-=(.1 if j<600 else .02)*(x.T@((v-one[y[idx]])*w[:,None]))
    if seed==401 and mode in ['fixed','minvar4'] and (j+1)%100==0:capture(mode+'_'+str(j+1),W)
   pred=(Z@W).argmax(1);rec[mode+str(seed)]=pred.astype('int8')
   rows.append(dict(seed=seed,mode=mode,accuracy=(pred==l).mean(),macro=np.mean(np.bincount(l[pred==l],minlength=K)/np.bincount(l))))
  if seed==401:
   np.savez_compressed('checkpoints.npz',**head);np.savez_compressed('moments.npz',**mom)
  print('seed',seed,flush=True)
 np.savez_compressed('predictions.npz',**rec);save('scores',rows)
if __name__=='__main__':train()
