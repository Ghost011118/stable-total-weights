from core import *
import torch as t
from torch.nn.functional import cross_entropy
t.set_num_threads(1)
def overlap():
 tr,te=np.load('train.npz'),np.load('test.npz')
 index={h:i for i,h in enumerate(tr['hashes'])}
 save('overlap',[dict(test=j,train=index[h],label=te['y'][j],rgb_sha=h) for j,h in enumerate(te['hashes']) if h in index])
def audit():
 x,y,z,l=features();p=np.bincount(y)/len(y)
 X=t.tensor(x);Y=t.tensor(y);Z=t.tensor(z);w=t.tensor(1/(p*K));d=np.load('balance.npz')
 s=t.tensor(d['s']);a=t.tensor(np.exp(d['c']));mom=np.load('moments.npz')
 pred=np.load('predictions.npz');ids=np.random.default_rng(401).integers(len(y),size=(800,64));rows=[];mat=[]
 def chk(W,tag):
  means=[];v=[]
  with t.no_grad():
   for j in range(K):
    f=X[Y==j];r=(f@W).softmax(1);r[:,j]-=1
    # Average and center each per-example matrix via streaming over small blocks.
    mu=t.einsum('nd,nk->dk',f,r)/len(f)
    tot=sum((g[:,:,None]*h[:,None,:]-mu).square().sum().item() for g,h in zip(f.split(64),r.split(64)))
    means.append(mu.ravel());v.append(tot/len(f))
  G=t.stack(means);G=(G@G.T).numpy()
  e=max(np.max(abs(G-mom[tag+'_G'])),np.max(abs(v-mom[tag+'_v'])))
  assert e<1e-8
  mat.append(dict(tag=tag,max_error=e))
 for mode in ['fixed','minvar4','local4','global64']:
  W=t.zeros((x.shape[1],K),dtype=t.double,requires_grad=True)
  if mode=='fixed':chk(W,'start')
  for j,ii in enumerate(ids):
   logits=X[ii]@W;target=Y[ii]
   if mode=='fixed':loss=cross_entropy(logits,target,weight=w,reduction='sum')/64
   elif mode=='global64':loss=cross_entropy(logits,target,weight=w)
   elif mode=='local4':loss=t.stack([cross_entropy(u,b,weight=w) for u,b in zip(logits.split(4),target.split(4))]).mean()
   else:
    scores=s[target].reshape(-1,4);M=scores.max(1).values[:,None]
    C=a[target].reshape(-1,4)*(scores==M)
    loss=(cross_entropy(logits,target,reduction='none').reshape(-1,4)*C*M/C.sum(1,keepdim=True)).sum()/16
   loss.backward()
   with t.no_grad():W-=(.1 if j<600 else .02)*W.grad
   W.grad=None
   if mode=='fixed' and j==799:chk(W,'fixed_800')
  yh=(Z@W).argmax(1).numpy();dif=int(sum(yh!=pred[mode+'401']))
  print(mode,dif,flush=True)
  rows.append(dict(mode=mode,n=len(l),dif=dif));assert dif==0
 save('torch',rows);save('moment_check',mat)
if __name__=='__main__':overlap();audit()
