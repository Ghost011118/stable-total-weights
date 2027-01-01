from fetch import *
import torch as t, torchvision as tv, numpy as np, pyarrow.parquet as pq, pyarrow,PIL,io,json,sys
from PIL import Image
t.set_num_threads(4);t.set_num_interop_threads(1)
assert sha(root/'net.pth')=='047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'
net=tv.models.mobilenet_v3_small(weights=None)
net.load_state_dict(t.load(root/'net.pth',map_location='cpu',weights_only=True))
net.classifier=t.nn.Identity()
net=net.to(memory_format=t.channels_last).eval()
m=t.tensor([.485,.456,.406]).view(1,1,1,3);s=t.tensor([.229,.224,.225]).view(1,1,1,3)
print('protocol',sha(Path('protocol.md')),flush=True)
@t.inference_mode()
def run(split):
 name=split+'.parquet';f=root/name
 assert sha(f)==files[name][1]
 t0=time.time();xx=[];yy=[];hashes=[]
 for j,b in enumerate(pq.ParquetFile(f).iter_batches(batch_size=128,columns=['Path','ClassId'],use_threads=False)):
  items=b.to_pylist()
  rgb=[]
  for row in items:
   img=Image.open(io.BytesIO(row['Path']['bytes'])).convert('RGB')
   hashes.append(hashlib.sha256(img.tobytes()).hexdigest())
   rgb.append(np.asarray(img.resize((96,96),Image.Resampling.BILINEAR)))
   yy.append(row['ClassId'])
  x=(t.from_numpy(np.stack(rgb)).float()/255-m)/s
  xx.append(net(x.permute(0,3,1,2)).numpy())
  if j%32==0:print(split,len(yy),round(time.time()-t0,2),flush=True)
 X=np.concatenate(xx);Y=np.array(yy)
 assert X.shape==(len(yy),576) and np.isfinite(X).all() and len(np.unique(Y))==43
 np.savez(split+'.npz',X=X,y=Y,hashes=hashes)
 print(split,X.shape,np.bincount(Y),flush=True)
for split in sys.argv[1:] or ['test','train']:run(split)
Path('versions.json').write_text(json.dumps(dict(python=sys.version,torch=t.__version__,torchvision=tv.__version__,numpy=np.__version__,pyarrow=pyarrow.__version__,pillow=PIL.__version__,protocol=sha(Path('protocol.md'))),indent=2))

