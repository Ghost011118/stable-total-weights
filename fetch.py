import urllib.request as u,hashlib,time,concurrent.futures as cf
from pathlib import Path
base='https://huggingface.co/datasets/bazyl/GTSRB/resolve/a8093a9c7757b59d64702f892002542e8f3a1fb0/data/'
files={'train.parquet':(base+'train-00000-of-00001-dc762c064c221993.parquet','6fbb17c156897e8d852e1a7a8304381dbc0d26cc628fdb46fa5bb2f457e7d588'),
'test.parquet':(base+'test-00000-of-00001-747a54d4a6461a97.parquet','979ca6fe6db32b8f2721181c1cbc58417f2dd175fe28b0e1b8a0d3d32a718e46'),
'net.pth':('https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth','047dcff4')}
root=Path('raw')
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def download(key):
 url,expected=files[key];p=root/key;tmp=root/(key+'.part')
 if p.exists():
  assert sha(p).startswith(expected);return
 for host in [url,url.replace('huggingface.co','hf-mirror.com')]:
  try:
   with u.urlopen(u.Request(host,headers={'User-Agent':'Mozilla/5.0'}),timeout=90) as r, tmp.open('wb') as h:
    while b:=r.read(1024*512):h.write(b)
   digest=sha(tmp);assert digest.startswith(expected)
   tmp.rename(p);print(key,digest,flush=True);return
  except Exception as e:print(key,repr(e)[:90],flush=True)
 raise RuntimeError(key)
if __name__=='__main__':
 root.mkdir(exist_ok=True)
 with cf.ThreadPoolExecutor(3) as pool:list(pool.map(download,files))

