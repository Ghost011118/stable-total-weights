from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import reportlab,csv,io,zipfile
root=Path(reportlab.__file__).parent/'fonts'
for f,s in [('Title','VeraBd.ttf'),('Font','Vera.ttf')]:pdfmetrics.registerFont(TTFont(f,str(root/s)))
dark='#142D40';muted='#466174';teal='#007365';rust='#AE4B22';gray='#D6E1E5'
def begin(n,w,h):
 global c
 c=canvas.Canvas('paper/'+n+'.pdf',pagesize=(w,h),invariant=1)
 c.setTitle(n)
def txt(x,y,v,size=8,col=dark,bold=False,align=0):
 c.setFont('Title' if bold else 'Font',size);c.setFillColor(HexColor(col))
 [c.drawString,c.drawCentredString,c.drawRightString][align](x,y,str(v))
def line(x,y,u,v,col=gray,w=.55):
 c.setLineWidth(w);c.setStrokeColor(HexColor(col));c.line(x,y,u,v)
def point(x,y,col=rust,r=2):
 c.setFillColor(HexColor(col));c.circle(x,y,r,fill=1,stroke=0)
def read(n):
 with open(n+'.csv',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
z=zipfile.ZipFile('previous/medical.zip')
def med(s):return list(csv.DictReader(io.StringIO(z.read(s+'.csv').decode('utf-8-sig'))))
begin('paths',500,168)
for j,ds in enumerate(['dermamnist','organcmnist','GTSRB']):
 x=30+j*164
 txt(x,150,['DermaMNIST','OrganCMNIST','GTSRB'][j],9,dark,True)
 txt(x,137,'DINOv2-S' if j<2 else 'MobileNetV3-Small',7,muted)
 for v in [0,5,10,15,20,25]:
  h=28+v*3.95;line(x,h,x+129,h,gray if v else muted)
  txt(x-4,h-2.4,str(v),6.5,muted,False,2)
 for a in (0,400,800):txt(x+a*129/800,16,a,6.4,muted,False,1)
 for b,m in enumerate(['fixed','minvar4']):
  if j<2:
   init=med(ds+'_cert')[0]
   vals=[float(init['bound_over_fixed'])]+[float(row['bound_over_fixed']) for row in med('trajectory') if row['path']==m and row['data']==ds]
  else: vals=[float(row['ratio']) for row in read('bounds') if row['point']=='start' or row['point'].startswith(m+'_')]
  assert len(vals)==9
  xx=[(x+t*129/8,28+395*(v-1)) for t,v in enumerate(vals)]
  col=[teal,rust][b]
  if b:c.setDash(3,2)
  for (u,v),(a,h) in zip(xx,xx[1:]):line(u,v,a,h,col,1.3)
  c.setDash()
  for u,v in xx:
   if b:
    c.setStrokeColor(HexColor(col));c.setLineWidth(.8);c.rect(u-2.3,v-2.3,4.6,4.6,stroke=1,fill=0)
   else:point(u,v,col,1.5)
txt(31,2,'Excess lower bound (%)',7,dark,True)
txt(158,2,'Update',7,muted)
line(230,5,245,5,teal,1.4);point(237,5,teal,1.6);txt(251,2,'Fixed path',7)
c.setDash(3,2);line(336,5,351,5,rust,1.4);c.setDash();txt(357,2,'Minimum-variance path',7)
c.save()
begin('tradeoff',500,108)
for j,(lab,vals) in enumerate([('Variance of total weight',[1/6,1/63]),('Gradient mean squared error',[2/3,332/441])]):
 x=7+j*250;txt(x,91,lab,9.5,dark,True)
 for i,(m,v) in enumerate(zip(['Fixed','Min. variance'],vals)):
  y=62-i*24;txt(x,y,m,7.5,muted)
  c.setFillColor(HexColor('#EDF2F4'));c.rect(x+64,y-2,126,10,fill=1,stroke=0)
  c.setFillColor(HexColor(teal if i==0 else rust));c.rect(x+64,y-2,126*v/[.18,.8][j],10,fill=1,stroke=0)
  txt(x+197,y,f'{v:.4f}',7.6,dark,True)
 txt(x,10,['90.48% lower variance','12.93% higher gradient error'][j],8,teal if j==0 else rust,True)
line(245,4,245,104)
c.save()
