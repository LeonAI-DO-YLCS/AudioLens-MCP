"""CPU replay. Run from repo root."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
import sys,types,importlib.util,time,json,hashlib,csv
from pathlib import Path
import numpy as np,psutil,torch
from scipy.signal import resample_poly
# Load the installed architecture without package-level automatic downloads.
pkg=types.ModuleType('panns_inference')
pkg.__path__=list(importlib.util.find_spec('panns_inference').submodule_search_locations)
sys.modules[pkg.__name__]=pkg
from panns_inference.models import Cnn14_DecisionLevelMax
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
assert not torch.cuda.is_available()
R=Path('benchmarks/p11')
P=Path('benchmarks/p1')
D=Path('.p0')
meta=list(csv.DictReader((D/'esc.csv').open()))
files={c:sorted(r['filename'] for r in meta if r['category']==c and r['fold']=='1') for c in {r['category'] for r in meta}}
sr=16000
def excerpt(f):
 x=np.load(D/(f+'.npy'))
 rms=np.sqrt(np.mean(x.reshape(-1,160)**2,axis=1))
 i=int(np.argmax(rms>=rms.max()*.1))*160
 y=x[i:i+38400].copy()
 assert np.any(y)
 y[:80]*=np.linspace(0,1,80)
 y[-80:]*=np.linspace(1,0,80)
 return y/np.sqrt(np.mean(y*y)),i
def cases():
 for k in range(8):
  for i,c in enumerate(names):
   j=(i+1+k%7)%8
   gap=[0,.4,.8,1.2][(k+i)%4]
   db=[0,-6][(k+i//2)%2]
   yield 'mix',[(c,k,.4,0),(names[j],(k+3)%8,.4+gap,db)]
 for i,c in enumerate(names):
  for k in [0,4]: yield 'solo',[(c,k,.4+(i%4)*.2,0)]
 yield 'silence',[]
def build(spec):
 x=np.zeros(4*sr,np.float32)
 sources=[]
 for c,k,t,db in spec:
  f=files[c][k]
  y,offset=excerpt(f)
  a=round(t*sr)
  x[a:a+len(y)]+=y*10**(db/20)
  sources.append(dict(label=c,file=f,start=a/sr,end=(a+len(y))/sr,offset=offset/sr,db=db))
 return x*(.9/max(.01,float(np.abs(x).max()))),sources

p=psutil.Process()
base=p.memory_info().rss/2**20
path=next(f for f in Path('.p11/weights').glob('*.pth') if hashlib.file_digest(f.open('rb'),'md5').hexdigest()=='70539c43c18b6a289b3199c503a82c5a')
clock=time.perf_counter
t=clock()
model=Cnn14_DecisionLevelMax(32000,1024,320,64,50,14000,527)
import pickle,collections
class TensorReader(pickle.Unpickler):
 def find_class(self,module,name):
  return {('torch._utils','_rebuild_tensor_v2'):torch._utils._rebuild_tensor_v2,
          ('collections','OrderedDict'):collections.OrderedDict,
          ('torch','FloatStorage'):torch.FloatStorage,
          ('torch','LongStorage'):torch.LongStorage}[(module,name)]
class LegacyTensor:
 Unpickler=TensorReader
 @staticmethod
 def load(f,**kw):return TensorReader(f,**kw).load()
assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()=='dd3b4043a87d4ec13df8082c0fcfee3fb5084151808e47e060987a95eabdd142'
model.load_state_dict(torch.load(path,map_location='cpu',pickle_module=LegacyTensor,weights_only=False)['model'])
model.eval()
load_ms=(clock()-t)*1000
print(path,load_ms,flush=True)
@torch.inference_mode()
def forward(x):
 y=torch.from_numpy(resample_poly(x,2,1)[None])
 mid=clock()
 out=model(y)
 return out['clipwise_output'][0].numpy(),out['framewise_output'][0].numpy(),mid
clips=[];frames=[];logs=[]
for i,line in enumerate((P/'runs.jsonl').read_text().splitlines()):
 r=json.loads(line)
 x,_=build([(a['label'],files[a['label']].index(a['file']),a['start'],a['db']) for a in r['truth']])
 assert hashlib.sha256(x.tobytes()).hexdigest()==r['sha256']
 if i==0:forward(x)
 t=clock()
 c,f,u=forward(x)
 v=clock()
 clips.append(c);frames.append(f)
 logs.append(dict(id=i,sha256=r['sha256'],ms=(v-t)*1000,net_ms=(v-u)*1000,rss=p.memory_info().rss/2**20))
 if i%20==0:print(i,f.shape,flush=True)
assert len(logs)==81
stats=dict(torch=torch.__version__,device=str(next(model.parameters()).device),baseline=base,peak=p.memory_info().peak_wset/2**20,load_ms=load_ms,ms=np.percentile([x['ms'] for x in logs],[50,95]).tolist(),net_ms=np.percentile([x['net_ms'] for x in logs],[50,95]).tolist())
print(stats)
np.savez_compressed(R/'scores.npz',clips=clips,frames=frames)
(R/'resources.json').write_text(json.dumps(dict(stats=stats,scenes=logs),indent=2)+'\n')
