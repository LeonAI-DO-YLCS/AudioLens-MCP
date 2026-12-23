"""Generate controlled ESC-50 overlays and cache shared CPU measurements."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import csv,json,time,hashlib
from pathlib import Path
import numpy as np
import onnxruntime as ort
import psutil
from audio_mcp import events
D=Path('.p0')
R=Path('benchmarks/p1')
names=['dog','rain','door_wood_knock','helicopter','siren','engine','vacuum_cleaner','coughing']
sr=16000
meta=list(csv.DictReader((D/'esc.csv').open()))
files={c:sorted(r['filename'] for r in meta if r['category']==c and r['fold']=='1') for c in names}
assert all(len(v)==8 for v in files.values())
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
opt=ort.SessionOptions()
opt.intra_op_num_threads=4
opt.inter_op_num_threads=1
opt.add_session_config_entry('session.intra_op.allow_spinning','0')
m=ort.InferenceSession(str(D/'ced.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
assert m.get_providers()==['CPUExecutionProvider']
def classify(x):
 return m.run(None,{'waveform':x[None,:]})[0][0]
def detect(x):
 return events.detect_events(events.Audio(x[:,None],sr))['events']
x,_=build(next(cases())[1])
classify(x);classify(x[:sr]);detect(x)
p=psutil.Process()
clock=time.perf_counter
scores=[]
with (R/'runs.jsonl').open('w') as log:
 for n,(kind,spec) in enumerate(cases()):
  x,truth=build(spec)
  t=clock()
  full=classify(x)
  u=clock()
  windows=[classify(x[a:a+sr]) for a in range(0,3*sr+1,sr//4)]
  v=clock()
  ev=detect(x)
  w=clock()
  scores.append(np.stack([full]+windows))
  row=dict(id=n,kind=kind,truth=truth,sha256=hashlib.sha256(x.tobytes()).hexdigest(),events=ev,full_ms=(u-t)*1000,window_ms=(v-u)*1000,detect_ms=(w-v)*1000,peak_MiB=p.memory_info().peak_wset/1048576)
  print(json.dumps(row),file=log,flush=True)
  if n%10==0: print(n,flush=True)
np.savez_compressed(R/'scores.npz',scores=np.stack(scores))
