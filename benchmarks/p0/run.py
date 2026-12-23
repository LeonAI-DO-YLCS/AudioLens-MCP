"""Run one fresh CPU process per model and trial from repository root."""
import os,sys,time,json,csv,random
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
D=Path('.p0')
R=Path('benchmarks/p0')
rows=[r for r in csv.DictReader((D/'esc.csv').open()) if r['fold']=='1']
assert len(rows)==400
model=sys.argv[1]
if model=='decode':
 import soundfile as sf
 from scipy.signal import resample_poly
 for r in rows:
  x,sr=sf.read(D/r['filename'],dtype='float32')
  assert sr==44100 and x.ndim==1
  y=resample_poly(x,160,441)
  assert y.shape==(80000,)
  np.save(D/(r['filename']+'.npy'),y)
 sys.exit()
import psutil,onnxruntime as ort
trial=int(sys.argv[2])
random.Random(2026+trial).shuffle(rows)
proc=psutil.Process()
def rss():
 return proc.memory_info().rss/1048576
base=rss()
opt=ort.SessionOptions()
opt.intra_op_num_threads=4
opt.inter_op_num_threads=1
opt.add_session_config_entry('session.intra_op.allow_spinning','0')
clock=time.perf_counter
t=clock()
sess=ort.InferenceSession(str(D/(model+'.onnx')),sess_options=opt,providers=['CPUExecutionProvider'])
load=(clock()-t)*1000
assert sess.get_providers()==['CPUExecutionProvider']
loaded=rss()
out=sess.get_outputs()[0].name
def infer(x):
 a=sess.run([out],{'waveform':x if model=='yam' else x[None,:]})[0]
 return a.mean(axis=0)
def read(r):
 return np.load(D/(r['filename']+'.npy'))
x=read(rows[0])
t=clock()
infer(x)
first=(clock()-t)*1000
for r in rows[:5]: infer(read(r))
scores=[]
times=[]
for r in rows:
 x=read(r)
 t=clock()
 a=infer(x)
 ms=(clock()-t)*1000
 assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1
 scores.append(a)
 times.append([r['filename'],r['category'],ms,rss()])
peak=proc.memory_info().peak_wset/1048576
prefix=model+str(trial)
with (R/(prefix+'.csv')).open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['file','truth','ms','rss_MiB']);w.writerows(times)
np.savez_compressed(R/(prefix+'.npz'),scores=np.array(scores))
m=np.array([i[2] for i in times])
stats=dict(model=model,trial=trial,provider=sess.get_providers(),threads=4,load_ms=load,first_ms=first,baseline_MiB=base,loaded_MiB=loaded,peak_MiB=peak,median_ms=np.median(m),p95_ms=np.percentile(m,95),mean_ms=m.mean(),rtf=m.mean()/5000)
(R/(prefix+'.json')).write_text(json.dumps(stats,indent=2)+'\n')
print(stats,flush=True)
