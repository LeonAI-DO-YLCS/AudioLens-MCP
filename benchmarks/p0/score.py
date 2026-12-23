"""Score mapped closed-set and unrestricted top predictions on identical files."""
from pathlib import Path
import numpy as np
import json,csv
from scipy.stats import binomtest
D=Path('.p0')
R=Path('benchmarks/p0')
def rows(p):
 with p.open() as f: return list(csv.DictReader(f))
def write(name,data):
 with (R/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
cats={int(r['target']):r['category'] for r in rows(D/'esc.csv')}
groups={cats[i]:line.split('|') for i,line in enumerate((R/'mapping.txt').read_text().splitlines()) if line!='-'}
assert len(groups)==46
pred={}
report={}
byclass=[dict(category=c) for c in groups]
for m in ['ced','yam']:
 labels=([v for k,v in sorted(json.loads((D/'config.json').read_text())['id2label'].items(),key=lambda t:int(t[0]))] if m=='ced' else [r['display_name'] for r in rows(D/'yam.csv')])
 short=[v.split(',')[0] for v in labels]
 ids=[[short.index(k) for k in ks] for ks in groups.values()]
 assert all(short.count(k)==1 for ks in groups.values() for k in ks)
 trials=[]
 for n in range(1,5):
  base=R/(m+str(n))
  data=rows(base.with_suffix('.csv'))
  scores=np.load(base.with_suffix('.npz'))['scores']
  assert scores.shape==(400,len(labels))
  lookup={r['file']:s for r,s in zip(data,scores)}
  if n==1: ref=lookup
  assert len(lookup)==400 and all(np.allclose(ref[k],v,atol=1e-5) for k,v in lookup.items())
  trials.append(json.loads(base.with_suffix('.json').read_text()))
 truth={r['file']:r['truth'] for r in data}
 files=sorted(k for k in ref if truth[k] in groups)
 assert len(files)==368
 y=np.array([truth[k] for k in files])
 a=np.stack([ref[k] for k in files])
 rank=np.argsort(-np.stack([a[:,idx].max(1) for idx in ids],axis=1),axis=1)
 ranked=np.array(list(groups))[rank]
 top=ranked[:,0]
 raw=a.argmax(1)
 for i,k in enumerate(files):
  row=pred.setdefault(k,dict(file=k,truth=y[i]))
  row[m+'_mapped']=top[i];row[m+'_native']=labels[raw[i]]
 f1=[]
 for row in byclass:
  c=row['category']
  tp=int(((y==c)&(top==c)).sum())
  row[m+'_hits_of_8']=tp
  f1.append(2*tp/((y==c).sum()+(top==c).sum()))
 report[m]=dict(correct=int((top==y).sum()),top3=int((ranked[:,:3]==y[:,None]).any(1).sum()),native_hits=sum(short[i] in groups[c] for i,c in zip(raw,y)),macro_f1=float(np.mean(f1)))
 for key in ['median_ms','p95_ms','mean_ms','peak_MiB','baseline_MiB','loaded_MiB','load_ms','first_ms','rtf']:
  report[m][key]=float(np.median([t[key] for t in trials]))
write('predictions.csv',list(pred.values()))
write('by-class.csv',byclass)
u,v=[sum(r[m+'_mapped']==r['truth'] and r[o+'_mapped']!=r['truth'] for r in pred.values()) for m,o in [('ced','yam'),('yam','ced')]]
report['paired']={'ced_only':u,'yam_only':v,'exact_p':binomtest(u,u+v).pvalue if u+v else 1}
# Resample original Freesound sources as units to preserve within-source dependence.
sources={r['filename']:r['src_file'] for r in rows(D/'esc.csv')}
clusters={}
for k,r in pred.items():
 delta=int(r['ced_mapped']==r['truth'])-int(r['yam_mapped']==r['truth'])
 clusters.setdefault(sources[k],[]).append(delta)
sums=np.array([sum(v) for v in clusters.values()])
counts=np.array([len(v) for v in clusters.values()])
rng=np.random.default_rng(20261223)
samples=rng.integers(len(sums),size=(10000,len(sums)))
gap=100*sums[samples].sum(1)/counts[samples].sum(1)
report['source_bootstrap']=dict(n_sources=len(sums),repeats=10000,gap_pp_95=np.percentile(gap,[2.5,97.5]).tolist())
print(report)
(R/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
