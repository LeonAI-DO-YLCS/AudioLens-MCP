"""Evaluate cached predictions. No network or inference required."""
from pathlib import Path
import csv,json
import numpy as np
R=Path('benchmarks/p1')
runs=[json.loads(s) for s in (R/'runs.jsonl').read_text().splitlines()]
scores=np.load(R/'scores.npz')['scores']
assert scores.shape==(len(runs),14,527) and len(runs)==81 and np.isfinite(scores).all()
labels=json.loads(Path('.p0/config.json').read_text())['id2label']
short=[labels[str(i)].split(',')[0] for i in range(527)]
cats={r['category']:int(r['target']) for r in csv.DictReader(open('.p0/esc.csv'))}
mapping=Path('benchmarks/p0/mapping.txt').read_text().splitlines()
names=sorted({s['label'] for r in runs for s in r['truth']})
assert len(names)==8
idx=[[short.index(k) for k in mapping[cats[c]].split('|')] for c in names]
def active(s):
 x=np.load(Path('.p0')/(s['file']+'.npy'))
 y=np.sqrt((x.reshape(-1,160)**2).mean(1))
 mask=np.zeros(400,bool)
 a,b,i=[round(s[k]*100) for k in ['start','end','offset']]
 mask[a:b]=y[i:i+b-a]>=y.max()*.1
 return mask
rows=[]
for n,r in enumerate(runs):
 assert r['id']==n
 truth={s['label']:s['start'] for s in r['truth']}
 starts=sorted(e['start_s'] for e in r['events'])
 v=np.stack([scores[n][:,ii].max(1) for ii in idx],axis=1)
 peak=v[1:].max(0)
 def select(arr):return [names[i] for i in np.argsort(-arr)[:2]]
 full=select(v[0]);win=select(peak)
 gated=[c for c in win if peak[names.index(c)]>=.1]
 pred={}
 for c in win:
  j=names.index(c)
  t=.5+.25*int(np.argmax(v[1:,j]>=.5*peak[j]))
  near=min(starts,key=lambda a:abs(t-a),default=t)
  pred[c]=[t,near if abs(t-near)<=.3500001 else t]
 mix=r['kind']=='mix'
 overlap=int(np.logical_and(*map(active,r['truth'])).sum())*10 if mix else 0
 rows.append(dict(id=n,kind=r['kind'],truth=truth,full=full,win=win,gated=gated,pred=pred,active_ms=overlap,
 gap=round(max(truth.values())-min(truth.values()),2) if mix else None,db=r['truth'][-1]['db'] if mix else None))
def metrics(group):
 total=sum(len(x['truth']) for x in group)
 res={'n':len(group)}
 for method in ['full','win','gated']:
  hits=sum(len(set(x[method])&set(x['truth'])) for x in group)
  res[method]=dict(exact=sum(set(x[method])==set(x['truth']) for x in group),hits=hits,extra=sum(len(x[method]) for x in group)-hits,miss=total-hits)
 for j,key in enumerate(['grid','snap']):
  err=[[abs(x['pred'][c][j]-t) for c,t in x['truth'].items() if c in x['win']] for x in group]
  a=np.array(sum(err,[]))*1000
  if len(a):
   res[key]=dict(median=float(np.median(a)),mae=float(a.mean()),p90=float(np.percentile(a,90)),strict=sum(len(e)==2 and max(e)<=.100001 for e in err))
   for tol in [100,250,500]:
    tp=int((a<=tol+.001).sum())
    res[key][str(tol)]=dict(tp=tp,f1=2*tp/(2*len(group)+total))
 return res
mix=rows[:64]
out={'all_pairs':metrics(mix),'solo':metrics(rows[64:80])['gated'],'silence':rows[-1]['gated'],'active_pairs':metrics([x for x in mix if x['active_ms']>0])}
for field in ['gap','db']:
 for val in sorted({x[field] for x in mix}):
  out[field+str(val)]=metrics([x for x in mix if x[field]==val])
for k in ['full_ms','window_ms','detect_ms','combined_ms']:
 times=[r[k] if k in r else r['window_ms']+r['detect_ms'] for r in runs]
 out[k]=np.percentile(times,[50,95]).tolist()
out['peak_MiB']=max(r['peak_MiB'] for r in runs)
(R/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
(R/'predictions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
print(out['all_pairs'],out['solo'],out['silence'],out['active_pairs']['n'])
for k,v in out.items():
 if k.startswith(('gap','db')): print(k,v['win']['exact'],v['grid']['100'],v['snap']['100'])
 if k.endswith(('ms','MiB')):print(k,v)
