import numpy as np,json,csv
from pathlib import Path
R=Path('benchmarks/p11')
P=Path('benchmarks/p1')
rows=list(map(json.loads,(P/'predictions.jsonl').read_text().splitlines()))
data=np.load(R/'scores.npz')
labels=[x['display_name'].split(',')[0] for x in csv.DictReader(open('.p11/labels.csv',encoding='utf-8-sig'))]
ced=json.loads(Path('.p0/config.json').read_text())['id2label']
cats={r['category']:int(r['target']) for r in csv.DictReader(open('.p0/esc.csv'))}
names=sorted(set(c for x in rows for c in x['truth']))
ids={c:[labels.index(k) for k in Path('benchmarks/p0/mapping.txt').read_text().splitlines()[cats[c]].split('|')] for c in names}
assert all(ced[str(i)].split(',')[0]==labels[i] for group in ids.values() for i in group)
assert np.isfinite(data['frames']).all()
print(data['frames'].shape,ids)
for x,c,f in zip(rows,data['clips'],data['frames'],strict=True):
 top=sorted(names,key=lambda k:-c[ids[k]].max())[:2]
 x['win']=top
 x['gated']=[k for k in top if c[ids[k]].max()>=.1]
 x['pred']={}
 for k in top:
  y=f[:,ids[k]].max(1)
  t=int(np.argmax(y>=.5*y.max()))*.01
  x['pred'][k]=t
def summarize(g):
 d={'n':len(g),'exact':sum(set(x['win'])==set(x['truth']) for x in g),'gated_exact':sum(set(x['gated'])==set(x['truth']) for x in g),'extra':sum(len(set(x['gated'])-set(x['truth'])) for x in g)}
 errors=[[abs(x['pred'][k]-v) for k,v in x['truth'].items() if k in x['pred']] for x in g]
 a=np.array(sum(errors,[]))*1000
 d.update(hits=len(a),strict=sum(len(e)==2 and max(e)<=.100001 for e in errors))
 if len(a):
  d.update(median=np.median(a),mae=a.mean(),p90=np.percentile(a,90))
  for t in (100,250,500):d[str(t)]=int(sum(a<=t+.001))
 return d
result={k:summarize(g) for k,g in [('active',[x for x in rows if x['active_ms']]),('pairs',rows[:64]),('solo',rows[64:80]),('silence',rows[80:])]}
print(result)
(R/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
(R/'predictions.jsonl').write_text(''.join(json.dumps({k:x[k] for k in ['id','truth','win','pred','gated','active_ms']})+'\n' for x in rows))
