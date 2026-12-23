# Exploratory follow-up, designed after the primary analysis. Reuse frozen scores.
from score import runs,rows,scores,idx,names,metrics,R,np,json
results=[]
for n,(r,row) in enumerate(zip(runs,rows)):
 if row['kind']!='mix': continue
 starts=sorted(e['start_s'] for e in r['events'])
 v=np.stack([scores[n][1:,ii].max(1) for ii in idx],axis=1)
 pred={}
 for c in row['full']:
  a=v[:,names.index(c)]
  i=int(np.argmax(a>=.5*a.max()))
  # The first active window is left-censored. For later crossings
  # consider the midpoint of newly added audio in the 250 ms hop.
  t=.5 if i==0 else i*.25+.875
  near=min(starts,key=lambda s:abs(s-t),default=t)
  if i==0 and starts and starts[0]<=1: aligned=starts[0]
  else: aligned=near if abs(near-t)<=.350001 else t
  pred[c]=[t,aligned]
 times=sorted(set(row['truth'].values()))
 candidates=[min([abs(t-s) for s in starts],default=4.) for t in times]
 results.append(dict(row,win=row['full'],pred=pred,candidate_errors=candidates,n_candidates=len(starts)))
def summarize(items):
 stats=metrics(items)
 err=sum([x['candidate_errors'] for x in items],[])
 return dict(n=len(items),grid=stats['grid'],snap=stats['snap'],references=len(err),near_100=sum(e<=.100001 for e in err),candidates=sum(x['n_candidates'] for x in items))
summary={k:summarize(g) for k,g in [('all',results),('overlap',[x for x in results if x['active_ms']]),('same_start',[x for x in results if not x['gap']]),('staggered',[x for x in results if x['gap']])]}
(R/'exploratory.json').write_text(json.dumps(summary,indent=2)+'\n')
(R/'exploratory_predictions.jsonl').write_text(''.join(json.dumps(dict(id=x['id'],times=x['pred']))+'\n' for x in results))
print(summary['overlap'],summary['all'])
print(summary['same_start']['snap']['strict'],summary['staggered']['snap']['strict'])
