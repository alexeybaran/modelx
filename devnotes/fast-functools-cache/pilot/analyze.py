"""Recompute the summary from the included individual measurements. Uses only Python's standard library."""
from statistics import median as med
from pathlib import Path
import csv, json
from itertools import chain
here=Path(__file__).resolve().parent
def read(n):
    return [json.loads(s) for s in (here/n).read_text().splitlines() if s]
def summarize():
    cold=read('cold.jsonl')
    warm=read('warm.jsonl')
    bind=read('bind.jsonl')
    collect=read('collect.jsonl')
    rows=[]
    for name in ['MYGA_US_SEC','ULSG_US_SEC','VA_US_SEC']:
        c=[x for x in cold if x['name']==name]
        b=[x for x in bind if x['name']==name and x['iteration']>=0]
        g=[x for x in warm if x['name']==name and x['kind']=='grid']
        assert len(c)==9 and len(b)==3
        assert len({x['digest'] for x in chain(c,b)} | {x['fast']['digest'] for x in g})==1
        for mode,stat in [('build','total'),('build','export'),('prepared','total'),('fast','total')]:
            values=[x[stat] for x in c if x['mode']==mode]
            assert len(values)==3
            rows.append([name,mode,stat,len(values),med(values),min(values),max(values)])
        for stat in ['bind','total']:
            values=[x[stat] for x in b]
            rows.append([name,'from_modelx',stat,len(values),med(values),min(values),max(values)])
        for label,kind,n,src in [('grid','grid',8,warm),('frame','frame',4,warm),('collect','grid',8,collect)]:
            group=[x for x in src if x['name']==name and x['kind']==kind]
            seq=[x for x in group if x['iteration']>=0]
            assert len(group)==n+1
            if kind=='grid':assert all(x['fast']['digest']==c[0]['digest'] for x in group)
            assert len(seq)==n
            assert len({x['fast']['digest'] for x in seq})==1
            assert all(x['fast']['digest']==x['export']['digest'] and x['fast']['count']==x['export']['count'] for x in seq)
            t={}
            for mode in ('fast','export'):
                assert sum(x['first']==mode for x in seq)==n//2
                values=[x[mode]['elapsed'] for x in seq]
                t[mode]=med(values)
                rows.append([name,mode,label+'_seconds',n,med(values),min(values),max(values)])
            ratio=[x['export']['elapsed']/x['fast']['elapsed'] for x in seq]
            print(name,label,'median time, ms',round(1000*t['fast'],2),round(1000*t['export'],2),
                  'export/fast',round(t['export']/t['fast'],3),'median of pair ratios',round(med(ratio),3),
                  'Fast wins',sum(v>1 for v in ratio),'of',n,
                  'peak MiB (Fast, export)',[round(max(x[k]['peak_rss'] for x in group),1) for k in ('fast','export')])
    with (here/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f, lineterminator='\n')
        writer.writerow(['model','route','measurement_seconds','runs','median','min','max'])
        writer.writerows(rows)
if __name__=='__main__':summarize()
