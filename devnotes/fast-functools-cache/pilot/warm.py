"""Interleaved trials in two isolated interpreters pinned to one logical CPU."""
from compare import get_data, check, report, say, short, clock, rss, models
import gc, hashlib, sys, json, importlib, subprocess, numpy as np
from pathlib import Path

def child(name,mode,cleanup="auto"):
    folder,spec,gold=get_data(name)
    sys.path.insert(0,str(folder))
    if mode=='fast':
        from fast_lifelib import read_model
        model=read_model(folder/name)
    else:
        model=importlib.import_module('export_'+short[name]+'0').mx_model
    say(status='ok')
    for s in sys.stdin:
        kind=s.strip()
        if kind=='frame' and name=='VA_US_SEC':sys.setrecursionlimit(10000)
        if not kind:break
        start=clock()
        a=report(model,mode,spec,kind)
        if cleanup=="collect":gc.collect()
        elapsed=clock()-start
        if kind=='grid':
            error,digest=check(a,gold)
            count=a.size
        elif kind=='frame':
            h=hashlib.sha256()
            count=0
            for df in a:
                h.update(repr((df.columns.tolist(),df.index.tolist(),df.dtypes.astype(str).to_list())).encode())
                values=df.to_numpy(dtype=np.float64)
                count+=values.size
                assert np.isfinite(values).all()
                h.update(values.tobytes())
            digest=h.hexdigest()
        else: raise ValueError(kind)
        del a
        say(elapsed=elapsed,digest=digest,count=count,peak_rss=rss())

def series(name,cleanup="auto"):
    workers={}
    try:
        for mode in ('fast','export'):
            w=subprocess.Popen([sys.executable,'-u',__file__,name,mode,cleanup],stdout=subprocess.PIPE,stdin=subprocess.PIPE,text=True)
            workers[mode]=w
            assert json.loads(w.stdout.readline())['status']=='ok'
        tests=[('grid',8)] if cleanup=='collect' else [('grid',8),('frame',4)]
        for kind,n in tests:
            for i in range(-1,n):
                order=('fast','export') if i%4 in (0,3) else ('export','fast')
                samples={}
                for mode in order:
                    w=workers[mode]
                    print(kind,file=w.stdin,flush=True)
                    samples[mode]=json.loads(w.stdout.readline())
                assert samples['fast']['count']==samples['export']['count']
                assert samples['fast']['digest']==samples['export']['digest']
                say(name=name,kind=kind,iteration=i,first=order[0],**samples)
    finally:
        for w in workers.values():
            w.stdin.close()
            w.wait()

if __name__=='__main__':
    if len(sys.argv)==4:child(*sys.argv[1:])
    else:
        cleanup=sys.argv[1] if len(sys.argv)>1 else 'auto'
        assert cleanup in ('auto','collect')
        for name in models:series(name,cleanup)
