"""One-worker microbenchmarks of the three trusted SEC models. See README for inputs."""
from time import perf_counter as clock
import sys, importlib, json, resource, hashlib
from pathlib import Path
import numpy as np

repo = Path(__file__).resolve().parent
models = ('MYGA_US_SEC','ULSG_US_SEC','VA_US_SEC')
short = {'MYGA_US_SEC':'myga','ULSG_US_SEC':'ulsg','VA_US_SEC':'va'}
sys.path.insert(0,str(repo))

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

def report(model, engine, schema, kind):
    n=schema['points']
    roots=schema['root_list']
    if kind=='grid':
        arr=np.zeros((n,len(roots),schema['T']), dtype='float64')
    else:
        arr=[]
    for i in range(n):
        p=model.Projection[i]
        try:
            if kind=='grid':
                end=p.proj_len()
                assert end==schema['proj_len'][i]
                functions=[(getattr(p,k),tuple(getattr(p,v) if isinstance(v,str) else v for v in args)) for k,*args in roots]
                for t in range(end):
                    for j,(fn,args) in enumerate(functions):
                        arr[i,j,t]=fn(t,*args)
                del functions,fn
            elif kind=='frame':
                arr.append(p.result_cf())
            elif kind=='net':
                arr.append([p.net_cf(t) for t in range(p.proj_len())])
            else:raise ValueError(kind)
        finally:
            if engine=='fast':p.__exit__(None,None,None)
            else:del model.Projection[i]
            del p
    return arr

def get_data(name):
    folder=repo/short[name]
    spec=json.loads((folder/'results.json').read_text())
    spec['root_list']=[spec.get('calls',{}).get(q,[q]) for q in spec['quantities']]
    gold=np.fromfile(folder/'results_shipped.bin','<f8').reshape((spec['points'],len(spec['quantities']),spec['T']))
    return folder,spec,gold

def check(arr,gold):
    assert arr.shape==gold.shape
    d=abs(arr-gold)
    assert np.isfinite(arr).all() and (d<=1e-6+1e-10*abs(gold)).all() and (arr[gold==0]==0).all(),float(d.max())
    return float(d.max()),hashlib.sha256(arr.tobytes()).hexdigest()

def say(**kw):print(json.dumps(kw),flush=True)

def cold(name,mode,rev):
    folder,spec,gold=get_data(name)
    sys.path.insert(0,str(folder))
    pack='export_'+short[name]+str(rev)
    source=folder/name
    t0=clock()
    t_read=t_export=0
    if mode=='build':
        import modelx as mx
        orig=mx.read_model(source)
        first=clock()
        t_read=first-t0
        orig.export(folder/pack)
        t_export=clock()-first
    begin_load=clock()
    if mode=='fast':
        from fast_lifelib import read_model
        model=read_model(source)
    else:
        model=importlib.import_module(pack).mx_model
    t1=clock()
    arr=report(model,mode,spec,'grid')
    t2=clock()
    maxerr,digest=check(arr,gold)
    t3=clock()
    say(name=name,mode=mode,rep=rev,load=t1-begin_load,read=t_read,export=t_export,calc=t2-t1,
        check=t3-t2,total=t3-t0,maxerr=maxerr,digest=digest,rss=rss())

if __name__=='__main__':
    mode,name,tag=sys.argv[1:4]
    cold(name,mode,tag)
