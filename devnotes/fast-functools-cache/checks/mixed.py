"""Numerical probes for all non-country serialized modelx models in lifelib 0.17.6."""
from pathlib import Path
import os,sys,json,hashlib,time,gc,traceback
import lifelib
import modelx as mx
import numpy as np
from importlib.metadata import version

def cases(root):
    return sorted(p.parent.relative_to(root).as_posix() for p in root.rglob('_system.json')
                  if not set(p.relative_to(root).parts)&{'uslib','uklib','krlib','jplib','delib','frlib'})

def probe(m,path):
    lib,name = path.split('/')
    def series(p,fields,times=(0,1,6)):
        return {f'{field}({t})':getattr(p,field)(t) for field in fields for t in times}
    if lib=='annuallife':
        if name=='TradLife_A_EX1':
            return {f'P[{i}].risk_life(0)': m.Projection[i].risk_life(0) for i in [0,100,200]}
        return {f'P[{i}].pv_net_cf(0)':m.Projection[i].pv_net_cf(0) for i in [0,100,200]}
    if lib=='appliedlife':
        return series(m.Run[1].GMXB,['net_cf','premiums','pols_if'])
    if lib=='assets':
        return {'Bonds.market_values()':m.Bonds.market_values(),'Bonds.cashflows_total()':m.Bonds.cashflows_total()}
    if lib=='basiclife':
        p=m.Projection
        if name in ['BasicTerm_S','BasicTerm_SE','BasicTerm_SC']:
            start=int(name!='BasicTerm_SC')
            return {f'P[{i}].{key}':val for i in range(start,start+3)
                    for key,val in series(p[i], ['net_cf','pols_if','premiums'],(0,1,6,12)).items()}
        if name=='BasicTerm_M':
            p.model_point_table=p.model_point_table.iloc[:64].copy()
        return series(p,['net_cf','pols_if','premiums'],(0,1,6,12))
    if lib=='cluster':
        return {f'P[{a},{b}].{key}':val for a,b in [(1,1),(1.5,1.15)]
                for key,val in {**series(m.Projection[a,b],['pols_if','expenses'],(0,)), **series(m.Projection[a,b],['lapse_rate'],(0,6,12))}.items()}
    if lib=='economic' and name.startswith('Basic'):
        p=getattr(m,name[5:])
        return {**series(p,['libor_rate' if name=='BasicLMM' else 'short_rate','disc_factor'],(1,3,6)),
                'P_t_T(6,12)':p.P_t_T(6,12)}
    if lib=='economic':
        return {**series(m.Projection,['premiums','pols_if'],(0,1,6)),
                'ESG.disc_factor(6)':m.ESG.disc_factor(6),'ESG.P_t_T(6,12)':m.ESG.P_t_T(6,12)}
    if lib=='fastlife':
        return {'Projection.PV_NetCashflow(0)':m.Projection.PV_NetCashflow(0)}
    if lib=='ifrs17sim':
        return series(m.OuterProj[1],['CSM','IntAccrCSM','TransServices'],range(6))
    if lib=='nestedlife':
        p=m.OuterProj[171]
        return {**series(p,['PolsSurr'],range(10)), **{f'Inner[{u}].PolsSurr({t})':p.InnerProj[u].PolsSurr(t)
                 for u in range(4) for t in range(u,10)}}
    if lib=='savings':
        p=m.Projection
        if name in ['CashValue_ME_EX1','CashValue_ME_EX2','CashValue_ME_EX4']:
            p.scen_size=64
        if name=='CashValue_ME_EX2':
            p=p[1]
        return series(p,['net_cf','premiums','pols_if'],(0,1,6,12))
    if lib=='simplelife':
        return {f'P[{i}].PV_NetCashflow(0)':m.Projection[i].PV_NetCashflow(0) for i in [1,101,201]}
    if lib=='smithwilson':
        return series(m.SmithWilson,['P','R'],(1,5,10,20,30,50,100))
    if lib=='solvency2':
        return {f'SCR[{t},{i}].SCR_life()':m.SCR_life[t,i].SCR_life() for t in [0,5] for i in [1,101,201]}
    raise KeyError(path)

def digest(values):
    data=hashlib.sha256()
    count=0
    nonzero=0
    for name,val in values.items():
        a=np.asarray(val,dtype='<f8')
        if not np.isfinite(a).all():
            raise ValueError(f'non-finite {name}')
        if not a.size:raise ValueError(f'empty {name}')
        data.update(repr((name,a.shape)).encode())
        data.update(a.tobytes())
        count+=int(a.size)
        nonzero+=int(np.count_nonzero(a))
    if not nonzero:raise ValueError('no nonzero values')
    return {'sha256':data.hexdigest(),'count':count,'nonzero':nonzero,'calls':list(values)}

from contextlib import closing, ExitStack
from tempfile import TemporaryDirectory
import importlib
assert version('lifelib')=='0.17.6'
root=Path(lifelib.__file__).resolve().parent/'libraries'
def calculate(engine, name, folder):
    result = {}
    with ExitStack() as stack:
        try:
            src = stack.enter_context(closing(mx.read_model(folder)))
            if engine=='export':
                pkg='_probe_'+name.replace('/', '_')
                src.export(folder.parent/pkg)
                sys.path.insert(0,str(folder.parent))
                stack.callback(sys.path.pop,0)
                view=importlib.import_module(pkg).mx_model
                for mod in list(sys.modules):
                    if mod == pkg or mod.startswith(pkg+'.'):
                        stack.callback(sys.modules.pop,mod,None)
            elif engine=='fast':
                view=stack.enter_context(src.execution('fast'))
            else:
                view=src
            result['entered']=True
            result.update(digest(probe(view,name)))
        except Exception as e:
            result["error"]=type(e).__name__+": "+str(e)[:230]
    return result
for name in cases(root)[int(sys.argv[1])::int(sys.argv[2])]:
    if len(sys.argv)>3 and name not in sys.argv[3:]:continue
    lib, key=name.split('/')
    with TemporaryDirectory() as temp:
        path=Path(temp)/lib
        lifelib.create(lib,path)
        row=dict(model=name)
        for engine in ('live','fast','export'):
            row[engine]=calculate(engine,name,path/key)
            gc.collect()
        print(json.dumps(row),flush=True)
