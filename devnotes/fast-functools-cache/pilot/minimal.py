"""A stand-alone Python control using only the standard library."""
from concurrent.futures import ThreadPoolExecutor
import gc,sys,sysconfig,threading,time,json
from types import FunctionType

def formula(k=2):return k+1

def trial(count, setter):
    gate=threading.Barrier(count)
    def create(_):
        gate.wait()
        acc=0
        env={}
        for i in range(1600):
            fn=FunctionType(formula.__code__, env,'formula', formula.__defaults__)
            if setter:
                fn.__kwdefaults__=formula.__kwdefaults__
            acc+=fn()
        return acc
    gc.collect()
    t=time.perf_counter_ns()
    with ThreadPoolExecutor(max_workers=count) as pool:
        assert sum(pool.map(create,range(count)))==count*1600*3
    return (time.perf_counter_ns()-t)/1e6

gil=sys._is_gil_enabled()
assert gil!=bool(sysconfig.get_config_var('Py_GIL_DISABLED')) and 'modelx' not in sys.modules
for workers in [1,8]:
    for i in range(-1,5):
        for setter in [i%2==0,i%2!=0]:
            print(json.dumps(dict(gil=gil,py=sys.version.split()[0],workers=workers,trial=i,write=setter,
                                  calls=workers*1600,wall_ms=trial(workers,setter))),flush=True)
