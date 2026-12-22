"""One-time conversion of already-open, unevaluated SEC models for Python calculation."""
from compare import get_data, check, report, say, short, clock, models
import modelx as mx
from fast_lifelib import from_modelx
for name in models:
    folder,spec,gold=get_data(name)
    orig=mx.read_model(folder/name)
    try:
        for i in range(4):
            t=clock()
            m=from_modelx(orig)
            bound=clock()
            result=report(m,'fast',spec,'grid')
            calc=clock()
            maxerr,digest=check(result,gold)
            end=clock()
            say(name=name,iteration=i-1,bind=bound-t,calc=calc-bound,total=end-t,digest=digest)
            del m,result
    finally:
        orig.close()
