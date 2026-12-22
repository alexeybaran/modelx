"""Additional direct comparison on the same generated classes, including a Python-only control."""
from bench_execution import *
from modelx.export import fast as backend

def run(name):
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        keys = inputs(root, name, COPIES[name])
        prep = {}
        gil = gil_enabled()
        started = perf_counter()
        source = stack.enter_context(closing(mx.read_model(root / name)))
        prep["load_ms"] = 1000 * (perf_counter() - started)
        models = {}
        sys.path.insert(0, str(root))
        stack.callback(sys.path.remove, str(root))
        for engine in ("export","locked"):
            package = "_bench_" + name + "_" + engine
            started = perf_counter()
            source.export(root / package, locked_spaces=["Data"] if engine=="locked" else None)
            written = perf_counter()
            models[engine] = importlib.import_module(package).mx_model
            prep[engine + "_write_ms"] = 1000 * (written - started)
            prep[engine + "_import_ms"] = 1000 * (perf_counter() - written)
            for module in list(sys.modules):
                if module == package or module.startswith(package + "."):
                    stack.callback(sys.modules.pop, module, None)
        started = perf_counter()
        models["fast"] = stack.enter_context(source.execution("fast"))
        prep["fast_ms"] = 1000 * (perf_counter() - started)
        started = perf_counter()
        with source.execution("fast"):
            prep["fast_reentry_ms"] = 1000 * (perf_counter() - started)
        assert type(type(models["fast"].Projection).net_cf).__module__=='modelx.export._fastcache'
        temp = backend.cached
        try:
            backend.cached = None
            models["portable"] = stack.enter_context(source.execution("fast"))
        finally:
            backend.cached = temp
        ref = {}
        cold = {}
        if gil:
            first, cold['live'] = measure(source, range(1), False)
        for engine, model in models.items():
            if gil:
                digest, cold[engine] = measure(model, range(1), False)
                assert digest == first, engine
            for two in ([False] if gil else [False,True]):
                digest,_=measure(model,keys,two)
                if engine=='export':ref[two]=digest
                assert digest==ref[two], engine
        def emit(threads,two,batches,repeats,portable=True):
            order=list(models) if portable else list(models)[:3]
            samples = {engine: [] for engine in order}
            for _ in range(repeats):
                for engine in order:
                    digest, times = measure(models[engine], keys, two, threads, batches)
                    assert digest == ref[two] and gil_enabled() == gil, engine
                    samples[engine].append(times)
                order=order[1:]+order[:1]
            medians = {e: {k: median(t[k] for t in runs) for k in runs[0]}
                       for e, runs in samples.items()}
            row=dict(product=name, points=len(keys), python=platform.python_version(), gil=gil,
                    modelx=mx.__version__, lifelib=lifelib.__version__, numpy=np.__version__,
                    pandas=pd.__version__, threads=threads, batches=batches,repeats=repeats,
                    fast_net_cf='modelx.export._fastcache.Cached',
                    reports=2 if two else 1, sha256=ref[two], prep=prep,
                    cold_first_point=cold, median=medians, samples=samples)
            print(json.dumps(row),flush=True)
        if gil: emit(1,False,1,5)
        else:
            emit(8,False,1,5)
            emit(8,True,1,3,False)
            emit(8,False,3,3,False)
            emit(2,False,1,3,False)
            emit(4,False,1,3,False)
            emit(1,False,1,3,False)
if __name__=='__main__':
    for name in sys.argv[1:] or COPIES:run(name)
