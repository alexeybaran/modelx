"""Cross-check eight workers, with and without reusing a pool between batches.

Use an installed candidate, with its benchmarks directory on PYTHONPATH.
Run with CPython 3.14t, GIL disabled, and one BLAS/OpenMP thread.
"""
import contextlib
from bench_execution import *
from modelx.export import fast as backend

assert lifelib.__version__ == '0.17.6' and not gil_enabled() and backend.cached is not None
def sample(m, keys, pool):
    def compute(i):
        return (m.Projection[i].result_cf(),)
    gc.collect()
    start = perf_counter()
    with contextlib.nullcontext(pool) if pool else ThreadPoolExecutor(8) as workers:
        reports = list(workers.map(compute, keys))
    for k in keys:
        del m.Projection[k]
    wall = (perf_counter() - start) * 1000
    return wall, checksum(reports)

def run(name):
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        keys = inputs(root, name, COPIES[name])
        source = stack.enter_context(closing(mx.read_model(root / name)))
        package = "_pool_control_" + name
        sys.path.insert(0, str(root))
        stack.callback(sys.path.remove, str(root))
        models = {}
        source.export(root / package)
        models['export'] = importlib.import_module(package).mx_model
        models['fast'] = stack.enter_context(source.execution("fast"))
        assert type(type(models['fast'].Projection).net_cf).__module__=='modelx.export._fastcache'
        temp, backend.cached = backend.cached, None
        try:
            models['portable'] = stack.enter_context(source.execution("fast"))
        finally:
            backend.cached = temp
        expected, _ = measure(models['export'], keys, False)
        for m in models.values():
            assert measure(m, keys, False)[0] == expected
        pool = stack.enter_context(ThreadPoolExecutor(8))
        for m in models.values():
            assert sample(m, keys, pool)[1] == expected
        schedule = [(e, kind) for e in models for kind in ('new','reused')]
        samples = {e: {'new':[], 'reused':[]} for e in models}
        for rep in range(12):
            for e, kind in schedule:
                ms, digest = sample(models[e], keys, pool if kind == 'reused' else None)
                assert digest==expected and not gil_enabled()
                samples[e][kind].append(ms)
            schedule = schedule[1:] + schedule[:1]
        print(json.dumps(dict(product=name, points=len(keys), threads=8, gil=gil_enabled(),
              sha256=expected, samples=samples, median={e:{k:median(l) for k,l in z.items()} for e,z in samples.items()})), flush=True)
if __name__ == '__main__':
    for name in sys.argv[1:] or COPIES:
        run(name)
