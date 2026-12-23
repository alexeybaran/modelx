"""Compare the historical three-layout pilot to export and Fast on public lifelib inputs."""
import argparse
from contextlib import ExitStack, closing
import importlib
import json
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter

from bench_execution import inputs, measure, gil_enabled, lifelib, mx, pd, np
from fast_lifelib import from_modelx

PRODUCTS = ("MYGA_US_SEC", "ULSG_US_SEC", "VA_US_SEC")


class FreshItems:
    """Bridge only the lifecycle used by bench_execution.measure (one report per key)."""
    def __init__(self, space):
        self.space = space

    def __getitem__(self, key):
        return self.space[key]

    def __delitem__(self, key):
        # Pilot items are unregistered. Drop unreachable cycles at measure's common final GC.
        pass


def compare(name, repeats, copies):
    with ExitStack() as stack:
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        keys = inputs(folder, name, copies)
        t0 = perf_counter()
        source = stack.enter_context(closing(mx.read_model(folder / name)))
        t1 = perf_counter()
        direct = from_modelx(source)
        t2 = perf_counter()
        direct.Projection = FreshItems(direct.Projection)
        package = "_pilot_" + name
        sys.path.insert(0, str(folder))
        stack.callback(sys.path.pop, 0)
        source.export(folder / package)
        t3 = perf_counter()
        exported = importlib.import_module(package).mx_model
        t4 = perf_counter()
        fast = stack.enter_context(source.execution("fast"))
        t5 = perf_counter()
        engines = {"export": exported, "fast": fast, "pilot": direct}
        order = list(engines)
        samples = {engine: [] for engine in engines}
        expected = None
        for turn in range(repeats + 1):
            for engine in order:
                digest, times = measure(engines[engine], keys, False)
                if expected is None:
                    expected = digest
                assert digest == expected, (name, engine, digest, expected)
                if turn:
                    samples[engine].append(times)
            if turn:
                order = order[1:] + order[:1]
        return dict(product=name, points=len(keys), python=platform.python_version(),
                    modelx=mx.__version__, pandas=pd.__version__, numpy=np.__version__,
                    lifelib=lifelib.__version__, gil=gil_enabled(), sha256=expected,
                    fast_wrapper=type(vars(type(fast.Projection)).get("net_cf")).__module__,
                    prep_ms=dict(read=(t1-t0)*1000, bind=(t2-t1)*1000, export=(t3-t2)*1000,
                                 import_package=(t4-t3)*1000, fast=(t5-t4)*1000),
                    samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--copies", type=int, default=1)
    parser.add_argument("products", nargs="*")
    args = parser.parse_args()
    if not __debug__ or not gil_enabled() or lifelib.__version__ != "0.17.6":
        parser.error("use GIL-on Python with assertions and lifelib 0.17.6")
    if min(args.repeats, args.copies) < 1 or set(args.products) - set(PRODUCTS):
        parser.error("use positive counts and choose from " + ", ".join(PRODUCTS))
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
    for product in args.products or PRODUCTS:
        print(json.dumps(compare(product, args.repeats, args.copies)), flush=True)
