"""Compare disk export and three Fast backends on the same lifelib inputs."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
import gc
import importlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch

import psutil

from bench_execution import COPIES, checksum, gil_enabled, inputs, lifelib, mx, np, pd
from modelx.export import fast

ENGINES = ("export", "fast_c", "fast_python", "direct")
PRODUCTS = (*COPIES, "NestedFallback")


def sample():
    model = mx.new_model("NestedFallback")
    p = model.new_space("Projection", formula="lambda i: None")
    p.pd = pd
    p.new_space("Rates").new_cells("value", "lambda t: i + t")
    p.new_cells("amount", "lambda t=1 + 1: Rates.value(t) * 2")
    p.new_cells("result_cf", "lambda: pd.DataFrame({'amount': list(map(amount, range(24)))})")
    p.new_cells("result_pols", "lambda: pd.DataFrame({'policy': [i]})")
    return model


def stage(root, name, copies):
    if name == "NestedFallback":
        with closing(sample()) as source:
            source.write(root / name)
        return range(24 * (copies or 1))
    return inputs(root, name, copies or COPIES[name])


def millis(start):
    return (perf_counter() - start) * 1000


def reports(item, two):
    return (item.result_cf(), item.result_pols()) if two else (item.result_cf(),)


class NativeControlTranslator(fast._MemoryTranslator):
    @property
    def class_defs(self):
        source = super().class_defs
        if not self.use_slots:
            return source
        lines = ["from modelx.export._fastcache import cached as _native"]
        for space in self.parent.spaces.values():
            cls = fast.SPACE_CLS_PREFIX + fast.normalize(space.name)
            shared = space.fullname in self.locked_spaces
            for name, cell in space.cells.items():
                if cell.is_cached:
                    attr = f"{cls}.{fast.normalize(name)}"
                    lines.append(f"{attr} = _native({cls}, {attr}, {shared!r})")
        return source + "\n" + "\n".join(lines)


def setup(engine, source, root, slots, stack):
    if engine == "export":
        package = "_direct_bench_export"
        started = perf_counter()
        source.export(root / package, use_slots=slots,
                      locked_spaces=["Data"] if "Data" in source.spaces else None)
        write = millis(started)
        sys.path.insert(0, str(root))
        stack.callback(sys.path.remove, str(root))
        started = perf_counter()
        view = importlib.import_module(package).mx_model
        load = millis(started)
        for name in tuple(sys.modules):
            if name == package or name.startswith(package + "."):
                stack.callback(sys.modules.pop, name, None)
        return view, {"write_ms": write, "import_ms": load}

    def build():
        if engine == "direct":
            with source.execution("fast", use_slots=slots) as view:
                return view
        if engine == "fast_c":
            with patch.object(fast, "_MemoryTranslator", NativeControlTranslator):
                return fast._build(source, slots, direct=False)
        return fast._build(source, slots, direct=False)

    fast._MemoryTranslator._transform.cache_clear()
    if engine == "direct":
        fast._method_code.cache_clear()
    started = perf_counter()
    view = build()
    first = millis(started)
    started = perf_counter()
    second = build()
    reentry = millis(started)
    del second

    cell = source.Projection.result_cf
    original = cell.formula.source
    # Change the source text so the translation cache sees a genuine edit.
    # Formulas are defs in the lifelib cases and a lambda in NestedFallback.
    edited = (original.replace("lambda:", "lambda :", 1) if original.startswith("lambda")
              else original.replace("result_cf(", "result_cf( ", 1))
    cell.formula = edited
    assert cell.formula.source != original
    started = perf_counter()
    changed = build()
    edit = millis(started)
    if engine == "direct":
        assert type(changed.Projection)._mx_direct_reason == type(view.Projection)._mx_direct_reason
    cell.formula = original
    return view, {"first_ms": first, "reentry_ms": reentry, "edit_ms": edit}


def coverage(view, key, two):
    called = defaultdict(set)

    def profile(frame, event, arg):
        if event == "call":
            fallback = frame.f_globals.get("__builtins__")
            if isinstance(fallback, fast._FormulaBuiltins):
                called[type(fallback.space)].add(frame.f_code)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        item = view.Projection[key]
        result = reports(item, two)
    finally:
        sys.setprofile(previous)
    del view.Projection[key]
    return result, {
        space_path(space): {
            "cells": len(type(space)._mx_cell_names),
            "direct_bound": len(getattr(type(space), "_mx_formulas", ())),
            "direct_called": sum(spec.code in called[type(space)]
                                 for spec in getattr(type(space), "_mx_formulas", {}).values()),
            "native_cells": sum(uses_native(getattr(type(space), fast.normalize(name)))
                                for name in type(space)._mx_cell_names),
            "reason": type(space)._mx_direct_reason,
            "translated": type(space)._mx_translation_reasons,
        }
        for space in view._mx_walk(skip_self=True)
    }


def uses_native(method):
    while method is not None:
        if type(method).__module__ == "modelx.export._fastcache":
            return True
        method = getattr(method, "__wrapped__", None)
    return False


def space_path(space):
    parts = []
    while space._parent is not None:
        parts.append(space._name)
        space = space._parent
    return ".".join(reversed(parts))


def cold_report(view, key, two):
    started = perf_counter()
    item = view.Projection[key]
    result = reports(item, two)
    cold = millis(started)
    started = perf_counter()
    for _ in range(2_000):
        held = reports(item, two)
    hit = millis(started) * 1000 / 2_000
    expected_identity = all(a is b for a, b in zip(result, held))
    del view.Projection[key]
    return checksum([result]), {"first_ms": cold, "held_us": hit, "held_identity": expected_identity}


def batch(view, keys, two, workers, reused_pool=None, memory=False):
    def project(key):
        return reports(view.Projection[key], two)

    gc.collect()
    if memory:
        process = psutil.Process()
        rss_before = process.memory_info().rss
        rss_peak = [rss_before]
        stop = Event()

        def watch():
            while not stop.wait(.01):
                rss_peak[0] = max(rss_peak[0], process.memory_info().rss)

        sampler = Thread(target=watch)
        sampler.start()
    try:
        started = perf_counter()
        if reused_pool is not None:
            rows = list(reused_pool.map(project, keys))
        elif workers > 1:
            with ThreadPoolExecutor(workers) as pool:
                rows = list(pool.map(project, keys))
        else:
            rows = list(map(project, keys))
        calculated = perf_counter()
        if memory:
            rss_peak[0] = max(rss_peak[0], process.memory_info().rss)
        for key in keys:
            del view.Projection[key]
        deleted = perf_counter()
        gc.collect()
        collected = perf_counter()
    finally:
        if memory:
            stop.set()
            sampler.join()

    digest = checksum(rows)
    del rows
    timing = {
        "calc_ms": (calculated - started) * 1000,
        "delete_ms": (deleted - calculated) * 1000,
        "wall_ms": (deleted - started) * 1000,
        "with_gc_ms": (collected - started) * 1000,
    }
    if memory:
        gc.collect()
        timing.update(rss_before=rss_before, rss_peak=rss_peak[0],
                      rss_retained=process.memory_info().rss)
    return digest, timing


def pool_context(workers, mode):
    if workers > 1 and mode == "reuse":
        return ThreadPoolExecutor(workers)
    return nullcontext()


def run(product, args):
    with ExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory(dir=args.workdir)))
        keys = stage(root, product, args.copies)
        started = perf_counter()
        source = stack.enter_context(closing(mx.read_model(root / product)))
        load = millis(started)
        first_hash, live = cold_report(source, keys[0], args.two_reports)
        views, entries, first = {}, {}, {"live": live}
        full_hash = None
        for engine in args.engines:
            view, entries[engine] = setup(engine, source, root, not args.unslotted, stack)
            views[engine] = view
            digest, first[engine] = cold_report(view, keys[0], args.two_reports)
            assert digest == first_hash, (product, engine, "first point")
            digest, _ = batch(view, keys, args.two_reports, 1)
            if full_hash is None:
                full_hash = digest
            assert digest == full_hash, (product, engine, "warm-up")

        paths = {}
        if "direct" in views:
            # Profile an isolated first point so warmed shared Cells don't
            # mask their formula calls. Profiling is outside measured batches.
            with source.execution("fast", use_slots=not args.unslotted) as probe:
                result, paths = coverage(probe, keys[0], args.two_reports)
                assert checksum([result]) == first_hash
            del result, probe
        wrappers = {engine: type(
            vars(type(view.Projection))["result_cf"]).__module__
            for engine, view in views.items()}
        if "fast_c" in wrappers:
            assert wrappers["fast_c"] == "modelx.export._fastcache", wrappers

        for workers in args.workers:
            for mode in (["serial"] if workers == 1 else args.pools):
                order = list(views)
                samples = {name: [] for name in order}
                with pool_context(workers, mode) as pool:
                    for _ in range(args.repeats):
                        for engine in order:
                            digest, timing = batch(views[engine], keys, args.two_reports,
                                                   workers, pool, args.memory)
                            assert digest == full_hash, (product, engine, workers, mode)
                            assert gil_enabled() == args.gil
                            samples[engine].append(timing)
                        order = order[1:] + order[:1]
                medians = {engine: {key: median(r[key] for r in rows) for key in rows[0]}
                           for engine, rows in samples.items()}
                yield {
                    "product": product, "points": len(keys), "workers": workers,
                    "pool": mode, "reports": 2 if args.two_reports else 1,
                    "first_sha256": first_hash, "portfolio_sha256": full_hash,
                    "read_ms": load, "setup": entries, "first_report": first,
                    "direct_coverage": paths, "wrapper_modules": wrappers,
                    "median": medians, "samples": samples,
                    "python": platform.python_version(), "gil": args.gil,
                    "native_control": "fast_c" in views, "slots": not args.unslotted,
                    "pandas": pd.__version__, "numpy": np.__version__,
                    "lifelib": lifelib.__version__,
                    "cpus": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("products", nargs="*", help=", ".join(PRODUCTS))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--copies", type=int)
    parser.add_argument("--workers", type=int, nargs="+", default=[1])
    parser.add_argument("--pools", nargs="+", choices=["fresh", "reuse"], default=["fresh", "reuse"])
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=list(ENGINES))
    parser.add_argument("--two-reports", action="store_true")
    parser.add_argument("--memory", action="store_true", help="sample process RSS every 10 ms")
    parser.add_argument("--unslotted", action="store_true")
    parser.add_argument("--workdir", type=Path)
    args = parser.parse_args()
    args.gil = gil_enabled()
    if not __debug__ or lifelib.__version__ != "0.17.6":
        parser.error("enable assertions and install lifelib==0.17.6")
    if min(args.repeats, *args.workers, args.copies if args.copies is not None else 1) < 1:
        parser.error("counts must be positive")
    if set(args.products) - set(PRODUCTS):
        parser.error("unknown product")
    if args.gil and max(args.workers) > 1:
        parser.error("parallel scaling requires the GIL to be disabled")
    if "fast_c" in args.engines and (args.unslotted or find_spec("modelx.export._fastcache") is None):
        parser.error("fast_c requires the native extension and slots")
    for product in args.products or PRODUCTS:
        for row in run(product, args):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
