"""Compare Fast and disk export on the same lifelib inputs."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
import gc
import hashlib
import importlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import random
import shutil
from statistics import median
import sys
import subprocess
import tracemalloc
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

import psutil

from bench_execution import COPIES, checksum, gil_enabled, inputs, lifelib, mx, np, pd
from modelx.export import fast

ENGINES = ("export", "export_c", "direct")
PRODUCTS = (*COPIES, "NestedFallback")
REFERENCE = (Path(__file__).resolve().parents[1]
             / "devnotes/fast-functools-cache/checks/reference.json")


def sample():
    model = mx.new_model("NestedFallback")
    p = model.new_space("Projection", formula="lambda i: None")
    p.pd = pd
    p.new_space("Rates").new_cells("value", "lambda t: i + t")
    p.new_cells("amount", "lambda t=1 + 1: Rates.value(t) * 2")
    p.new_cells("result_cf", "lambda: pd.DataFrame({'amount': list(map(amount, range(24)))})")
    p.new_cells("result_pols", "lambda: pd.DataFrame({'policy': [i]})")
    return model


def stage(root, name, copies, catalog):
    if name == "NestedFallback":
        with closing(sample()) as source:
            source.write(root / name)
        return range(24 * (copies or 1))
    if name in COPIES and not catalog:
        return inputs(root, name, copies or COPIES[name])
    source = next((Path(lifelib.__file__).parent / "libraries").glob(f"*/products/*/{name}"))
    shutil.copytree(source, root / name)
    for path in source.parent.glob("*.csv"):
        shutil.copyfile(path, root / path.name)
    return catalog[name]


def millis(start):
    return (perf_counter() - start) * 1000


def reports(item, two):
    return (item.result_cf(), item.result_pols()) if two else (item.result_cf(),)


def add_native_control(source, root, locked):
    """Install the optional descriptor before importing a benchmark package."""
    from modelx.export.exporter import SPACE_CLS_PREFIX, SPACE_MODULE, SPACE_PKG_PREFIX, normalize

    pending = [(source, root)]
    while pending:
        parent, folder = pending.pop()
        lines = ["from modelx.export._fastcache import cached as _native"]
        for space in parent.spaces.values():
            cls = SPACE_CLS_PREFIX + normalize(space.name)
            for name, cell in space.cells.items():
                if cell.is_cached:
                    attr = f"{cls}.{normalize(name)}"
                    lines.append(f"{attr} = _native({cls}, {attr}, {space.fullname in locked!r})")
            if space.spaces:
                pending.append((space, folder / (SPACE_PKG_PREFIX + space.name)))
        if len(lines) > 1:
            with (folder / (SPACE_MODULE + ".py")).open("a", encoding="utf-8") as f:
                f.write("\n" + "\n".join(lines) + "\n")


def setup(engine, source, root, slots, stack, key, locked):
    if engine != "direct":
        package = "_direct_bench_" + engine
        out = root / package
        started = perf_counter()
        source.export(out, use_slots=slots, locked_spaces=locked)
        if engine == "export_c":
            add_native_control(source, out, fast.resolve_locked_spaces(source, locked))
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
        with source.execution("fast", use_slots=slots) as view:
            return view

    fast._translated_source.cache_clear()
    fast._lexical_facts.cache_clear()
    fast._method_code.cache_clear()
    fast._item_code.cache_clear()
    fast._item_definition.cache_clear()
    fast._literal_space_defaults.cache_clear()
    started = perf_counter()
    view = build()
    first = millis(started)
    started = perf_counter()
    second = build()
    reentry = millis(started)
    del second

    projection = source.Projection
    cell = projection.result_cf
    original = cell.formula.source
    marker = "benchmark_input"
    while marker in projection.refs or marker in projection.cells or marker in projection.spaces:
        marker += "_"
    setattr(projection, marker, 41)
    try:
        cell.formula = f"lambda: {marker} + 1"
        started = perf_counter()
        changed = build()
        formula_edit = millis(started)
        assert changed.Projection[key].result_cf() == 42
        setattr(projection, marker, 51)
        started = perf_counter()
        changed_input = build()
        input_edit = millis(started)
        assert changed_input.Projection[key].result_cf() == 52
        assert changed.Projection[key].result_cf() == 42
    finally:
        cell.formula = original
        delattr(projection, marker)
    return view, {"first_ms": first, "reentry_ms": reentry,
                  "formula_edit_ms": formula_edit, "input_edit_ms": input_edit}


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
            "space_reason": type(space)._mx_space_reason,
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


def empty_items(view, keys):
    """Measure registry construction separately from formula evaluation."""
    space = view.Projection
    gc.collect()
    started = perf_counter()
    for key in keys:
        space[key]
    elapsed = millis(started)
    for key in keys:
        del space[key]
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        for key in keys:
            space[key]
        retained = tracemalloc.get_traced_memory()[0] - before
        for key in keys:
            del space[key]
        gc.collect()
        collected = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    return {"create_ms": elapsed, "traced_bytes": retained, "after_collect_bytes": collected}


def cold_entries(path, slots, repeats, locked):
    """Time first use in interpreters with no benchmark helper imports."""
    code = """
from contextlib import closing
from pathlib import Path
from time import perf_counter
import importlib
import json
import sys
import tempfile
import modelx as mx

path, engine, slots, *locked = sys.argv[1:]
with closing(mx.read_model(path)) as source, tempfile.TemporaryDirectory() as folder:
    sys.path.insert(0, folder)
    assert 'modelx.export.fast' not in sys.modules
    before = 'libcst' in sys.modules
    started = perf_counter()
    if engine == 'direct':
        with source.execution('fast', use_slots=slots == 'True'):
            elapsed = perf_counter() - started
    else:
        source.export(Path(folder) / 'cold_package', use_slots=slots == 'True', locked_spaces=locked)
        importlib.import_module('cold_package')
        elapsed = perf_counter() - started
    print(json.dumps({'ms': elapsed * 1000, 'cst_before': before,
                      'cst_after': 'libcst' in sys.modules}))
"""
    samples = {"export": [], "direct": []}
    for i in range(repeats):
        for engine in list(samples)[::(-1 if i % 2 else 1)]:
            raw = subprocess.check_output([sys.executable, "-c", code, str(path), engine,
                                           str(slots), *locked])
            samples[engine].append(json.loads(raw))
    return samples


def input_digest(root):
    digest = hashlib.sha256()
    for file in sorted(root.rglob('*')):
        if file.is_file():
            digest.update(file.relative_to(root).as_posix().encode())
            digest.update(file.read_bytes())
    return digest.hexdigest()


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
        keys = stage(root, product, args.copies, args.catalog)
        incoming = input_digest(root)
        started = perf_counter()
        source = stack.enter_context(closing(mx.read_model(root / product)))
        load = millis(started)
        first_hash, live = cold_report(source, keys[0], args.two_reports)
        locked = sorted(s.split('.', 1)[1] for s in fast._shared_spaces(source))
        cold = (cold_entries(root / product, not args.unslotted, args.cold_repeats, locked)
                if args.cold_repeats else {})
        views, entries, first = {}, {}, {"live": live}
        full_hash = None
        for engine in args.engines:
            with closing(mx.read_model(root / product)) as loaded:
                view, entries[engine] = setup(engine, loaded, root, not args.unslotted, stack,
                                              keys[0], locked)
            views[engine] = view
            actual_locks = sorted(space_path(s) for s in view._mx_walk(skip_self=True)
                                  if hasattr(s, "_mx_lock"))
            assert actual_locks == sorted(map(fast.normalize, locked)), (engine, actual_locks, locked)
            digest, first[engine] = cold_report(view, keys[0], args.two_reports)
            assert digest == first_hash, (product, engine, "first point")
            digest, _ = batch(view, keys, args.two_reports, 1)
            if full_hash is None:
                full_hash = digest
            assert digest == full_hash, (product, engine, "warm-up")

        empty = {name: empty_items(view, keys) for name, view in views.items()}
        paths = {}
        if "direct" in views:
            # Profile an isolated first point so warmed shared Cells don't
            # mask their formula calls. Profiling is outside measured batches.
            with source.execution("fast", use_slots=not args.unslotted) as probe:
                result, paths = coverage(probe, keys[0], args.two_reports)
                assert checksum([result]) == first_hash
            del result, probe
        wrappers = {engine: vars(type(view.Projection))["result_cf"]
                    for engine, view in views.items()}
        if "export_c" in wrappers:
            assert uses_native(wrappers["export_c"]), wrappers

        for workers in args.workers:
            for mode in (["serial"] if workers == 1 else args.pools):
                order = list(views)
                random.Random(51).shuffle(order)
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
                    "cold_entries": cold, "empty_items": empty, "input_sha256": incoming,
                    "revision": args.revision, "dirty": args.dirty,
                    "direct_coverage": paths, "locked_spaces": locked,
                    "median": medians, "samples": samples,
                    "python": platform.python_version(), "gil": args.gil,
                    "native_control": "export_c" in views, "slots": not args.unslotted,
                    "pandas": pd.__version__, "numpy": np.__version__,
                    "lifelib": lifelib.__version__,
                    "cpus": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("products", nargs="*", help=", ".join(PRODUCTS))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--copies", type=int)
    parser.add_argument("--catalog", action="store_true", help="use original lifelib product inputs")
    parser.add_argument("--cold-repeats", type=int, default=0, help="fresh interpreters per engine")
    parser.add_argument("--workers", type=int, nargs="+", default=[1])
    parser.add_argument("--pools", nargs="+", choices=["fresh", "reuse"], default=["fresh", "reuse"])
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=["export", "direct"])
    parser.add_argument("--two-reports", action="store_true")
    parser.add_argument("--memory", action="store_true", help="sample process RSS every 10 ms")
    parser.add_argument("--unslotted", action="store_true")
    parser.add_argument("--workdir", type=Path)
    args = parser.parse_args()
    args.gil = gil_enabled()
    repo = Path(__file__).resolve().parent.parent
    args.revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    args.dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo))
    if args.cold_repeats < 0:
        parser.error("cold repetitions must be nonnegative")
    if not __debug__ or lifelib.__version__ != "0.17.6":
        parser.error("enable assertions and install lifelib==0.17.6")
    if min(args.repeats, *args.workers, args.copies if args.copies is not None else 1) < 1:
        parser.error("counts must be positive")
    args.catalog = ({row["name"]: row["keys"] for row in json.loads(REFERENCE.read_text())}
                    if args.catalog else {})
    if args.catalog and args.copies:
        parser.error("--catalog uses the original policy rows")
    available = tuple(args.catalog) or PRODUCTS
    if set(args.products) - set(available):
        parser.error("unknown product")
    if args.gil and max(args.workers) > 1:
        parser.error("parallel scaling requires the GIL to be disabled")
    if "export_c" in args.engines and (args.unslotted or find_spec("modelx.export._fastcache") is None):
        parser.error("export_c requires slots and the historical native extension from commit 24de242")
    for product in args.products or available:
        for row in run(product, args):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
