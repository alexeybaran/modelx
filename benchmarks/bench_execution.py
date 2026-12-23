"""Compare modelx execution paths on lifelib 0.17.6. Write one JSON object per product.

Run with CPython 3.12+ from the checkout or an installed wheel. Examples:
    python bench_execution.py --threads 1 --live
    python3.14t bench_execution.py --threads 8 --batches 5 --locked MYGA_US_SEC
Pin BLAS/OpenMP to one thread. All four products use distinct positional keys.
"""
import argparse
import csv
import gc
import hashlib
import importlib
import json
import platform
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path
from statistics import median
from time import perf_counter

import lifelib
import modelx as mx
import numpy as np
import pandas as pd

COPIES = {"MYGA_US_SEC": 3, "ULSG_US_SEC": 4, "VA_US_SEC": 1, "Term_UK_SEC": 3}
gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)


def inputs(root, name, copies):
    lib = Path(lifelib.__file__).parent / "libraries"
    src = next(lib.glob("*/products/*/" + name))
    shutil.copytree(src, root / name)
    for path in src.parent.glob("*.csv"):
        shutil.copyfile(path, root / path.name)

    def replicate(filename, stride=None):
        path = root / filename
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if stride is None:
            stride = len(rows)
            assert [int(row["point_id"]) for row in rows] == list(range(1, stride + 1))
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            for i in range(copies):
                for row in rows:
                    point = dict(row, point_id=int(row["point_id"]) + i * stride)
                    if "policy_id" in point:
                        point["policy_id"] += "-rep" + str(i)
                    writer.writerow(point)
        return stride

    size = replicate("model_point_table_sec.csv")
    if name == "Term_UK_SEC":
        replicate("wop_pipeline_sec.csv", size)  # Keep each point's waiver history.
    return range(size * copies)


def checksum(rows):
    h = hashlib.sha256()
    for i, reports in enumerate(rows):
        for frame in reports:
            values = frame.to_numpy(dtype="<f8")
            assert values.size and np.isfinite(values).all()
            meta = (i, values.shape, frame.columns.tolist(), frame.index.tolist(),
                    frame.columns.names, frame.index.names, frame.dtypes.astype(str).tolist())
            h.update(repr(meta).encode())
            h.update(values.tobytes())
    return h.hexdigest()


def measure(model, keys, two, threads=1, batches=1):
    def project(i):
        p = model.Projection[i]
        return (p.result_cf(), p.result_pols()) if two else (p.result_cf(),)

    gc.collect()
    reports = []
    cleanup = 0
    start = perf_counter()
    for _ in range(batches):
        if threads == 1:
            reports.append(list(map(project, keys)))
        else:
            with ThreadPoolExecutor(threads) as pool:
                reports.append(list(pool.map(project, keys)))
        done = perf_counter()
        for i in keys:  # Never delete while other threads use Projection.
            del model.Projection[i]
        end = perf_counter()
        cleanup += end - done
    gc.collect()
    collected = perf_counter()
    digests = {checksum(rows) for rows in reports}
    assert len(digests) == 1
    ms = 1000 / batches
    return digests.pop(), dict(calc_ms=(end - start - cleanup) * ms, del_ms=cleanup * ms,
                               wall_ms=(end - start) * ms, with_gc_ms=(collected - start) * ms)


def compare(name, args):
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        keys = inputs(root, name, args.copies or COPIES[name])
        prep = {}
        gil = gil_enabled()
        started = perf_counter()
        source = stack.enter_context(closing(mx.read_model(root / name)))
        prep["load_ms"] = 1000 * (perf_counter() - started)
        models = {}
        sys.path.insert(0, str(root))
        stack.callback(sys.path.remove, str(root))
        for engine in (["export", "locked"] if args.locked else ["export"]):
            package = "_bench_" + name + "_" + engine
            started = perf_counter()
            if engine == "locked":
                source.export(root / package, locked_spaces=["Data"])
            else:
                source.export(root / package)
            written = perf_counter()
            models[engine] = importlib.import_module(package).mx_model
            prep[engine + "_write_ms"] = 1000 * (written - started)
            prep[engine + "_import_ms"] = 1000 * (perf_counter() - written)
            for module in list(sys.modules):
                if module == package or module.startswith(package + "."):
                    stack.callback(sys.modules.pop, module, None)

        cold = {}
        if args.live:
            first, cold["live"] = measure(source, range(1), args.two_reports)
        started = perf_counter()
        models["fast"] = stack.enter_context(source.execution("fast"))
        prep["fast_ms"] = 1000 * (perf_counter() - started)
        started = perf_counter()
        with source.execution("fast"):
            prep["fast_reentry_ms"] = 1000 * (perf_counter() - started)
        for engine, model in models.items():
            if args.live:
                digest, cold[engine] = measure(model, range(1), args.two_reports)
                assert digest == first, engine
            # Warm every shared input serially before using the unlocked export.
            digest, _ = measure(model, keys, args.two_reports)
            if engine == "export":
                expected = digest
            assert digest == expected, engine
        order = list(models)
        samples = {engine: [] for engine in order}
        for _ in range(args.repeats):
            for engine in order:
                digest, times = measure(models[engine], keys, args.two_reports,
                                        args.threads, args.batches)
                assert digest == expected and gil_enabled() == gil, engine
                samples[engine].append(times)
            order = order[1:] + order[:1]
        medians = {e: {k: median(t[k] for t in runs) for k in runs[0]}
                   for e, runs in samples.items()}
        wrapper = type(vars(type(models["fast"].Projection)).get("net_cf"))
        return dict(product=name, points=len(keys), python=platform.python_version(), gil=gil,
                    modelx=mx.__version__, lifelib=lifelib.__version__, numpy=np.__version__,
                    pandas=pd.__version__, threads=args.threads, batches=args.batches,
                    fast_net_cf=wrapper.__module__ + "." + wrapper.__name__,
                    reports=2 if args.two_reports else 1, sha256=expected, prep=prep,
                    cold_first_point=cold, median=medians, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option, default in (("threads", 1), ("repeats", 5), ("batches", 1), ("copies", None)):
        parser.add_argument("--" + option, type=int, default=default)
    parser.add_argument("--live", action="store_true", help="compare a cold point with live modelx")
    parser.add_argument("--locked", action="store_true", help="also test export with Data locked")
    parser.add_argument("--two-reports", action="store_true", help="add result_pols to result_cf")
    parser.add_argument("products", nargs="*", help=", ".join(COPIES))
    args = parser.parse_args()
    if not __debug__ or lifelib.__version__ != "0.17.6":
        parser.error("enable assertions and install lifelib==0.17.6")
    if min(args.threads, args.batches, args.repeats, 1 if args.copies is None else args.copies) < 1:
        parser.error("counts must be positive")
    if args.threads > 1 and (gil_enabled() or args.live):
        parser.error("use a free-threaded interpreter with the GIL off and omit --live")
    for product in args.products or COPIES:
        if product not in COPIES:
            parser.error("unknown product " + product)
        print(json.dumps(compare(product, args)), flush=True)
