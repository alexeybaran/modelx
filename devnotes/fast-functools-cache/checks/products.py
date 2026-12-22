"""Validate fresh and held lifelib reports against the upstream export digests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import gc
import json
from pathlib import Path

from bench_execution import gil_enabled, lifelib, mx
from bench import checksum


def run(case, workers, entries):
    name, keys = case["name"], case["keys"]
    path = next((Path(lifelib.__file__).parent / "libraries").glob("*/products/*/" + name))
    with closing(mx.read_model(path)) as source:
        for entry in range(entries):
            with source.execution("fast") as view:
                def project(key):
                    return view.Projection[key].result_cf()

                def batch():
                    if workers == 1:
                        return list(map(project, keys))
                    with ThreadPoolExecutor(workers) as pool:
                        return list(pool.map(project, keys))

                def drop():
                    for key in keys:
                        del view.Projection[key]
                    assert not source.Projection.itemspaces
                    assert not view.Projection._mx_itemspaces

                frames = batch()
                assert all(a is b for a, b in zip(frames, batch(), strict=True))
                drop()
                digest, n = checksum(frames, keys)
                assert (digest, n) == (case["digest"], case["values"]), (name, digest, n)
                again = batch()
                assert all(a is not b for a, b in zip(frames, again, strict=True))
                drop()
                assert checksum(again, keys) == (digest, n)
                assert workers == 1 or not gil_enabled()
                print(json.dumps(dict(name=name, match=True, entry=entry, workers=workers,
                                      gil=gil_enabled(), points=len(keys), values=n,
                                      digest=digest)), flush=True)
                del frames, again
            gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("products", nargs="*")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--entries", type=int, default=1)
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("reference.json").read_text())
    if not __debug__ or lifelib.__version__ != "0.17.6":
        parser.error("enable assertions and install lifelib 0.17.6")
    if args.workers > 1 and gil_enabled():
        parser.error("use a free-threaded build with the GIL disabled")
    if min(args.workers, args.entries) < 1 or set(args.products) - {c["name"] for c in cases}:
        parser.error("use positive counts and products listed in reference.json")
    for case in cases:
        if not args.products or case["name"] in args.products:
            run(case, args.workers, args.entries)
            gc.collect()
