# Implement direct formula caching in modelx Fast

Start from this tree. Read [the design notes and evidence](README.md) and [the pilot](pilot/fast_lifelib.py).

Implement a generic path inside `model.execution("fast")` that binds eligible Python formula code objects directly to each Space or ItemSpace namespace with `types.FunctionType`. Publish each cached formula through one `functools.cache` wrapper so recursive and sibling calls bypass generated methods. Skip formula translation for eligible cases. Preserve the export-style API, uncached Cells, equivalent argument keys, aliases, lifetimes, snapshot isolation and free-threaded safety. Reuse the current Fast implementation for unsupported cases. Keep its native cache available. No model-specific logic or new public switches.

Run regression and lifelib checks. Compare live modelx, disk export, current Fast C/Python and the new path on matched inputs. Report actual path coverage, output hashes, setup, warm execution, memory and scaling. Recommend defaults from the results. Deliver a small reviewed diff, tests and reproducible benchmarks.
