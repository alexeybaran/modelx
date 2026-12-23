# Direct formula caching for modelx Fast

[Copy the implementation prompt](PROMPT.md) · [Existing proposal](https://github.com/fumitoh/modelx/discussions/321) · [Fast baseline](https://github.com/alexeybaran/modelx/commit/98f8f69a7eba2a7d0fe6f5a0a83c1abed076a2ca) · [Reproduce the checks](RUN.md)

**Question.** Can we reduce first-entry time and the cost of calls between formulas while keeping the same exported-model interface?

```python
with model.execution("fast") as fast:
    p = fast.Projection[i]
    cashflows = p.result_cf()
    policies = p.result_pols()
    del fast.Projection[i]
```

These notes preserve the original class-based handoff and the standalone experiment. The current runtime uses shared reference rules, in-memory Space layouts and on-demand Python caches. See [RUN.md](RUN.md) for current and historical commands.

## Where to start

- [Original Fast](https://github.com/alexeybaran/modelx/blob/98f8f69a7eba2a7d0fe6f5a0a83c1abed076a2ca/modelx/export/fast.py) uses `_build`, `_classes` and `_MemoryTranslator` to generate and compile export-style Python classes in memory. A bounded translation cache helps re-entry. The optional [C descriptor](https://github.com/alexeybaran/modelx/blob/24de24203c6dd38d51c71eba1fbd66a033c9775d/modelx/export/_fastcache.c) accelerates eligible slotted methods using their existing stores. The portable path uses generated Python wrappers. Formula arithmetic stays in Python.
- [Pilot](pilot/fast_lifelib.py) shows `from_modelx` and `_bind`. Build one globals dictionary for each instance. Populate parameters and detached references, rebind formula code objects to it, then install callables under their original names before any evaluation. A formula calling `net_cf(t)` resolves the cached callable directly. Retain the public Space facade as needed. Avoid running the full translator first.
- The pilot is limited to three trusted layouts. It creates a fresh projection on every access and clears the dictionary on exit. Those shortcuts invalidate held references. Use the open model, effective formulas and the existing ItemSpace registry. Leave the folder parser, product names and destructive cleanup in the experiment.
- Keep the selection internal. Make a conservative eligibility decision before execution. When bindings or semantics cannot be preserved, use the existing class path and identify the reason in benchmark output. Never catch a formula exception to retry the computation on another backend. The original class path used a native default. Avoid two result caches for a Cell or a class-level cache retaining every `self`.

## Compatibility checks

1. **Calls.** Cache only cached Cells. Preserve zero-argument and recursive calls, default values, keyword order, equivalent numeric keys, signatures, errors, retries and cached `None`. Plain `functools.cache` can split `f(1)`, `f(1.0)` and `f(x=1)`. Normalize equivalent calls before lookup or use a compatible fallback. Check [keys.py](checks/keys.py) and the [historical native tests](https://github.com/alexeybaran/modelx/blob/24de24203c6dd38d51c71eba1fbd66a033c9775d/modelx/tests/export/test_native_cache.py). Include calls made inside formulas.
2. **Ownership.** Repeated lookups return the same ItemSpace. Deletion detaches the key. Existing aliases and held methods remain usable, even after context exit. A fresh lookup gets fresh caches. Verify that unreachable function/globals cycles are collectible and repeated batches have bounded memory. Check both slot settings.
3. **Model semantics.** Preserve nested and inherited Spaces, relative Cells references, `_cells`, paths, macros and aliases in copied input data. Re-enter after input or formula edits. Existing views keep their snapshots and the live dependency graph stays untouched. Guard unsupported closures and binding patterns explicitly. See [Fast tests](../../modelx/tests/export/test_fast.py) and [export translation](../../modelx/export/exporter.py).
4. **Concurrency.** Keep automatic shared-space detection and the shared reentrant lock across lookup, computation and publication where a shared miss must run once. A thread-safe cache alone allows concurrent duplicate misses. On GIL-off builds, preserve per-thread pandas materialization for both shared results and input references. Never cache the first worker's materialized table globally. Use distinct independent keys per worker and join before deletion. No Fast lock list, map API or new collection API.
5. **Performance.** Keep direct positional hits cheap. Avoid writing `__kwdefaults__` when absent. In a [standalone control](pilot/minimal.py), 12,800 function creations across eight GIL-off workers took [527 ms with that redundant assignment and 6.75 ms without](pilot/minimal.csv). This measures function creation only. Preserve real keyword-only defaults or fall back.

## Evidence and limits

### Public lifelib replay

The [standalone prototype](pilot/fast_lifelib.py) matched both engines and all three saved export digests in a [six-repeat replay](pilot/public.jsonl) with CPython 3.14.11, lifelib 0.17.6, pandas 3.0.6 and the GIL enabled. Warm figures are median portfolio times in ms, excluding final explicit GC. Bind is a single observation after model read.

| SEC product | Policies | Pilot bind | Pilot warm | Export warm | Fast C warm |
|---|---:|---:|---:|---:|---:|
| MYGA | 14 | 18.3 | 612 | 640 | 586 |
| ULSG | 9 | 1.4 | 669 | 547 | 462 |
| VA | 23 | 1.4 | 2,702 | 1,716 | 1,986 |

Binding was cheap. Warm execution showed no consistent advantage. The shared host was noisy, with VA pilot times ranging from 1.6 to 11.0 seconds. The replay lets the common GC reclaim the pilot's cycles, whereas the original pilot explicitly cleared each namespace. Rerun with matched lifecycle semantics before choosing a default.

### Historical pilot

CPython 3.12.16, modelx 0.33.0, pandas 2.2.3, NumPy 2.3.5. One pinned logical CPU. Times in ms. Warm columns are medians of four paired full-portfolio `result_cf()` runs. Bind is the median of three snapshots from an already loaded model. Export write generates a standalone package on disk. These setup operations deliver different artifacts.

| SEC product | Policies | Bind | Export write | Direct warm | Export warm | Export / direct |
|---|---:|---:|---:|---:|---:|---:|
| MYGA | 14 | 0.943 | 4,863 | 211 | 412 | 1.96× |
| ULSG | 9 | 0.785 | 4,019 | 163 | 259 | 1.58× |
| VA | 23 | 1.407 | 6,180 | 530 | 659 | 1.24× |

[Raw measurements and analysis](pilot/) include a separate monthly grid workload. Its cold totals include loading and checking that grid. The pilot's cleanup is more aggressive than export's. The table cannot predict general Fast performance.

### Class-based Fast baseline

CPython 3.14.11 and 3.14.11t, lifelib 0.17.6, pandas 3.0.6, NumPy 2.3.5 on Linux x86-64. Both historical series used a shared Xeon Platinum 8573C host. Use the matched runs within each series. The pilot and this table differ in Python, pandas, portfolios and lifecycle.

| Product | Policies | First Fast entry | Re-entry | Export + import | Export warm | Fast Python warm | Fast C warm |
|---|---:|---:|---:|---:|---:|---:|---:|
| MYGA_US_SEC | 42 | 3,337 | 44 | 3,023 | 678 | 729 | 715 |
| ULSG_US_SEC | 36 | 2,636 | 53 | 2,781 | 722 | 806 | 659 |
| VA_US_SEC | 23 | 5,217 | 94 | 5,912 | 527 | 536 | 504 |
| Term_UK_SEC | 42 | 2,307 | 28 | 2,479 | 157 | 156 | 144 |

All times in ms, one GIL-on worker. Setup is a single observation per product after reading the source. Warm times are medians of five rotated batches with fresh ItemSpaces, deletion included, final explicit GC and hashes excluded. Fast Python here means generated wrappers. The geometric mean of export time divided by Fast C time was **1.04×** with one worker and **0.87×** with eight GIL-off workers. A separate 12-repeat eight-worker check gave **1.00×** with fresh pools and **0.91×** with reused pools. Scheduling matters. [Matrix](baseline/matrix.csv) · [Samples](baseline/samples.jsonl) · [Pool control](baseline/pools.jsonl)

### Validation target

- The class baseline matched [upstream export](https://github.com/fumitoh/modelx/tree/2ea9cd2195c400e054b494c9646c0265cf11e9a7) on [76 products](checks/reference.json), 888 policy tables and 5,001,184 finite FP64 values per pass, including axes and dtypes. Check serial GIL-on, shared four-worker GIL-off, held reports and recomputation after deletion.
- [28 other models](baseline/mixed.jsonl) gave 21 three-way matches on 271 selected calls and 476,746 numeric values. Two economic models with embedded modules and five legacy Excel models failed in both Fast and export. Preserve those failures in the report. Probe coverage is partial.
- [72 stress batches](baseline/stress.jsonl) covered ADE_FR_S, LTC_KR_S and FRV_DE_S with native and portable wrappers. Concurrent pandas MultiIndex reads reproduced crashes independently on the first two. The third incident's cause remained unconfirmed. The lock around the initial load alone was insufficient.
