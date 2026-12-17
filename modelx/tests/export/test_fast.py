"""Run the same formulas from a package and an in-memory execution view."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sys
from threading import Barrier

import pandas as pd
import pytest

import modelx as mx
from test_cache_value_name import CASES as val_cases, val_names
from test_instance_name import CASES as self_cases, self_names
from test_locked_spaces import import_export, lock_sample
from test_slots import kitchen_sink, sample_dir


@pytest.mark.parametrize("name, read", [
    ("EmptyModel", lambda m: m._name),
    ("FixedMortgage", lambda m: m.Summary.Payments()),
    ("Options", lambda m: m.Summary.result()),
    ("ConstExample", lambda m: m.Foo.foo("TERM")),
    ("NestedSpace", lambda m: m.Pibling.sibling.Child.GrandChild.foo()),
    ("NestedParams", lambda m: m.Parent[2].Child[3].foo()),
    ("Params", lambda m: m.MultParamWithDefault[3].baz()),
    ("RelativeRefs", lambda m: m.Parent[2].Child2.foo()),
    ("RelativeRefs2", lambda m: m.Parent[1].Child[2].foo_ref()),
    ("SampleSubscript", lambda m: m.Space1.foo(1, 2, 3)),
])
def test_fast_matches_export(name, read, tmp_path):
    with closing(mx.read_model(sample_dir / name)) as source:
        exported = import_export(source, tmp_path, "fast_" + name).mx_model
        with source.execution("fast") as m:
            assert read(m) == read(exported)


def test_path_and_io(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with closing(mx.read_model(sample_dir / "ModelPath")) as source:
        with source.execution("fast") as m:
            assert m.Space1.foo() == m.path == source.path
    with closing(mx.read_model(sample_dir / "PandasData")) as source:
        with source.execution("fast") as m:
            pd.testing.assert_frame_equal(m.Foo.df, source.Foo.df)
            assert m.Foo.df is not source.Foo.df
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("use_slots", [True, False])
def test_nested_items_and_macros(kitchen_sink, use_slots):
    with kitchen_sink.execution("fast", use_slots=use_slots) as m:
        parent = m.Parent[3]
        child = parent.Child[4, 5]
        assert hasattr(child, "__dict__") is not use_slots
        assert child.up is parent and child.sibling is m.Other
        assert child.GrandChild.deepest() == 60
        assert child._cells["scaled"].__self__ is child
        assert child._cells["scaled"].__name__ == "scaled"
        assert child.scaled(n=2) == 5
        assert m.sample_macro(1) == 8
        assert child.pickled is m.Parent.Child.pickled
        child.pickled.append(4)
        assert kitchen_sink.Parent.Child.pickled == [1, 2, 3]
        del m.Parent[3]
        assert parent is not m.Parent[3]
        assert child.child_sum() == 12
        assert not kitchen_sink.Parent.itemspaces


def test_relative_bound_cells():
    with closing(mx.read_model(sample_dir / "RelativeRefs2")) as source:
        with source.execution("fast") as m:
            for x in (1, 2):
                item = m.Parent[x]
                assert item.Child[3].foo_ref.__self__ is item
                assert item.Child[3].foo_ref() == x


def test_cacheless_inheritance(cache_sample):
    cache_sample.Base.foo.is_cached = False
    with cache_sample.execution("fast") as m:
        for s in (m.Base, m.Sub):
            calls = []
            assert s.baz(2) == 4
            s.foo(calls.append, 2)
            s.foo(calls.append, 2)
            assert calls == [2, 2]


def test_parameter_names(self_names, val_names):
    for source, cases in ((self_names, self_cases), (val_names, val_cases)):
        with source.execution("fast") as m:
            for description, ask, expected in cases:
                assert ask(m) == expected, description


def test_shared_static_cells_and_retry(lock_sample):
    with lock_sample.execution("fast") as m:
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(m.Data.via_helper, range(8)))
        assert rows == [i * 3 for i in range(8)]
        for _ in range(2):
            with pytest.raises(ValueError, match="not yet"):
                m.Data.flaky()
        assert m.Data.flaky() == 42
        assert lock_sample.Data.fail_count == [2]


def test_fresh_context_for_edits_and_repeated_calls():
    with closing(mx.new_model()) as model:
        s = model.new_space("Rates")
        s.scale = 3
        s.new_cells("rate", "lambda t: scale * t")
        s.new_cells("report", "lambda: rate(2)")
        with model.execution("fast") as view:
            assert view.Rates.report() == 6
            assert not len(s.report)
        s.scale = 4
        with model.execution("fast") as view:
            assert view.Rates.report() == 8
        s.rate.formula = "lambda t: scale + t"
        with model.execution("fast") as view:
            assert view.Rates.report() == 6
        with pytest.raises(ValueError):
            with model.execution("unknown"):
                pass


def test_fast_default_uses_available_cache():
    from modelx.export.fast import cached
    with closing(mx.new_model()) as model:
        s = model.new_space("P", formula="lambda idx: None")
        s.new_cells("net_cf", "lambda t: idx + t")
        with model.execution("fast") as m:
            method = type(m.P).net_cf
            if cached is None:
                assert method.__module__ == "modelx.export.fast"
            else:
                assert type(method).__module__ == "modelx.export._fastcache"
            assert m.P[1].net_cf(2) == 3


def test_referenced_parameterized_space_is_shared():
    with closing(mx.new_model()) as model:
        helper = model.new_space("Scenario", formula="lambda j: None")
        helper.new_cells("rate", "lambda t: j + t")
        p = model.new_space("Projection", formula="lambda i: None")
        p.new_space("Child").lookup = helper
        with model.execution("fast") as m:
            assert not hasattr(m.Projection, "_mx_lock")
            assert m.Scenario[1]._mx_lock is m._mx_lock
            assert m.Projection[2].Child.lookup[1].rate(3) == 4


def test_object_columns_and_references_share_a_detached_copy():
    with closing(mx.new_model()) as model:
        space = model.new_space("Data")
        row = ["original"]
        space.df = pd.DataFrame({"x": [row]})
        space.row_object = row
        with model.execution("fast") as m:
            assert m.Data.df.at[0, "x"] is m.Data.row_object
            m.Data.row_object.append("edit")
            assert space.row_object == ["original"]


def _check_table_workers(read):
    """Keep all objects alive, including those from the previous pool."""
    rows = []
    for _ in range(2):
        gate = Barrier(2)

        def worker():
            gate.wait(timeout=10)
            return read()

        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(worker) for _ in range(2)]
            rows.extend(f.result() for f in futures)
    rows.append(read())
    expected = 1 if getattr(sys, "_is_gil_enabled", lambda: True)() else len(rows)
    for column in zip(*rows):
        assert len({id(obj) for obj in column}) == expected
    for frame, *_ in rows:
        assert frame.loc[("F", 40), "qx"] == 0.03


@pytest.mark.parametrize("use_slots", [True, False])
def test_shared_pandas_cells(use_slots):
    with closing(mx.new_model()) as model:
        data = model.new_space("Data")
        data.pd = pd
        data.loads = []
        projection = model.new_space("Projection", formula="lambda i: None")
        projection.data = data

        @mx.defcells(space=data)
        def rates():
            loads.append(1)
            idx = pd.MultiIndex.from_product([["F", "M"], [40]])
            return pd.DataFrame({"qx": [0.03, 0.04]}, index=idx)

        @mx.defcells(space=data)
        def column(name="qx"):
            return rates()[name]

        @mx.defcells(space=data)
        def labels():
            return rates().index

        projection.read_rates = data.rates
        with model.execution("fast", use_slots=use_slots) as m:
            held = m.Projection[1]
            bound = held.read_rates

            def read():
                assert bound.__self__ is held.data is m.Data
                frame = bound()
                assert frame is m.Data.rates() is m.Data._cells["rates"]()
                series = held.data.column()
                assert series is m.Data.column("qx") is m.Data.column(name="qx")
                return (frame, frame.index, frame.columns, series,
                        series.index, m.Data.labels())

            _check_table_workers(read)
            assert m.Data.loads == [1]
            assert m.Projection[1] is held


@pytest.mark.parametrize("use_slots", [True, False])
def test_shared_pandas_reference(use_slots):
    with closing(mx.new_model()) as model:
        data = model.new_space("Data")
        idx = pd.MultiIndex.from_product([["F", "M"], [40]])
        original = pd.DataFrame({"qx": [0.03, 0.04]}, index=idx)
        data.rates = original
        projection = model.new_space("Projection", formula="lambda i: None")
        projection.ref = original
        with model.execution("fast", use_slots=use_slots) as m:
            held = m.Projection[1]

            def read():
                frame = m.Data.rates
                assert frame is m.Data.rates is held.ref
                assert frame is not original
                return frame, frame.index, frame.columns

            _check_table_workers(read)
