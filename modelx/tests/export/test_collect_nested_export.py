"""collect() of a child Space in an ItemSpace, in exported models."""
import gc
import importlib
import itertools
import sys

import numpy as np
import pytest

import modelx as mx
from modelx.export import _mx_sys

_counter = itertools.count()


def export(model, tmp_path, monkeypatch, **kwargs):
    package = 'collect_nested_export_%d' % next(_counter)
    model.export(tmp_path / package, **kwargs)
    monkeypatch.syspath_prepend(str(tmp_path))
    return importlib.import_module(package).mx_model


def _trial_formula(b, j):
    return {'refs': {'P': P}}


def _v():
    return P.ue()[j] * b + Data.level(j) + k


def _solve():
    return Trial.collect(1.0).sum.v + Trial.collect(2.5).sum.v + Trial.collect(1.0).sum.v


def _members():
    return tuple(j for j in (0, 1, 2, 3) if (j + k) % 2 or j == 0)


@pytest.fixture
def model():
    m = mx.new_model('NestedExport')
    Data = m.new_space('Data')
    Data.new_cells('level', lambda t: 1.0 + t)
    Path = m.new_space('Path', formula=lambda k: None, refs={'ks': (1, 2, 3), 'np': np})
    Path.new_cells('ue', lambda: np.arange(4.0) * k)
    Path.new_cells('solve', _solve)
    Path.set_collect(over={'k': 'ks'}, outputs=lambda: {
        'individual': {'s': solve()}, 'sum': {'s': solve(), 'arr': ue()}})
    Trial = Path.new_space('Trial', formula=_trial_formula, refs={'P': Path, 'Data': Data})
    Trial.new_cells('members', _members)
    Trial.new_cells('v', _v)
    Trial.set_collect(over={'j': 'members'}, outputs=lambda: {
        'individual': {'v': v()}, 'sum': {'v': v()}})
    yield m
    m.close()


def same(a, b):
    assert list(a.individual) == list(b.individual)
    for k in a.individual:
        assert a.individual[k].s == b.individual[k].s
    assert a.sum.s == b.sum.s
    assert a.sum.arr.tobytes() == b.sum.arr.tobytes()


def alive(prefix):
    gc.collect()
    return [o for o in gc.get_objects() if type(o).__name__.startswith(prefix)]


@pytest.mark.parametrize('use_slots', [True, False])
def test_exported_nested_collect_equals_live(model, tmp_path, monkeypatch, use_slots):
    live = model.Path.collect()
    live_durable = model.Path[2].Trial.collect(2.5)
    e = export(model, tmp_path, monkeypatch, use_slots=use_slots)
    same(e.Path.collect(), live)
    r = e.Path[2].Trial.collect(2.5)
    assert r.sum.v == live_durable.sum.v
    assert list(r.individual) == list(live_durable.individual) == [0, 1, 3]
    assert e.Path[2].Trial.collect(2.5) is r


def test_exported_nested_collect_releases_every_level(model, tmp_path, monkeypatch):
    e = export(model, tmp_path, monkeypatch)
    statics = len(alive('_c_'))
    e.Path.collect()
    assert len(alive('_c_')) == statics
    assert not e.Path._mx_itemspaces
    assert not e.Path.Trial._mx_collect_cache
    assert len(e.Path._mx_collect_cache) == 2     # the result, and its domain
    # A Space in a Direct ItemSpace keeps its results with the ItemSpace
    e.Path[3].Trial.collect(1.0)
    assert len(alive('_c_')) == statics + 2
    del e.Path[3]
    assert len(alive('_c_')) == statics


def test_exported_nested_collect_is_not_on_itemspaces(model, tmp_path, monkeypatch):
    e = export(model, tmp_path, monkeypatch)
    for space in (e.Path[1], e.Path[1].Trial[1.0, 0]):
        with pytest.raises(AttributeError, match="Attribute 'collect' is not in"):
            space.collect
    assert callable(e.Path[1].Trial.collect)


@pytest.mark.parametrize('formula, error, match', [
    (lambda: (), ValueError, 'the collect domain is empty'),
    (lambda: (0, 0), ValueError, 'duplicate coordinates'),
    (lambda: 1 / 0, ZeroDivisionError, 'division'),
])
def test_exported_nested_collect_raises_as_live(model, tmp_path, monkeypatch,
                                                formula, error, match):
    model.Path.Trial.members.formula = formula
    with pytest.raises(mx.core.errors.FormulaError, match=match):
        model.Path.collect()
    e = export(model, tmp_path, monkeypatch)
    statics = len(alive('_c_'))
    with pytest.raises(error, match=match):
        e.Path.collect()
    sys.last_exc = sys.last_traceback = sys.last_value = None
    assert len(alive('_c_')) == statics
    assert not e.Path._mx_collect_cache


def test_a_collect_hook_is_not_called_inside_itemspaces(model, tmp_path, monkeypatch):
    e = export(model, tmp_path, monkeypatch)
    calls = []

    def hook(self, coords, args):
        calls.append((self._mx_roots[:], coords, args))
        return None

    cls = type(e.Path.Trial)
    monkeypatch.setattr(cls, '_mx_collect_hook', hook, raising=False)
    monkeypatch.setattr(cls, '_mx_collect_hook_version', 1, raising=False)
    e.Path.collect()
    e.Path[1].Trial.collect(1.0)
    assert not calls


@pytest.mark.skipif(getattr(sys, '_is_gil_enabled', lambda: True)(),
                    reason='workers need free-threaded Python with the GIL off')
def test_exported_nested_collect_on_workers(model, tmp_path, monkeypatch):
    live = model.Path.collect()
    e = export(model, tmp_path, monkeypatch, locked_spaces=['Data'])
    e._mx_collect_workers = 4
    statics = len(alive('_c_'))
    for _ in range(5):
        e.Path._mx_collect_cache.clear()
        r = e.Path.collect()
        # Items finish in any order: the sums can differ in rounding
        assert {k: v.s for k, v in r.individual.items()} == {
            k: v.s for k, v in live.individual.items()}
        assert r.sum.s == pytest.approx(live.sum.s, rel=1e-15)
        assert np.allclose(r.sum.arr, live.sum.arr, rtol=1e-15)
    assert len(alive('_c_')) == statics
    assert not _mx_sys.__dict__.get('_SCOPES')
