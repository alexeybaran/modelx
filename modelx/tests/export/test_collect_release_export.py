"""Exported models: releasing items and refusing private items as arguments."""
import gc
import importlib
import itertools
import weakref

import pytest

import modelx as mx
from modelx.export import _mx_sys

_counter = itertools.count()
_alive = []


class State:
    def __init__(self, b):
        self.b = b
        _alive.append(weakref.ref(self))


def alive_states():
    # No gc.collect(): what reference counting has not freed is still alive
    return sum(1 for ref in _alive if ref() is not None)


def export(model, tmp_path, monkeypatch, **kwargs):
    package = 'collect_release_export_%d' % next(_counter)
    model.export(tmp_path / package, **kwargs)
    monkeypatch.syspath_prepend(str(tmp_path))
    return importlib.import_module(package).mx_model


def _solve():
    total = 0.0
    for bb in bs:
        total += Trial[bb].resid()
        del Trial[bb]
        seen.append(alive_states())
    return total


def _outputs():
    return {'individual': {'s': solve()}}


def _pass_to_collect():
    return Q.collect(_space).sum.x


def _pass_to_cells():
    return R.f(_space)


def _pass_to_itemspace():
    return O[_space].v()


def _pass_to_own_cells():
    return own(_space)


@pytest.fixture
def model():
    _alive.clear()
    m = mx.new_model('ReleaseExport')
    Path = m.new_space('Path', formula=lambda k: None, refs={
        'ids': (1, 2, 3), 'bs': (1.0, 2.0, 3.0), 'seen': [], 'alive_states': alive_states})
    Path.new_cells('base', lambda: 10.0 * k)
    Path.new_cells('solve', _solve)
    Path.set_collect(over={'k': 'ids'}, outputs=_outputs)
    Trial = Path.new_space('Trial', formula=lambda b: {'refs': {'path': P}},
                           refs={'P': Path, 'State': State})
    Trial.new_cells('state', lambda: State(b))
    Trial.new_cells('resid', lambda: path.base() - b + 0 * state().b)
    Q = m.new_space('Q', formula=lambda owner, j: None, refs={'js': (0,)})
    Q.new_cells('x', lambda: owner.base() + j)
    Q.set_collect(over={'j': 'js'}, outputs=lambda: {'sum': {'x': x()}})
    R = m.new_space('R')
    R.new_cells('f', lambda item: item.base())
    O = m.new_space('O', formula=lambda owner: None)
    O.new_cells('v', lambda: owner.base())
    Path.Q, Path.R, Path.O = Q, R, O
    Path.new_cells('own', lambda item: item.base())
    for f in (_pass_to_collect, _pass_to_cells, _pass_to_itemspace, _pass_to_own_cells):
        Path.new_cells(f.__name__[1:], f)
    yield m
    m.close()


def test_a_deleted_item_is_released_without_the_cycle_collector(model, tmp_path, monkeypatch):
    expected = {k: v.s for k, v in model.Path.collect().individual.items()}
    assert model.Path.seen == [0] * 9
    model.Path.seen = []
    e = export(model, tmp_path, monkeypatch)
    _alive.clear()
    gc.disable()
    try:
        r = e.Path.collect()
        assert e.Path.seen == [0] * 9
    finally:
        gc.enable()
    assert {k: v.s for k, v in r.individual.items()} == expected


def test_a_deleted_direct_item_stays_usable_as_before(model, tmp_path, monkeypatch):
    # Review F3 (A5): every deleted item was released, so a cached Cells
    # that returned a Direct item failed after the driver deleted it.
    model.new_space('Res', refs={'Path': model.Path}).new_cells('get', 'lambda: Path[2]')
    e = export(model, tmp_path, monkeypatch)
    assert e.Res.get().Trial[3.0].resid() == 17.0
    del e.Path[2]
    assert e.Res.get().Trial[4.0].resid() == 16.0     # as in the base export
    assert 2 not in e.Path._mx_itemspaces


@pytest.mark.parametrize('cells', ['pass_to_collect', 'pass_to_cells', 'pass_to_itemspace'])
def test_a_private_item_cannot_be_a_cached_argument(model, tmp_path, monkeypatch, cells):
    model.Path.collect_outputs.formula = 'lambda: {"individual": {"s": %s()}}' % cells
    with pytest.raises(mx.core.errors.FormulaError,
                       match='cannot take a temporary Collect ItemSpace argument'):
        model.Path.collect()
    e = export(model, tmp_path, monkeypatch)
    with pytest.raises(RuntimeError,
                       match='cannot take a temporary Collect ItemSpace argument'):
        e.Path.collect()
    assert not e.Q._mx_collect_cache and not e.R._v_f and not e.O._mx_itemspaces
    assert not _mx_sys._PRIVATE_ROOTS
    # Direct items are accepted as before
    assert e.R.f(e.Path[2]) == 20.0


def test_a_private_item_can_be_an_argument_of_its_own_cells(model, tmp_path, monkeypatch):
    model.Path.collect_outputs.formula = 'lambda: {"individual": {"s": pass_to_own_cells()}}'
    live = {k: v.s for k, v in model.Path.collect().individual.items()}
    e = export(model, tmp_path, monkeypatch)
    assert {k: v.s for k, v in e.Path.collect().individual.items()} == live
    assert not _mx_sys._PRIVATE_ROOTS


def test_del_binds_the_key_as_the_subscript_does(tmp_path, monkeypatch):
    # Review F7 (A3): with a default parameter, del Trial[b] raised KeyError
    # in the export; modelx binds the default as Trial[b] does.
    m = mx.new_model('DelKey')
    Path = m.new_space('Path', formula='lambda k: None', refs={'ks': (1,)})
    Path.new_cells('solve', 'lambda: (Trial[1.0].v(), Trial.__delitem__(1.0), Trial[1.0].v())[2]')
    Path.set_collect(over={'k': 'ks'}, outputs=lambda: {'sum': {'s': solve()}})
    Trial = Path.new_space('Trial', formula='lambda b, scen=0: None')
    Trial.new_cells('v', 'lambda: b + scen')
    Single = m.new_space('Single', formula='lambda k: None')
    live = m.Path.collect().sum.s
    e = export(m, tmp_path, monkeypatch)
    assert e.Path.collect().sum.s == live == 1.0
    e.Path[1].Trial[2.0, 1]
    del e.Path[1].Trial[2.0, 1]
    assert not e.Path[1].Trial._mx_itemspaces
    e.Single[3]
    with pytest.raises(KeyError):
        del e.Single[(3, 4)]
    del e.Single[(3,)]
    assert not e.Single._mx_itemspaces
    m.close()
