"""A Reference set on a loaded exported model clears every computed value (ALM fork, PC3).

Before, an export kept the values computed with the old value (it has no dependency graph), so
a Cells read after the change returned a stale value. Live modelx clears the dependents of the
Reference; the export now clears every Cells cache, ItemSpace and collect() result of the model,
which gives the same values as live modelx and as a fresh instance given the new value."""
import importlib

import pytest

import modelx as mx


def _build(name):
    m = mx.new_model(name)
    s = m.new_space('S', formula=lambda i: None)
    s.r = 1
    s.new_cells('f', lambda t: r * 10 + t)
    s.new_cells('g', lambda: f(1) + 1)
    c = s.new_space('C')
    c.k = 3
    c.new_cells('h', lambda: k * 100)
    u = m.new_space('U')
    u.S = s
    u.new_cells('v', lambda: S.f(2) + S[4].g())
    m.mr = 5
    s.new_cells('w', lambda: mr * 2)
    return m


@pytest.mark.parametrize('use_slots', [True, False])
@pytest.mark.parametrize('locked', [False, True])
def test_reference_change_clears(tmp_path, monkeypatch, use_slots, locked):
    name = f'clears_{int(use_slots)}{int(locked)}'
    live = _build(name + 'live')
    m = _build(name)
    m.export(tmp_path / name, use_slots=use_slots, locked_spaces=['S', 'U'] if locked else None)
    m.close()
    monkeypatch.syspath_prepend(str(tmp_path))
    e = importlib.import_module(name).mx_model
    try:
        for x in (e, live):
            assert (x.S.g(), x.U.v(), x.S[4].f(0), x.S.C.h(), x.S.w()) == (12, 24, 10, 300, 10)
        for x in (e, live):
            x.S.r = 2
        assert (e.S.g(), e.U.v(), e.S[4].f(0)) == (live.S.g(), live.U.v(), live.S[4].f(0)) == (22, 44, 20)
        for x in (e, live):
            x.S.C.k = 4
            x.mr = 6                    # a model-level Reference
        assert (e.S.C.h(), e.S.w()) == (live.S.C.h(), live.S.w()) == (400, 12)
        fresh = type(e)()               # loading assigns References without clearing anything
        assert fresh.S.g() == 12 and e.S.g() == 22
    finally:
        live.close()


@pytest.mark.parametrize('use_slots', [True, False])
def test_watched_space_class_pickle_and_copy(tmp_path, monkeypatch, use_slots):
    """A static Space is watched through a private subclass: it reports, pickles and copies as
    its generated class, and a class derived from type(space) stays itself."""
    import copy
    import pickle
    name = f'clears_watched_{int(use_slots)}'
    m = _build(name)
    m.export(tmp_path / name, use_slots=use_slots)
    m.close()
    monkeypatch.syspath_prepend(str(tmp_path))
    e = importlib.import_module(name).mx_model
    generated = e.S.__class__
    assert type(e.S) is not generated and isinstance(e.S, generated)
    assert type(e.S).__slots__ == getattr(generated, '__slots__', ())
    assert type(e.S[4]) is generated                    # ItemSpaces are not watched
    e.S.g()
    for clone in (copy.copy(e.S), pickle.loads(pickle.dumps(e.S))):
        assert type(clone) is generated and clone.r == 1
    model = pickle.loads(pickle.dumps(e))
    assert model.S.g() == 12 and model.U.v() == 24

    class Derived(type(e.S)):
        __slots__ = ()
    assert Derived.__class__ is type and Derived(e).__class__ is Derived
