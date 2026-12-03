"""A Reference set on a static Space of a loaded export while ItemSpaces hold its old value raises.

Each ItemSpace copies the References of the Space it is made from. Live modelx deletes such
ItemSpaces when a Reference changes and computes their values again; an export has no
dependency graph (export_model) and kept using the old value in them without a word (lifelib ALM
fw1: repro_export_stale_reference.py). It now raises StaleItemSpaceError naming the Reference
and the Spaces whose ItemSpaces exist; set before making ItemSpaces, delete them first, or use
a new instance, and the values are live's."""
import importlib

import pytest

import modelx as mx


def _build():
    m = mx.new_model()
    s = m.new_space('S', formula='lambda i: None', refs={'r': 1})
    s.new_cells('f', 'lambda: r')
    s.new_cells('g', 'lambda: r * 10')
    c = s.new_space('C', formula='lambda j: None')
    c.P = s
    c.k = 3
    c.new_cells('h', 'lambda: P.r + 1000 + k')
    t = m.new_space('T')
    t.x = 1
    t.new_cells('y', 'lambda: x * 2')
    return m


def _export(tmp_path, monkeypatch, name, use_slots=True):
    m = _build()
    m.export(tmp_path / name, use_slots=use_slots)
    m.close()
    monkeypatch.syspath_prepend(str(tmp_path))
    return importlib.import_module(name).mx_model


@pytest.mark.parametrize('use_slots', [True, False])
def test_reference_set_with_stale_items_raises(use_slots, tmp_path, monkeypatch):
    e = _export(tmp_path, monkeypatch, f'stale_{use_slots}', use_slots)
    assert e.S[0].f() == 1 and e.S.C[4].h() == 1004
    with pytest.raises(RuntimeError,
                       match=r"S\.r: a Reference set while ItemSpaces made with its old value exist "
                             r"in S \(1\);"):
        e.S.r = 2
    assert e.S.r == 1 and e.S[0].f() == 1        # nothing was set
    with pytest.raises(RuntimeError, match=r"S\.C\.k: .* exist in S \(1\), S\.C \(1\);"):
        e.S.C.k = 30
    e.T.x = 5                                     # a Space without ItemSpaces: set as before
    assert e.T.y() == 10
    del e.S[0]
    del e.S.C[4]
    e.S.r = 2
    e.S.C.k = 30
    assert e.S[0].f() == 2 and e.S[0].g() == 20 and e.S.C[4].h() == 1032


def test_matches_live_once_the_items_are_deleted(tmp_path, monkeypatch):
    """lifelib ALM fw1 repro_export_stale_reference.py, with the ItemSpace deleted first."""
    live = _build()
    e = _export(tmp_path, monkeypatch, 'stale_live')
    try:
        for m in (live, e):
            m.S[0].f()
            if m is e:
                del m.S[0]
            m.S.r = 2
        assert [e.S[0].g(), e.S[1].f()] == [live.S[0].g(), live.S[1].f()] == [20, 2]
    finally:
        live.close()


def test_loading_and_item_attributes_do_not_raise(tmp_path, monkeypatch):
    e = _export(tmp_path, monkeypatch, 'stale_load')
    assert e.S.f() == 1 and e.S[3].f() == 1     # References assigned while loading
    e.S[3].r = 50                                # an ItemSpace's own attribute
    assert e.S[3].r == 50 and e.S[4].f() == 1
    fresh = type(e)()                            # a new instance loads without raising
    fresh.S.r = 7
    assert fresh.S[0].f() == 7
