"""Cells.set_retention (experimental, ALM fork): an exported model keeps the window and the
checkpoints of a recursive Cells, a dropped value is computed again when read, and the result is
the value of the model without the declaration. Live modelx drops values the same way and
leaves their graph nodes, so that a change clears their dependents."""
import importlib

import pytest

import modelx as mx


def _build(name, retention, locked=False):
    m = mx.new_model(name)
    s = m.new_space('S')
    s.k = 2
    s.calls = [0]
    s.new_cells('x', formula=lambda t: 1.0 if t == 0 else x(t - 1) * 1.5 + k + d(t - t % 4))
    s.new_cells('d', formula=lambda t: calls.append(t) or 0.5 * t)
    s.new_cells('y', formula=lambda i, t: float(i) if t == 0 else y(i, t - 1) + x(t))
    s.new_cells('out', formula=lambda t: x(t) * 2)
    if retention:
        s.x.set_retention(window=1, every=4)
        s.y.set_retention(window=2)
    return m


def _export(tmp_path, monkeypatch, name, retention, locked=False):
    m = _build(name, retention)
    m.export(tmp_path / name, locked_spaces=['S'] if locked else None)
    m.close()
    monkeypatch.syspath_prepend(str(tmp_path))
    return importlib.import_module(name).mx_model


def test_declaration():
    m = _build('RetDecl', True)
    try:
        assert m.S.x.retention == {'window': 1, 'every': 4, 'offset': 0, 'axis': 't'}
        assert m.S.y.retention['axis'] == 't'
        m.S.x.set_retention()
        assert m.S.x.retention is None
        with pytest.raises(ValueError):
            m.S.x.set_retention(window=0)
        with pytest.raises(ValueError):
            m.S.x.set_retention(window=1, axis='u')
        with pytest.raises(ValueError):
            m.S.out.set_retention(every=3)
    finally:
        m.close()


@pytest.mark.parametrize('locked', [False, True])
def test_export_window(tmp_path, monkeypatch, locked):
    ref = _export(tmp_path, monkeypatch, f'RetRef{int(locked)}', False, locked)
    e = _export(tmp_path, monkeypatch, f'RetWin{int(locked)}', True, locked)
    first = [e.S.x(t) for t in range(30)]
    assert first == [ref.S.x(t) for t in range(30)]
    assert sorted(k for k in e.S._v_x if k is not None) == [0, 4, 8, 12, 16, 20, 24, 28, 29]
    calls = list(e.S.calls)
    assert [e.S.x(t) for t in (5, 27, 1, 13)] == [ref.S.x(t) for t in (5, 27, 1, 13)]
    assert e.S.calls == calls                              # d is never computed again
    # at most one value read out of order is kept
    assert sorted(k for k in e.S._v_x if k is not None) == [0, 4, 8, 12, 13, 16, 20, 24, 28, 29]
    assert [e.S.y(3, t) for t in range(10)] == [ref.S.y(3, t) for t in range(10)]
    assert sorted(k for k in e.S._v_y) == [(3, 8), (3, 9)]
    assert e.S.y(3, 2) == ref.S.y(3, 2)
    assert e.S.out(6) == ref.S.out(6)


def test_live_window():
    ref = _build('RetLiveRef', False)
    m = _build('RetLive', True)
    try:
        assert [m.S.x(t) for t in range(30)] == [ref.S.x(t) for t in range(30)]
        assert sorted(k[0] for k in m.S.x._impl.data) == [0, 4, 8, 12, 16, 20, 24, 28, 29]
        calls = list(m.S.calls)
        assert m.S.x(5) == ref.S.x(5) and m.S.calls == calls
        o = m.S.out(6)                       # depends on x(6), dropped again below
        m.S.x(7)
        assert (6,) not in m.S.x._impl.data and m.S.out._impl.has_node((6,))
        m.S.k = 3                            # clears through the dropped x(6)
        ref.S.k = 3
        assert not m.S.out._impl.has_node((6,))
        assert m.S.out(6) == ref.S.out(6) != o
        m.S.out(9)
        m.S.x.clear()                        # reaches out(9) through the dropped x(9)
        assert not m.S.out._impl.has_node((9,))
    finally:
        m.close()
        ref.close()
