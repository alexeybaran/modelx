"""A relative Reference in an ItemSpace of a child Space in an ItemSpace."""
import importlib
import itertools

import pytest

import modelx as mx

_counter = itertools.count()


def build(refmode='auto'):
    m = mx.new_model('RelNested')
    Path = m.new_space('Path', formula="lambda k: {'refs': {'w': 2.0}}",
                       refs={'w': 1.0, 'ks': (1, 2)})
    Path.new_cells('ue', 'lambda: 10.0 * k * w')
    Trial = Path.new_space('Trial', formula='lambda b: None')
    Trial.set_ref('P', Path, refmode=refmode)
    Trial.new_cells('x', 'lambda: P.ue() * b')
    Trial.new_cells('w_seen', 'lambda: P.w')
    Sub = Trial.new_space('Sub')
    Sub.set_ref('P', Path, refmode=refmode)
    Sub.new_cells('y', 'lambda: P.ue() + 1')
    Path.new_cells('solve', 'lambda: Trial[1.0].x() + Trial[2.0].Sub.y()')
    Path.new_cells('one', 'lambda: (0,)')
    return m


@pytest.mark.parametrize('refmode', ['auto', 'relative'])
def test_a_relative_reference_names_the_enclosing_itemspace(refmode):
    m = build(refmode)
    Path = m.Path
    assert Path[2].Trial.P is Path[2]          # as before
    assert Path[2].Trial[1.0].x() == 40.0       # was static Path: NameError on k
    assert Path[2].Trial[1.0].w_seen() == 2.0
    assert Path[2].Trial[3.0].Sub.y() == 41.0
    m.close()


def test_the_same_values_in_collect_and_in_an_export(tmp_path, monkeypatch):
    m = build()
    m.Path.set_collect(over={'k': 'ks'}, outputs=lambda: {'individual': {'s': solve()}})
    live = {k: v.s for k, v in m.Path.collect().individual.items()}
    assert live == {k: 20.0 * k + 20.0 * k + 1 for k in (1, 2)}
    package = 'rel_nested_%d' % next(_counter)
    m.export(tmp_path / package)
    monkeypatch.syspath_prepend(str(tmp_path))
    e = importlib.import_module(package).mx_model
    assert {k: v.s for k, v in e.Path.collect().individual.items()} == live
    assert e.Path[2].Trial[1.0].x() == m.Path[2].Trial[1.0].x()
    m.close()


def test_a_reference_into_the_items_own_tree_is_unchanged():
    m = mx.new_model()
    Path = m.new_space('Path', formula='lambda k: None')
    Trial = Path.new_space('Trial', formula='lambda b: None')
    Sub = Trial.new_space('Sub')
    Sub.new_cells('z', 'lambda: b * 3')
    Trial.S = Sub
    Trial.new_cells('x', 'lambda: S.z()')
    assert Path[1].Trial[2].x() == 6
    assert Path[1].Trial[2].S is Path[1].Trial[2].Sub
    m.close()


def test_an_item_on_another_base_resolves_its_own_references():
    # Review F2 (B2): the binding was looked up by name in Path[k].Trial, so
    # an item built on Alt took Trial's P (Path[1]) instead of Alt's P
    # (Path[1].Other).
    m = mx.new_model()
    Path = m.new_space('Path', formula='lambda k: None')
    Other = Path.new_space('Other')
    Other.new_cells('who', 'lambda: "Other %s" % k')
    Path.new_cells('who', 'lambda: "Path %s" % k')
    Alt = Path.new_space('Alt', refs={'P': Other})
    Alt.new_cells('who', 'lambda: P.who()')
    Trial = Path.new_space('Trial', formula="lambda b: {'base': AltS}", refs={'P': Path})
    Trial.set_ref('AltS', Alt, refmode='absolute')
    Trial.new_cells('who', 'lambda: P.who()')
    assert m.Path[1].Alt.who() == 'Other 1'
    assert m.Path[1].Trial[0].who() == 'Other 1'
    assert m.Path[1].Trial[0]._impl._dynbase_refs['P'] is m.Path[1].Other._impl
    m.close()


def test_a_sibling_whose_name_starts_with_the_space_name():
    # Review F10 (B3): Path.Trial2 was taken as inside Path.Trial, and the
    # whole namespace of Path[k].Trial[b] failed.
    m = mx.new_model()
    Path = m.new_space('Path', formula='lambda k: None')
    T2 = Path.new_space('Trial2')
    T2.new_cells('c', 'lambda: 100 + k')
    Other = Path.new_space('Other')
    Other.new_cells('c', 'lambda: 100 + k')
    Trial = Path.new_space('Trial', formula='lambda b: None', refs={'T2': T2, 'O': Other})
    Trial.new_cells('via_t2', 'lambda: T2.c()')
    Trial.new_cells('via_other', 'lambda: O.c()')
    assert m.Path[1].Trial[0].via_other() == 101
    assert m.Path[1].Trial[0].via_t2() == 101
    m.close()
