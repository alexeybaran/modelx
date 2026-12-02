"""A formula of a private collect item releases an item of its own child Space."""
import gc
import weakref

import pytest

import modelx as mx
from modelx.core.collect import frame_of
from modelx.core.dynamic import DynamicSpaceImpl
from modelx.core.errors import FormulaError

_alive = []
_made = []


class State:
    """Stands for the large state of one trial, tracked by weak reference."""

    def __init__(self, b):
        self.b = b
        _alive.append(weakref.ref(self))
        _made.append(b)


def alive_states():
    gc.collect()
    return sum(1 for ref in _alive if ref() is not None)


def _solve():
    total = 0.0
    for bb in bs:
        total += Trial[bb].resid()
        del Trial[bb]
        seen.append(alive_states())
    return total


def _reread():
    first = Trial[2.0].resid()
    del Trial[2.0]
    return first - Trial[2.0].resid()


def _outputs():
    return {'individual': {'s': solve()}}


def build():
    _alive.clear()
    _made.clear()
    m = mx.new_model()
    Path = m.new_space('Path', formula='lambda k: None', refs={
        'ids': (1, 2, 3), 'bs': (1.0, 2.0, 3.0), 'seen': [],
        'alive_states': alive_states})
    Path.new_cells('base', 'lambda: 10.0 * k')
    Path.new_cells('solve', _solve)
    Path.new_cells('reread', _reread)
    Path.set_collect(over={'k': 'ids'}, outputs=_outputs)
    Trial = Path.new_space('Trial', formula="lambda b: {'refs': {'path': P}}",
                           refs={'P': Path, 'State': State})
    Trial.new_cells('state', 'lambda: State(b)')
    Trial.new_cells('resid', 'lambda: path.base() - b + 0 * state().b')
    Child = Trial.new_space('Child', formula='lambda c: None')
    Child.new_cells('x', 'lambda: b * c')
    Child.new_cells('inv', 'lambda: b / c')
    return m


def private_impls():
    gc.collect()
    return [o for o in gc.get_objects()
            if isinstance(o, DynamicSpaceImpl) and frame_of(o) is not None]


def assert_clean(m):
    executor = m._impl.system.executor
    assert not executor.callstack and not executor.callstack.idxstack
    assert not executor.refstack and executor.collect_frame is None
    for node in m._impl.tracegraph.nodes:
        assert frame_of(node[0]) is None
    m._impl._check_sanity()


@pytest.fixture
def model():
    m = build()
    yield m
    assert_clean(m)
    m.close()


def test_a_released_item_is_freed(model):
    r = model.Path.collect()
    assert {k: v.s for k, v in r.individual.items()} == {
        k: sum(10.0 * k - b for b in (1.0, 2.0, 3.0)) for k in (1, 2, 3)}
    assert model.Path.seen == [0] * 9
    assert alive_states() == 0
    assert not private_impls()
    assert not model.Path.itemspaces


def test_a_released_tree_is_freed(model):
    def with_child():
        x = Trial[2.0].Child[3].x() + Trial[2.0].resid()
        keep.append(weakref.ref(Trial[2.0].Child[3]._impl))
        del Trial[2.0]
        return x

    model.Path.keep = refs = []
    model.Path.weakref = weakref
    model.Path.new_cells('with_child', with_child)
    model.Path.collect_outputs.formula = lambda: {'individual': {'s': with_child()}}
    assert model.Path.collect().individual[1].s == 6.0 + 8.0
    gc.collect()
    assert refs and all(ref() is None for ref in refs)


def test_reading_a_released_item_again_recomputes_it(model):
    model.Path.collect_outputs.formula = lambda: {'individual': {'s': reread()}}
    r = model.Path.collect()
    assert [v.s for v in r.individual.values()] == [0.0, 0.0, 0.0]
    assert _made == [2.0] * 6       # made twice in each item


def test_releasing_items_keeps_the_dependencies(model):
    model.Path.collect()
    model.Path.Trial.resid.formula = 'lambda: path.base() - 2 * b + 0 * state().b'
    r = model.Path.collect()
    assert r.individual[1].s == 30.0 - 12.0


def test_a_released_item_based_on_another_space_is_a_dependency():
    m = mx.new_model()
    Alt = m.new_space('Alt')
    Alt.new_cells('resid', 'lambda: b + 1.0')
    Path = m.new_space('Path', formula='lambda k: None', refs={'ids': (1, 2)})
    Path.new_cells('solve', 'lambda: sum(take(bb) for bb in (1.0, 2.0))')
    Path.new_cells('take', """def take(bb):
    value = Trial[bb].resid()
    del Trial[bb]
    return value""")
    Path.set_collect(over={'k': 'ids'}, outputs=_outputs)
    Trial = Path.new_space('Trial', formula="lambda b: {'base': Alt}", refs={'Alt': Alt})
    assert Path.collect().individual[1].s == 5.0
    Alt.resid.formula = 'lambda: b + 2.0'
    assert Path.collect().individual[1].s == 7.0
    assert_clean(m)
    m.close()


def test_only_an_item_of_a_space_in_the_private_item_can_be_released(model):
    Path = model.Path
    Other = model.new_space('Other', formula='lambda q: None')
    Other.new_cells('x', 'lambda: q')
    Path.Other = Other
    attempts = {
        # the private item itself, through its parent
        'own_item': "lambda: _space._parent.__delitem__(k) or 0",
        # an item that does not exist
        'missing': "lambda: Trial.__delitem__(9.0) or 0",
    }
    errors = {'own_item': 'does not support item deletion',
              'missing': 'KeyError'}
    for name, formula in attempts.items():
        Path.solve.formula = formula
        with pytest.raises(FormulaError, match=errors[name]):
            Path.collect()
    assert len(Other.x) == 0 and Other[1].x() == 1


def test_an_item_being_calculated_cannot_be_released(model):
    model.Path.Trial.resid.formula = "lambda: _space._parent.__delitem__(b) or 1.0"
    with pytest.raises(FormulaError, match='cannot be deleted while it is being calculated'):
        model.Path.collect()
    model.Path.Trial.resid.formula = 'lambda: 1.0'
    model.Path.collect()      # a new run drops the traceback
    assert not private_impls()


def test_an_escaped_private_space_cannot_release_items(model):
    Path = model.Path
    Path.bridge = bridge = {}
    Path.solve.formula = "lambda: bridge.setdefault('t', Trial) and Trial[1.0].resid()"
    Path.collect()
    Q = model.new_space('Q', refs={'bridge': bridge})
    Q.new_cells('f', "lambda: bridge['t'].__delitem__(1.0)")
    with pytest.raises(FormulaError, match='temporary Collect ItemSpace'):
        Q.f()
    bridge.clear()


def test_durable_items_are_unchanged(model):
    # In a Direct ItemSpace the formula cannot delete, as before
    with pytest.raises(FormulaError, match='does not support item deletion'):
        model.Path[1].solve()
    assert model.Path[1].Trial.itemspaces       # the item it made is kept
    del model.Path[1].Trial[1.0]                # the driver deletes as before
    assert not model.Path[1].Trial.itemspaces


@pytest.mark.parametrize('where', ['before', 'after', 'caught'])
def test_failures_around_a_release(model, where):
    def failing():
        if where == 'before':
            1 / 0
        value = Trial[1.0].resid()
        if where == 'caught':
            try:
                Trial[2.0].Child[0].inv()
            except ZeroDivisionError:
                del Trial[2.0]     # the rolled-back Cells are in this item
        del Trial[1.0]
        if where == 'after':
            1 / 0
        return value

    model.Path.where = where
    model.Path.new_cells('failing', failing)
    model.Path.collect_outputs.formula = lambda: {'individual': {'s': failing()}}
    rolledback = model._impl.system.executor.rolledback
    start = len(rolledback)
    if where == 'caught':
        assert model.Path.collect().individual[2].s == 19.0
        assert len(rolledback) == start
    else:
        with pytest.raises(FormulaError, match='ZeroDivisionError') as info:
            model.Path.collect()
        del info
        model.Path.collect_outputs.formula = _outputs
        model.Path.collect()      # a new run drops the traceback
    assert not private_impls()
    assert alive_states() == 0


def test_a_held_cells_of_a_released_item_cannot_be_called(model):
    # Review F4 (A1): the released Cells was evaluated as a durable Cells
    # and its node went into the durable trace graph.
    model.Path.Trial.new_cells('const', 'lambda: 21.0')
    model.Path.solve.formula = """def solve():
    f = Trial[1.0].const
    v = f()
    del Trial[1.0]
    return v + f()"""
    with pytest.raises(FormulaError, match='was released and cannot be read'):
        model.Path.collect()
    model.Path.solve.formula = _solve
    model.Path.collect()
    assert not private_impls()


def _count_trials():
    from modelx.core.dynamic import ItemSpaceImpl
    gc.collect()
    return sum(1 for o in gc.get_objects()
               if isinstance(o, ItemSpaceImpl) and o._dynbase.name == 'Trial')


def test_released_items_are_freed_before_the_collect_item_ends(model):
    # Review F6 (A2): the frame's record of analyzed formulas kept every
    # released item alive until the collect item ended.
    model.Path.count_trials = _count_trials
    model.Path.solve.formula = """def solve():
    for bb in range(50):
        Trial[bb].resid()
        del Trial[bb]
    return float(count_trials())"""
    r = model.Path.collect()
    assert [v.s for v in r.individual.values()] == [0.0, 0.0, 0.0]
