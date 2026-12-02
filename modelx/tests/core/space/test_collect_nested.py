"""collect() of a child Space in an ItemSpace (nested collect)."""
import gc
import weakref

import numpy as np
import pytest

import modelx as mx
from modelx.core.base import Interface
from modelx.core.binding.namespace import BaseNamespace
from modelx.core.collect import BoundCollectRunner, frame_of
from modelx.core.dynamic import DynamicSpaceImpl
from modelx.core.errors import FormulaError

KS = (1, 2, 3)
JS = (0, 1, 2)
BS = (1.0, 2.0)

_arrays = []


def track(value):
    _arrays.append(weakref.ref(value))
    return value


def _trial_formula(b, j):
    return {'refs': {'P': P, 'bump': 0.0}}


def _trial_formula5(b, j):
    return {'refs': {'P': P, 'bump': 5.0}}


def _trial_renamed(b, jj):
    return {'refs': {'P': P, 'bump': 0.0}}


def _v():
    return (P.ue()[j] * b + Data.level(j) * factor + Curve[k].rate()
            + shape() + adj() + bump + G)


def bisect(f, lo, hi):
    flo = f(lo)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return hi


def _solve2():
    # a solver over the inner collect
    return bisect(lambda bb: Trial.collect(bb).sum.v - 100.0 * k, -100.0, 100.0)


def _solve():
    # Trial.collect(1.0) twice: computed once in each item of Path
    return (Trial.collect(1.0).sum.v + Trial.collect(2.0).sum.v
            + Trial.collect(1.0).sum.v)


def _path_outputs():
    return {'individual': {'s': solve()}, 'sum': {'s': solve()}}


def _trial_outputs():
    return {'sum': {'v': v(), 'arr': arr()}}


def build():
    """Path[k] collected over k; its child Trial[b, j] collected over j."""
    _arrays.clear()
    m = mx.new_model()
    m.G = 0.0
    Data = m.new_space('Data')
    Data.new_cells('level', 'lambda t: 1.0 + t')
    Curve = m.new_space('Curve', formula='lambda s: None', refs={'scale': 1.0})
    Curve.new_cells('rate', 'lambda: 0.01 * s * scale')
    TrialBase = m.new_space('TrialBase')
    TrialBase.new_cells('shape', 'lambda: 1.0')
    Path = m.new_space('Path', formula="lambda k: {'refs': {'w': 1.0}}",
                       refs={'ks': KS, 'np': np, 'track': track, 'w': 0.0, 'c2': 1.0})
    Path.new_cells('ue', 'lambda: track(np.arange(4.0) * k * w * c2)')
    Path.new_cells('solve', _solve)
    Path.new_cells('solve2', _solve2)
    Path.bisect = bisect
    Path.set_collect(over={'k': 'ks'}, outputs=_path_outputs)
    Trial = Path.new_space('Trial', bases=TrialBase, formula=_trial_formula, refs={
        'P': Path, 'js': JS, 'Data': Data, 'Curve': Curve, 'factor': 2.0,
        'np': np, 'track': track, 'bump': 0.0})
    Trial.new_cells('adj', 'lambda: 0.0')
    Trial.new_cells('v', _v)
    Trial.new_cells('arr', 'lambda: track(np.full(3, v()))')
    Trial.set_collect(over={'j': 'js'}, outputs=_trial_outputs)
    Res = m.new_space('Res', refs={'Path': Path})
    Res.new_cells('total', 'lambda: Path.collect().sum.s')
    Res.new_cells('durable', 'lambda: Path[2].Trial.collect(1.0).sum.v')
    return m


def hand_v(k, b, j, level=lambda t: 1.0 + t):
    return (np.arange(4.0)[j] * k * 1.0 * b + level(j) * 2.0 + 0.01 * k
            + 1.0 + 0.0 + 0.0 + 0.0)


def hand_collect(k, b):
    total = None
    for j in JS:
        v = hand_v(k, b, j)
        total = v if total is None else total + v
    return total


def hand_solve(k):
    return hand_collect(k, 1.0) + hand_collect(k, 2.0) + hand_collect(k, 1.0)


def private_impls():
    gc.collect()
    return [o for o in gc.get_objects()
            if isinstance(o, (DynamicSpaceImpl, BoundCollectRunner))
            and frame_of(o) is not None]


def _is_private(value):
    if isinstance(value, (Interface, BaseNamespace)):
        return frame_of(value._impl) is not None
    if isinstance(value, tuple):
        return any(_is_private(v) for v in value)
    return False


def assert_no_private_state(m):
    """No durable cache, graph or executor state refers to a private item."""
    impl = m._impl
    executor = impl.system.executor
    assert not executor.callstack and not executor.callstack.idxstack
    assert not executor.refstack and executor.collect_frame is None
    for node in impl.tracegraph.nodes:
        assert frame_of(node[0]) is None, node
        assert not _is_private(node[1]), node
    for node in impl.refgraph.nodes:
        assert frame_of(node[0] if isinstance(node, tuple) else node) is None, node
    for space in impl.collect_spaces:
        runner = space.collect_runner
        for r in (runner, *runner.bound):
            assert frame_of(r) is None
            assert not any(_is_private(key) for key in r.data)
    impl._check_sanity()


@pytest.fixture
def model():
    m = build()
    yield m
    assert_no_private_state(m)
    m.close()


# --------------------------------------------------------------------------
# Semantics

def test_nested_collect_equals_a_hand_written_loop(model):
    r = model.Path.collect()
    expected = {k: hand_solve(k) for k in KS}
    assert {k: v.s for k, v in r.individual.items()} == expected
    total = None
    for k in KS:
        total = expected[k] if total is None else total + expected[k]
    assert r.sum.s == total
    assert not model.Path.itemspaces
    # The same formulas in Direct ItemSpaces give the same values
    assert {k: model.Path[k].solve() for k in KS} == expected
    assert model.Path[2].Trial.collect(1.0).sum.v == hand_collect(2, 1.0)


def test_inner_results_are_computed_once_in_each_outer_item(model):
    model.Path.collect()
    # arr of each inner item, plus ue of each outer item
    assert len(_arrays) == len(KS) * len(BS) * len(JS) + len(KS)


def test_inner_items_results_and_outer_items_are_released(model):
    before = private_impls()
    assert not before
    model.Path.collect()
    gc.collect()
    assert _arrays and all(ref() is None for ref in _arrays)
    assert not private_impls()
    bases = (model.Path._impl, model.Path.Trial._impl)
    assert not [o for o in gc.get_objects()
                if isinstance(o, DynamicSpaceImpl) and o._dynbase in bases]
    runner = model.Path._impl.collect_runner
    assert not runner.bound
    assert model.Path._impl.cells['ue'].data == {}
    assert not model.Path.Trial.itemspaces


def test_inner_formulas_are_analyzed_once_per_outer_collect(model, monkeypatch):
    from modelx.core.binding.boundfunc import AlteredFunction
    codes = []
    original = AlteredFunction._extract_globals

    def extract(function, code):
        codes.append(code)
        return original(function, code)

    monkeypatch.setattr(AlteredFunction, '_extract_globals', extract)
    model.Path.collect()
    assert len(codes) == len(set(codes))


def test_durable_result_records_the_inner_dependencies(model):
    model.Path.collect()
    runner = model.Path._impl.collect_runner
    assert model.Path.Trial._impl.idstr in runner.bases
    assert model.TrialBase._impl.idstr not in runner.bases     # through its MRO
    preds = {n[0] for n in model._impl.tracegraph.predecessors((runner, ()))}
    assert model.Data.level._impl in preds
    assert model.Curve._impl in preds   # the ItemSpace Curve[k]


def test_three_levels_compose():
    m = mx.new_model()
    V = m.new_space('V', formula=lambda d: None, refs={'dates': (0, 1)})
    V.new_cells('rate', lambda: 0.5 + d)
    Path = V.new_space('Path', formula=lambda k: None, refs={'ks': (1, 2)})
    Path.new_cells('ue', lambda: 10.0 * k)
    Path.new_cells('solve', lambda: Trial.collect(1.0).sum.x + Trial.collect(3.0).sum.x)
    Path.set_collect(over={'k': 'ks'}, outputs=lambda: {'sum': {'s': solve()}})
    # A Reference maps to the ItemSpace that holds the Space it names
    # in the Space that declares it, not in that Space's own ItemSpaces:
    # each Space formula passes it on.
    Path.formula = lambda k: {'refs': {'VV': VV}}
    Path.VV = V
    Trial = Path.new_space('Trial', formula=lambda b, j: {'refs': {'P': P, 'VV': P.VV}},
                           refs={'js': (0, 1, 2)})
    Trial.P = Path
    Trial.new_cells('x', lambda: P.ue() * b * VV.rate() + j + d)
    Trial.set_collect(over={'j': 'js'}, outputs=lambda: {'sum': {'x': x()}})
    V.new_cells('value', lambda: Path.collect().sum.s)
    V.set_collect(over={'d': 'dates'}, outputs=lambda: {'individual': {'v': value()}})

    def hand(d, offset=0.5):
        total = None
        for k in (1, 2):
            s = 0
            for b in (1.0, 3.0):
                inner = None
                for j in (0, 1, 2):
                    x = 10.0 * k * b * (offset + d) + j + d
                    inner = x if inner is None else inner + x
                s = inner if s == 0 else s + inner
            total = s if total is None else total + s
        return total

    r = V.collect()
    assert {d: v.v for d, v in r.individual.items()} == {0: hand(0), 1: hand(1)}
    assert V[1].Path[2].Trial.collect(3.0).sum.x == sum(
        10.0 * 2 * 3.0 * 1.5 + j + 1 for j in (0, 1, 2))
    assert V[1].value() == hand(1)
    del V[1]
    gc.collect()
    assert not private_impls()
    V.rate.formula = lambda: 1.5 + d
    assert V.collect().individual[0].v == hand(0, offset=1.5)
    assert_no_private_state(m)
    m.close()


def test_a_domain_that_depends_on_the_outer_item():
    m = mx.new_model()
    Cell = m.new_space('Cell', formula=lambda c: None, refs={'cell_ids': ('a', 'b', 'c')})
    Cell.new_cells('member_ids', lambda: tuple(
        i for i, g in enumerate('abacab') if g == c))
    Cell.new_cells('resid', lambda: Group.collect(2.0).sum.r)
    Cell.set_collect(over={'c': 'cell_ids'}, outputs=lambda: {'individual': {'r': resid()}})
    Group = Cell.new_space('Group', formula=lambda x, i: None, refs={'C': Cell})
    Group.new_cells('members', lambda: C.member_ids())     # C is Cell[c] here
    Group.new_cells('r', lambda: x * i - len(c))
    Group.set_collect(over={'i': 'members'}, outputs=lambda: {'sum': {'r': r()}})
    expected = {c: sum(2.0 * i - 1 for i, g in enumerate('abacab') if g == c)
                for c in 'abc'}
    assert {c: v.r for c, v in Cell.collect().individual.items()} == expected
    assert Cell['b'].Group.collect(2.0).sum.r == expected['b']
    # The domain is a dependency of the durable result
    Cell.member_ids.formula = lambda: tuple(i for i, g in enumerate('abacabb') if g == c)
    assert Cell.collect().individual['b'].r == expected['b'] + 2.0 * 6 - 1
    # An empty domain raises, as at the top level
    Cell.cell_ids = ('a', 'z')
    with pytest.raises(FormulaError, match='the collect domain is empty'):
        Cell.collect()
    assert_no_private_state(m)
    m.close()


# --------------------------------------------------------------------------
# collect() on Spaces in Direct ItemSpaces

def test_durable_item_results_are_cached_and_deleted_with_the_item(model):
    Path = model.Path
    Res2 = model.new_space('Res2', refs={'Path': Path})
    Res2.new_cells('x', lambda: Path[3].Trial.collect(2.0).sum.v)
    r = Path[3].Trial.collect(2.0)
    assert Path[3].Trial.collect(2.0) is r
    assert Path[3].Trial.collect(b=2.0) is r
    assert r.sum.v == hand_collect(3, 2.0)
    assert Res2.x() == r.sum.v
    assert not Path[3].Trial.itemspaces
    runner = Path[3].Trial._impl.collect_runner
    assert runner in Path.Trial._impl.collect_runner.bound
    ref = weakref.ref(Path[3].Trial._impl)
    del Path[3]
    assert not runner.data and runner not in Path.Trial._impl.collect_runner.bound
    del runner
    gc.collect()
    assert ref() is None
    assert not len(Res2.x)
    assert Res2.x() == r.sum.v


def test_collect_is_defined_on_spaces_in_itemspaces_only_where_declared(model):
    Path = model.Path
    assert hasattr(Path[1].Trial, 'collect')
    assert not hasattr(Path[1], 'collect')
    assert not hasattr(Path[1].Trial[1.0, 0], 'collect')
    O = Path.new_space('Other', formula=lambda q: None)
    assert not hasattr(Path[1].Other, 'collect')
    Path.Trial.collect = 5      # a member named collect comes first
    assert Path[1].Trial.collect == 5
    assert Path[1].Trial._mx_collect(1.0).sum.v == hand_collect(1, 1.0)
    del Path.Trial.collect
    Path.Trial.set_collect(None)
    assert not hasattr(Path[1].Trial, 'collect')
    with pytest.raises(FormulaError, match="'collect' not found"):
        Path.collect()


def test_a_static_child_space_collects_in_its_parents_formulas():
    m = mx.new_model()
    Top = m.new_space('Top')
    Trial = Top.new_space('Trial', formula=lambda j: None, refs={'js': (1, 2)})
    Trial.new_cells('x', lambda: j * 1.5)
    Trial.set_collect(over={'j': 'js'}, outputs=lambda: {'sum': {'x': x()}})
    Top.new_cells('tot', lambda: Trial.collect().sum.x)
    assert Top.tot() == 4.5
    Trial.x.formula = lambda: j * 2.5
    assert Top.tot() == 7.5
    m.close()


def test_a_space_formula_edit_clears_the_direct_items_made_with_it(model):
    Path = model.Path
    assert Path[2].Trial.collect(1.0).sum.v == hand_collect(2, 1.0)
    Path.Trial.formula = _trial_formula5
    assert Path[2].Trial.collect(1.0).sum.v == hand_collect(2, 1.0) + 5.0 * len(JS)


def test_a_temporary_space_that_escapes_cannot_collect(model):
    Path = model.Path
    Path.bridge = bridge = {}

    def keep():
        bridge['trial'] = Trial
        return solve()

    Path.new_cells('keep', keep)
    Path.collect_outputs.formula = lambda: {'sum': {'s': keep()}}
    Path.collect()
    with pytest.raises(RuntimeError, match='temporary Collect ItemSpace'):
        bridge['trial'].collect(1.0)
    bridge.clear()


# --------------------------------------------------------------------------
# Invalidation: each edit compared with a new model given the same edit

def _v2():
    return 2 * P.ue()[j] * b + bump


def _v_extra():
    return extra() + j


def _out2():
    return {'sum': {'v': 3 * v(), 'arr': arr()}}


def _shape4():
    return 4.0


def _level5(t):
    return 5.0 + t


def _rate_half():
    return 0.5 * s


def _ue_plain():
    return np.arange(4.0) * k * 2.0


def _path_formula2(k):
    return {'refs': {'w': 2.0}}


def _readd_base(m):
    TB2 = m.new_space('TB2')
    TB2.new_cells('shape', lambda: 7.0)
    m.Path.Trial.remove_bases(m.TrialBase)
    m.Path.Trial.add_bases(TB2)


def _input_on_a_durable_nested_item(m):
    m.Path[2].Trial[1.0, 1].v[()] = 50.0


def _new_member(m):
    m.Path.Trial.new_cells('extra', lambda: 3.0)
    m.Path.Trial.v.formula = _v_extra


def _redeclare(m):
    m.Path.Trial.new_cells('dom', lambda: (2, 0))
    m.Path.Trial.set_collect(over={'j': 'dom'})


EDITS = {
    'trial_cells_formula': lambda m: setattr(m.Path.Trial.v, 'formula', _v2),
    'trial_space_formula': lambda m: setattr(m.Path.Trial, 'formula', _trial_formula5),
    'trial_parameter_renamed': lambda m: setattr(m.Path.Trial, 'formula', _trial_renamed),
    'trial_del_formula': lambda m: m.Path.Trial.del_formula(),
    'domain_reference': lambda m: setattr(m.Path.Trial, 'js', (0, 2)),
    'domain_deleted': lambda m: delattr(m.Path.Trial, 'js'),
    'outputs_deleted': lambda m: delattr(m.Path.Trial, 'collect_outputs'),
    'outputs_formula': lambda m: setattr(m.Path.Trial.collect_outputs, 'formula', _out2),
    'redeclared_domain': _redeclare,
    'declaration_removed': lambda m: m.Path.Trial.set_collect(None),
    'new_member_read': _new_member,
    'deleted_member': lambda m: m.Path.Trial.adj._impl.spmgr.del_cells(
        m.Path.Trial._impl, 'adj'),
    'trial_reference': lambda m: setattr(m.Path.Trial, 'factor', 3.0),
    'inherited_formula': lambda m: setattr(m.TrialBase.shape, 'formula', _shape4),
    'bases_changed': _readd_base,
    'durable_cells_formula': lambda m: setattr(m.Data.level, 'formula', _level5),
    'durable_input': lambda m: m.Data.level.__setitem__(1, 100.0),
    'other_space_reference': lambda m: setattr(m.Curve, 'scale', 3.0),
    'other_itemspace_formula': lambda m: setattr(m.Curve.rate, 'formula', _rate_half),
    'outer_cells_formula': lambda m: setattr(m.Path.ue, 'formula', _ue_plain),
    'outer_space_formula': lambda m: setattr(m.Path, 'formula', _path_formula2),
    'outer_domain': lambda m: setattr(m.Path, 'ks', (2, 3)),
    'outer_reference': lambda m: setattr(m.Path, 'c2', 3.0),
    'global_reference': lambda m: setattr(m, 'G', 1.0),
    'child_space_deleted': lambda m: delattr(m.Path, 'Trial'),
    'input_on_a_durable_nested_item': _input_on_a_durable_nested_item,
}

READS = {
    'collect': lambda m: (m.Path.collect().sum.s,
                          tuple(v.s for v in m.Path.collect().individual.values())),
    'dependent': lambda m: m.Res.total(),
    'durable': lambda m: m.Res.durable(),
    'direct_solver': lambda m: m.Path[2].solve2(),
}


def outcome(m, read):
    try:
        return read(m)
    except Exception as exc:
        return type(exc)


@pytest.mark.parametrize('target', list(READS))
@pytest.mark.parametrize('edit', list(EDITS))
def test_every_edit_invalidates_what_ran_the_child_space(edit, target):
    read = READS[target]
    m = build()
    before = outcome(m, read)
    assert not isinstance(before, type)
    if target != 'durable':
        m.Path[2].Trial.collect(1.0)     # durable items exist too
    EDITS[edit](m)
    got = outcome(m, read)
    fresh = build()
    EDITS[edit](fresh)
    want = outcome(fresh, read)
    assert got == want, (got, want)
    # The solver reads no trial at b = 1.0, where the input is.
    if edit != 'outer_domain' and not (
            target == 'direct_solver' and edit == 'input_on_a_durable_nested_item'):
        assert got != before
    assert_no_private_state(m)
    m.close()
    fresh.close()


# --------------------------------------------------------------------------
# Failures

class Stop(BaseException):
    pass


def _failing_v():
    if mode == 'raise' and k == 2 and b == 2.0:
        return 1 / 0
    if mode == 'base' and k == 2:
        raise Stop('stop')
    if mode == 'reenter':
        return Res.total()
    return 1.0 * j + k


def _failing_dom():
    if mode == 'domain' and k == 3:
        raise KeyError('domain')
    if mode == 'empty' and k == 3:
        return ()
    return (0, 1)


def _failing_out():
    if mode == 'live':
        return {'sum': {'v': P}}
    if mode == 'shape':
        return {'total': {'v': v()}}
    return {'sum': {'v': v()}}


def _deep(t):
    return 1.0 + (deep(t - 1) if t else 0.0)


def _sum_s():
    return {'sum': {'s': solve()}}


def build_failing():
    m = mx.new_model()
    Path = m.new_space('Path', formula='lambda k: None', refs={'ks': KS, 'mode': 'ok'})
    Path.new_cells('solve', 'lambda: Trial.collect(1.0).sum.v + Trial.collect(2.0).sum.v')
    Path.set_collect(over={'k': 'ks'}, outputs=_sum_s)
    Trial = Path.new_space('Trial', formula="lambda b, j: {'refs': {'P': P}}",
                           refs={'mode': 'ok', 'Stop': Stop, 'P': Path})
    Trial.new_cells('dom', _failing_dom)
    Trial.new_cells('v', _failing_v)
    Trial.new_cells('deep', _deep)
    Trial.set_collect(over={'j': 'dom'}, outputs=_failing_out)
    Res = m.new_space('Res', refs={'Path': Path})
    Res.new_cells('total', 'lambda: Path.collect().sum.s')
    Trial.Res = Res
    return m


GOOD = sum(2 * (j + k) for k in KS for j in (0, 1))


@pytest.mark.parametrize('mode, error, match', [
    ('raise', FormulaError, 'ZeroDivisionError'),
    ('base', Stop, None),
    ('domain', FormulaError, 'KeyError'),
    ('empty', FormulaError, 'the collect domain is empty'),
    ('live', FormulaError, 'must return data, not modelx objects'),
    ('shape', FormulaError, "an 'individual'"),
    ('reenter', FormulaError, 'Error'),
])
def test_failures_leave_nothing_behind(mode, error, match):
    m = build_failing()
    m.Path.mode = m.Path.Trial.mode = mode
    with pytest.raises((error, FormulaError)) as info:
        m.Res.total()
    if match is not None:
        assert match in str(info.value)
    del info    # its traceback holds the items
    executor = m._impl.system.executor
    assert not executor.callstack and not executor.callstack.idxstack
    assert not executor.refstack and executor.collect_frame is None
    assert not len(m.Res.total)
    assert not m.Path._impl.collect_runner.data
    m.Path.mode = m.Path.Trial.mode = 'ok'
    assert m.Res.total() == GOOD
    assert not private_impls()
    assert_no_private_state(m)
    m.close()


def test_a_caught_inner_error_releases_the_inner_rollbacks():
    m = build_failing()
    Path = m.Path
    Path.mode = Path.Trial.mode = 'raise'

    def guarded():
        try:
            return Trial.collect(2.0).sum.v
        except ZeroDivisionError:
            return -1.0

    Path.new_cells('guarded', guarded)
    Path.solve.formula = lambda: Trial.collect(1.0).sum.v + guarded()
    rolledback = m._impl.system.executor.rolledback
    start = len(rolledback)
    r = Path.collect().sum.s
    # k = 2 reads -1 for Trial.collect(2.0)
    assert r == 2 * (1 + 2 * 1) + (1 + 2 * 2) - 1 + 2 * (1 + 2 * 3)
    assert len(rolledback) == start
    assert not private_impls()
    assert_no_private_state(m)
    m.close()


def test_deep_recursion_in_inner_items():
    m = build_failing()
    m.Path.Trial.v.formula = lambda: deep(3000) + j
    assert m.Path.collect().sum.s == len(KS) * 2 * (2 * 3001.0 + 1)
    assert not private_impls()
    assert_no_private_state(m)
    m.close()


def test_collect_of_a_private_space_cannot_be_a_cached_argument(model):
    # Review F5 (C3): the bound collect() of a private Space became a key of
    # a durable cache, as the export refuses.
    R = model.new_space('R')
    R.new_cells('g', 'lambda fn: 1.0')
    model.Path.R = R
    model.Path.solve.formula = 'lambda: R.g(Trial.collect) + Trial.collect(1.0).sum.v'
    with pytest.raises(FormulaError, match='cannot take a temporary Collect ItemSpace'):
        model.Path.collect()
    assert not len(R.g)
    model.Path.solve.formula = _solve
    model.Path.collect()
    assert not private_impls()


def _tb_outputs():
    x = 0
    return {'sum': {'v': v()}}


def _tb_v():
    a = 1
    return w() + a


def _tb_w():
    a = 1
    c = 3
    return 1 / j


def _tb_solve():
    z = 0
    return Trial.collect(1.0).sum.v


def _tb_path_outputs():
    return {'sum': {'s': solve()}}


@pytest.mark.parametrize('nested', [False, True])
def test_tracebacks_give_each_formula_its_own_line(nested):
    # Review F9 (C4): each collect() node took the line of the formula below
    # it, one formula per collect level.
    m = mx.new_model()
    if nested:
        Path = m.new_space('Path', formula='lambda k: None', refs={'ks': (1,)})
        Path.new_cells('solve', _tb_solve)
        Path.set_collect(over={'k': 'ks'}, outputs=_tb_path_outputs)
        T = Path.new_space('Trial', formula='lambda b, j: None', refs={'js': (0, 1)})
        expected = [0, 2, 3, 0, 3, 3, 4]
    else:
        T = m.new_space('T1', formula='lambda j: None', refs={'js': (0, 1)})
        expected = [0, 3, 3, 4]
    T.new_cells('v', _tb_v)
    T.new_cells('w', _tb_w)
    T.set_collect(over={'j': 'js'}, outputs=_tb_outputs)
    with pytest.raises(FormulaError, match='ZeroDivisionError'):
        (m.Path if nested else m.T1).collect()
    assert [line for _, line in mx.get_traceback()] == expected
    m.close()
