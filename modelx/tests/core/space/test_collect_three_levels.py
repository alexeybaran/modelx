"""Invalidation of nested collect at three levels, through a solver.

V[d] is collected over d; its child Path[k] over k; Path's child Trial[b, j]
over j. Each edit of a computed model is compared with a new model given the
same edit (the matrix of the independent review, C2).
"""
import pytest

import modelx as mx
from modelx.core.collect import frame_of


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


def _trial_formula(b, j):
    return None


def _trial_formula2(b, j):
    return {'refs': {'bump': 1.0}}


def _path_formula2(k):
    return {'refs': {'pw': 3.0}}


def _v_formula2(d):
    return {'refs': {'vw': 2.0}}


def _v():
    return (P.u() * b + VV.dv() + Data.level(j) + Mkt[j].rate() + G + bump
            + Sub.w() + shape())


def _solve():
    return Trial.collect(1.0).sum.v + Trial.collect(2.0).sum.v


def _solve2():
    # a solver over the inner collect
    return bisect(lambda bb: Trial.collect(bb).sum.v - target(), -50.0, 50.0)


def _v_outputs():
    return {'sum': {'s': solve_v()}, 'individual': {'s': solve_v()}}


def _path_outputs():
    return {'sum': {'s': solve(), 'r': solve2()}}


def _trial_outputs():
    return {'sum': {'v': v()}}


def _out_plus1():
    return {'sum': {'v': v() + 1}}


def _v2():
    return 2.0 * P.u() * b + VV.dv() + Data.level(j)


def build():
    m = mx.new_model()
    m.G = 0.0
    Data = m.new_space('Data')
    Data.new_cells('level', 'lambda t: 1.0 + t')
    Mkt = m.new_space('Mkt', formula='lambda s: None', refs={'sc': 1.0})
    Mkt.new_cells('rate', 'lambda: 0.01 * (s + 1) * sc')
    TB = m.new_space('TB')
    TB.new_cells('shape', 'lambda: 1.0')
    V = m.new_space('V', formula="lambda d: {'refs': {'vw': 1.0}}",
                    refs={'ds': (0, 1), 'vw': 0.0})
    V.new_cells('dv', 'lambda: 10.0 * d * vw')
    V.new_cells('solve_v', 'lambda: Path.collect().sum.s + Path.collect().sum.r')
    V.set_collect(over={'d': 'ds'}, outputs=_v_outputs)
    Path = V.new_space('Path', formula="lambda k: {'refs': {'pw': 1.0}}",
                       refs={'ks': (1, 2), 'pw': 0.0, 'bisect': bisect})
    Path.new_cells('u', 'lambda: k * pw + 0.5')
    Path.new_cells('target', 'lambda: 7.0 * k')
    Path.new_cells('solve', _solve)
    Path.new_cells('solve2', _solve2)
    Path.set_collect(over={'k': 'ks'}, outputs=_path_outputs)
    Trial = Path.new_space('Trial', bases=TB, formula=_trial_formula, refs={
        'P': Path, 'VV': V, 'Data': Data, 'Mkt': Mkt, 'js': (0, 1, 2), 'bump': 0.0})
    Sub = Trial.new_space('Sub')
    Sub.new_cells('w', 'lambda: 0.25 * j')
    Trial.new_cells('v', _v)
    Trial.set_collect(over={'j': 'js'}, outputs=_trial_outputs)
    Res = m.new_space('Res', refs={'V': V})
    Res.new_cells('total', 'lambda: V.collect().sum.s')
    Res.new_cells('durable', 'lambda: V[1].Path[2].Trial.collect(1.0).sum.v')
    Res.new_cells('durable_mid', 'lambda: V[1].Path.collect().sum.s')
    return m


READS = {
    'collect': lambda m: (m.V.collect().sum.s,
                          tuple(x.s for x in m.V.collect().individual.values())),
    'dependent': lambda m: m.Res.total(),
    'durable_inner': lambda m: m.Res.durable(),
    'durable_middle': lambda m: m.Res.durable_mid(),
    'direct_solver': lambda m: m.V[1].Path[2].solve2(),
}


def _input(m):
    m.V[1].Path[2].Trial[1.0, 0].v[()] = 50.0


def _input_changed(m):
    m.V[1].Path[2].Trial[1.0, 0].v[()] = 60.0


def _input_cleared(m):
    m.V[1].Path[2].Trial[1.0, 0].v.clear_at()


def _new_data2(m):
    D2 = m.new_space('Data2')
    D2.new_cells('level', 'lambda t: 3.0 + t')
    m.V.Path.Trial.Data = D2


EDITS = {
    'trial_cells_formula': lambda m: setattr(m.V.Path.Trial.v, 'formula', _v2),
    'inherited_cells_formula': lambda m: setattr(m.TB.shape, 'formula', 'lambda: 4.0'),
    'trial_child_cells_formula': lambda m: setattr(
        m.V.Path.Trial.Sub.w, 'formula', 'lambda: 0.75 * j'),
    'trial_space_formula': lambda m: setattr(m.V.Path.Trial, 'formula', _trial_formula2),
    'middle_space_formula': lambda m: setattr(m.V.Path, 'formula', _path_formula2),
    'outer_space_formula': lambda m: setattr(m.V, 'formula', _v_formula2),
    'trial_outputs': lambda m: setattr(
        m.V.Path.Trial.collect_outputs, 'formula', "lambda: {'sum': {'v': 2 * v()}}"),
    'middle_outputs': lambda m: setattr(
        m.V.Path.collect_outputs, 'formula', "lambda: {'sum': {'s': solve(), 'r': 0.0}}"),
    'trial_domain': lambda m: setattr(m.V.Path.Trial, 'js', (0, 2)),
    'middle_domain': lambda m: setattr(m.V.Path, 'ks', (2,)),
    'durable_cells_formula': lambda m: setattr(m.Data.level, 'formula', 'lambda t: 2.0 + t'),
    'durable_input': lambda m: m.Data.level.__setitem__(1, 9.0),
    'other_items_cells': lambda m: setattr(m.Mkt.rate, 'formula', 'lambda: 0.03 * s'),
    'other_items_space_formula': lambda m: setattr(
        m.Mkt, 'formula', "lambda s: {'refs': {'sc': 2.0}}"),
    'other_reference': lambda m: setattr(m.Mkt, 'sc', 3.0),
    'global_reference': lambda m: setattr(m, 'G', 1.0),
    'trial_reference_to_a_new_space': _new_data2,
    'middle_cells_formula': lambda m: setattr(m.V.Path.u, 'formula', 'lambda: k * pw + 1.5'),
    'middle_target_formula': lambda m: setattr(m.V.Path.target, 'formula', 'lambda: 9.0 * k'),
    'outer_cells_formula': lambda m: setattr(m.V.dv, 'formula', 'lambda: 20.0 * d * vw'),
    'trial_redeclared': lambda m: m.V.Path.Trial.set_collect(
        over={'j': 'js'}, outputs=_out_plus1),
    'middle_parameters': lambda m: setattr(m.V.Path, 'parameters', ('k', 'extra')),
    'inner_new_input_direct': _input,
    'trial_reference': lambda m: setattr(m.V.Path.Trial, 'bump', 0.5),
}
TWO_STEP = {'input_changed_direct': (_input, _input_changed),
            'input_cleared_direct': (_input, _input_cleared)}


def outcome(m, read):
    try:
        return read(m)
    except Exception as exc:
        return type(exc)


@pytest.mark.parametrize('target', list(READS))
@pytest.mark.parametrize('edit', list(EDITS) + list(TWO_STEP))
def test_every_edit_at_three_levels(edit, target):
    read = READS[target]
    m = build()
    if edit in TWO_STEP:
        TWO_STEP[edit][0](m)
    before = outcome(m, read)
    assert not isinstance(before, type)
    outcome(m, READS['collect'])
    outcome(m, READS['durable_middle'])
    (EDITS[edit] if edit in EDITS else TWO_STEP[edit][1])(m)
    got = outcome(m, read)
    fresh = build()
    if edit in TWO_STEP:
        TWO_STEP[edit][0](fresh)
        TWO_STEP[edit][1](fresh)
    else:
        EDITS[edit](fresh)
    assert got == outcome(fresh, read)
    for node in m._impl.tracegraph.nodes:
        assert frame_of(node[0]) is None
    executor = m._impl.system.executor
    assert not executor.callstack and executor.collect_frame is None
    m._impl._check_sanity()
    m.close()
    fresh.close()


def test_a_direct_child_follows_an_edit_of_its_space_formula():
    # Review C5: a Direct child kept the Space formula it was made with
    m = mx.new_model()
    V = m.new_space('V', formula='lambda d: None')
    Path = V.new_space('Path', formula="lambda k: {'refs': {'pw': 1.0}}", refs={'pw': 0.0})
    Path.new_cells('u', 'lambda: k * pw')
    assert m.V[1].Path[2].u() == 2.0
    Path.formula = _path_formula2
    assert m.V[1].Path[2].u() == 6.0
    m.close()
