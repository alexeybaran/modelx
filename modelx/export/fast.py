"""Build an export-compatible model in memory, without importing a package."""
from contextlib import contextmanager
from functools import lru_cache, wraps
from pathlib import Path
from types import SimpleNamespace
import pickle
import sys
import threading

from . import _mx_sys
from .exporter import (
    BaseSpace, Cells, resolve_locked_spaces,
    DataManager, MacroTranslator, ModelTranslator, SpaceTranslator,
    MODEL_VAR, SPACE_CLS_PREFIX, SPACE_MODULE, SPACE_PKG_PREFIX, normalize,
)

try:
    from ._fastcache import cached
except ModuleNotFoundError as e:
    if e.name != __package__ + "._fastcache":
        raise
    cached = None


class _Model(_mx_sys.BaseModel):
    def _mx_load_io(self):
        # Inputs are assigned below after all generated objects exist.
        pass


class _Space(_mx_sys.BaseSpace):
    __slots__ = ()

    @property
    def _cells(self):
        # The standalone implementation finds these names in sys.modules.
        if not self._mx_is_cells_set:
            for name in self._mx_cell_names:
                self._mx_cells[name] = getattr(self, name)
            self._mx_is_cells_set = True
        return self._mx_cells


_runtime = SimpleNamespace(BaseModel=_Model, BaseSpace=_Space,
                           import_module=_mx_sys.import_module)


class _MemoryTranslator(SpaceTranslator):
    # Cache only source and signature metadata. Retaining the transformer
    # itself would retain the entire CST, its scopes and their metadata.
    _transform = staticmethod(lru_cache(maxsize=32)(SpaceTranslator._transform))


def _shared_spaces(model):
    """A parameterized root can itself be a shared lookup table."""
    shared = {s.name for s in model.spaces.values() if s.formula is None}
    pending = [model]
    while pending:
        parent = pending.pop()
        pending.extend(parent.spaces.values())
        for ref in parent.refs.values():
            if isinstance(ref, (Cells, BaseSpace)) and ref._is_valid():
                root = ref._idtuple[1]
                if parent is model or root != parent._idtuple[1]:
                    shared.add(root)
    return resolve_locked_spaces(model, shared)


class _ThreadTable(threading.local):
    """One immutable snapshot, materialized once in each reading thread."""

    def __init__(self, payload):
        self.value = pickle.loads(payload)


def _free_threaded():
    return hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()


def _is_table(value):
    pd = sys.modules.get('pandas')
    return pd is not None and isinstance(value, (pd.DataFrame, pd.Series, pd.Index))


def _snapshot(formula):
    @wraps(formula)
    def evaluate(*args, **kwargs):
        result = formula(*args, **kwargs)
        if _is_table(result):
            # Seal the table under the export lock, before any worker sees it.
            return _ThreadTable(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
        return result
    return evaluate


def _local_result(method):
    @wraps(method)
    def read(*args, **kwargs):
        result = method(*args, **kwargs)
        return result.value if type(result) is _ThreadTable else result
    return read


def _table_ref(name, member, table):
    """Keep the original slot or dict entry for explicit overrides."""
    def read(obj):
        value = member.__get__(obj) if member else vars(obj)[name]
        return table.value if value is table else value

    def assign(obj, value):
        # ItemSpace construction copies a reference from the current thread.
        if value is table.value:
            value = table
        if member:
            member.__set__(obj, value)
        else:
            vars(obj)[name] = value

    return property(read, assign)


def _isolate_refs(obj, tables):
    cls = type(obj)
    for name in vars(cls).get('__slots__') or vars(obj):
        value = getattr(obj, name, None)
        table = tables.get(id(value))
        if table is not None:
            setattr(cls, name, _table_ref(name, vars(cls).get(name), table))
            setattr(obj, name, value)


def _classes(parent, data, use_slots, locked):
    """Link child namespaces exactly where the package would import them."""
    ns = {'__name__': __name__, '_mx_sys': _runtime}
    for name, space in parent.spaces.items():
        if space.spaces:
            ns[SPACE_PKG_PREFIX + normalize(name)] = SimpleNamespace(**{
                SPACE_MODULE: _classes(space, data, use_slots, locked)})

    source = _MemoryTranslator(parent, data, use_slots, locked).class_defs
    exec(compile(source, '<modelx %s>' % parent.fullname, 'exec'), ns)
    for name, space in parent.spaces.items():
        cls = ns[SPACE_CLS_PREFIX + normalize(name)]
        cls._mx_cell_names = ns['_v_cells_names_' + normalize(name)]
        shared = space.fullname in locked
        isolate = shared and _free_threaded()
        for key, cell in space.cells.items():
            if not cell.is_cached:
                continue
            attr = normalize(key)
            method = getattr(cls, attr)
            if cached is not None and use_slots:
                method = cached(cls, method, shared)
            if isolate:
                formula = '_f_' + attr
                setattr(cls, formula, _snapshot(getattr(cls, formula)))
                method = _local_result(method)
            setattr(cls, attr, method)
    return SimpleNamespace(**ns)


def _build(model, use_slots):
    data = DataManager(model)
    ns = {'__name__': __name__, '_mx_sys': _runtime, 'threading': threading,
          SPACE_MODULE: _classes(model, data, use_slots, _shared_spaces(model))}
    source = ModelTranslator(model, data, use_lock=True).class_defs
    exec(compile(source, '<modelx %s>' % model.name, 'exec'), ns)
    result = ns[SPACE_CLS_PREFIX + normalize(model.name)]()
    result.path = model.path if model.path is not None else Path.cwd()
    # DataFrame.__deepcopy__ can leave mutable objects in object columns
    # shared with the source. A single pickle preserves reference aliases.
    io = {k: s.value for k, s in data.iospecs.items()}
    inputs, values = pickle.loads(pickle.dumps((io, data.pickle_data),
                                               protocol=pickle.HIGHEST_PROTOCOL))
    tables = {}
    if _free_threaded():
        for value in (*inputs.values(), *values.values()):
            if _is_table(value):
                table = _ThreadTable(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
                table.value = value  # Preserve aliases in the initial input graph.
                tables[id(value)] = table
    for obj in result._mx_walk():
        obj._mx_assign_refs(inputs, values)
        if tables:
            _isolate_refs(obj, tables)
    if model.macros:
        macros = {MODEL_VAR: result, normalize(model.name): result}
        exec(MacroTranslator(model).macro_defs, macros)
        for name in model.macros:
            setattr(result, name, macros[normalize(name)])
    return result


@contextmanager
def execution(model, mode, use_slots):
    if mode != 'fast':
        raise ValueError("Expected mode='fast'")
    yield _build(model, use_slots)
