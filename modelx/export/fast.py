"""Build an export-compatible model in memory, without importing a package."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import pickle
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
        if cached is not None and use_slots:
            for key, cell in space.cells.items():
                if cell.is_cached:
                    attr = normalize(key)
                    setattr(cls, attr, cached(cls, getattr(cls, attr),
                                              space.fullname in locked))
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
    for obj in result._mx_walk():
        obj._mx_assign_refs(inputs, values)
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
