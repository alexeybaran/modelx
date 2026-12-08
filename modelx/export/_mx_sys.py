import sys
import collections
import pickle
from importlib import import_module
import pathlib
from types import BuiltinMethodType, MethodType
from typing import Dict
try:
    has_io = True
    from . import _mx_io
except ImportError:
    has_io = False


class BaseMxObject:

    __slots__ = ()


class BaseParent(BaseMxObject):

    # Annotations only: they create no class attributes and so never
    # conflict with the __slots__ of a subclass.
    __slots__ = ()

    _mx_spaces: Dict[str, 'BaseSpace']
    _parent: 'BaseParent'
    _model: 'BaseModel'
    _name: str

    def _mx_walk(self, skip_self: bool = False):
        """Generator yielding spaces in breadth-first order"""
        if skip_self:
            que = collections.deque(self._mx_spaces.values())
        else:
            que = collections.deque([self])
        while que:
            parent = que.popleft()
            yield parent
            for child in parent._mx_spaces.values():
                que.append(child)

    def _mx_assign_refs(self, io_data, pickle_data):
        raise NotImplementedError


class BaseModel(BaseParent):

    path = pathlib.Path(__file__).parent

    def _mx_load_io(self):

        ios = {}
        io_data = {}
        if has_io:
            for k, v in _mx_io.ios.items():
                cls = io_types[v['type']]
                load_from = self.path / k
                ios[k] = cls(k, load_from, v)

            for k, v in _mx_io.iospecs.items():
                cls = iospec_types[v['type']]
                io_data[k] = cls(ios[v['io']], v['kwargs']).load_value()

        p = self.path / '_mx_pickled'
        if p.exists():
            with open(p, mode='rb') as f:
                pickle_data = pickle.load(f)
        else:
            pickle_data = {}

        _mx_loading[0] += 1     # References assigned while loading change nothing computed
        try:
            for m_or_s in self._mx_walk():
                m_or_s._mx_assign_refs(io_data, pickle_data)
        finally:
            _mx_loading[0] -= 1
        _mx_watch_static(self)

    def __setattr__(self, name, value):
        """A Reference set on a loaded model clears every computed value
        (see :func:`_mx_clear_model`)."""
        same = getattr(self, name, _mx_unset) is value
        object.__setattr__(self, name, value)
        if (not same and name[:1] != '_' and not _mx_loading[0]
                and name not in getattr(self, '_mx_spaces', (name,))):
            # each static Space holds a copy of the model's References it reads
            for space in self._mx_walk(skip_self=True):
                if name in getattr(sys.modules[type(space).__module__],
                                   '_v_model_refs_' + space._name, ()):
                    object.__setattr__(space, name, value)
            _mx_clear_model(self)


# Models loading their References (BaseModel._mx_load_io): a Reference assigned meanwhile is
# its initial value, not a change.
_mx_loading = [0]
_mx_unset = object()


def _mx_static_setattr(self, name, value):
    """``__setattr__`` of a static Space of a loaded model: a Reference set clears every
    computed value of the model (see :func:`_mx_clear_model`). Setting the object a Reference
    already holds changes nothing."""
    same = getattr(self, name, _mx_unset) is value
    object.__setattr__(self, name, value)
    if not same and name[:1] != '_':
        spaces = getattr(self, '_mx_spaces', None)     # None: an object being built
        if spaces is not None and name not in spaces and _mx_is_static(self):
            _mx_clear_model(self._model)


_mx_watched_classes = {}


def _mx_reported_class(cls):
    """``__class__`` of a watched subclass: the generated class for the watched instances, the
    real class for instances of a class derived from it."""
    def get(self):
        t = type(self)
        return cls if _mx_watched_classes.get(cls) is t else t
    return get


def _mx_watched_reduce_ex(self, protocol):
    """Pickle and copy a watched static Space as an instance of its generated class (the
    watched subclass is private and cannot be found by name). A copy is not watched."""
    rv = object.__reduce_ex__(self, protocol)
    if (isinstance(rv, tuple) and len(rv) > 1 and isinstance(rv[1], tuple) and rv[1]
            and rv[1][0] is type(self)):
        rv = (rv[0], (self.__class__,) + rv[1][1:]) + rv[2:]
    return rv


def _mx_watch_static(model):
    """Give each static Space of ``model`` a subclass of its class that clears the model when a
    Reference is set. Only static Spaces pay for the hook: the subclass reports the original class
    as ``__class__``, so ItemSpaces (made by ``_mx_base.__class__(self)``) are of the original
    class and their attribute sets stay plain. A class that cannot change (a compiled Space)
    keeps its behaviour, and so does every Space of a compiled runtime (modelx-cython strips
    the model's ``__setattr__``: a compiled model does not clear on a Reference set)."""
    if '__setattr__' not in vars(BaseModel):
        return
    for space in model._mx_walk(skip_self=True):
        cls = type(space)
        if cls in _mx_watched_classes.values():
            continue
        try:
            sub = _mx_watched_classes.get(cls)
            if sub is None:
                sub = type(cls.__name__, (cls,), {
                    '__slots__': (), '__module__': cls.__module__,
                    '__setattr__': _mx_static_setattr,
                    '__reduce_ex__': _mx_watched_reduce_ex,
                    '__class__': property(_mx_reported_class(cls))})
                # code that reads the slots of type(space) (bind) sees the generated class's
                sub.__slots__ = getattr(cls, '__slots__', ())
                _mx_watched_classes[cls] = sub
            space.__class__ = sub
        except TypeError:   # a compiled (extension or final) class
            return


def _mx_is_static(space):
    """True if ``space`` is a static Space of a built model: each Space up to the model is its
    parent's child Space of its name (not an ItemSpace, a Space in one, or one being built)."""
    while True:
        parent = getattr(space, '_parent', None)
        if parent is None:
            return False
        children = getattr(parent, '_mx_spaces', None)
        if children is None or children.get(space._name) is not space:
            return False
        if isinstance(parent, BaseModel):
            return True
        space = parent


def _mx_clear_model(model):
    """Forget every value computed in ``model``: Cells caches, ItemSpaces and collect()
    results of every static Space. Called when a Reference of the loaded model is set (ALM fork,
    PC3). An exported model has no dependency graph, so it clears everything that could depend
    on the Reference, as live modelx would clear its dependents; values given as inputs
    (``_mx_input_values``) are kept. Set References while no calculation runs."""
    for space in model._mx_walk(skip_self=True):
        lock = getattr(space, '_mx_lock', None)
        if lock is not None:
            lock.acquire()
        try:
            names = getattr(sys.modules[type(space).__module__],
                            '_v_cells_names_' + space._name, ())
            for name in names:
                cache = getattr(space, '_v_' + name, None)
                if type(cache) is dict:
                    cache.clear()
                elif hasattr(space, '_has_' + name):
                    object.__setattr__(space, '_has_' + name, False)
                    object.__setattr__(space, '_v_' + name, None)
            items = getattr(space, '_mx_itemspaces', None)
            if items:
                items.clear()
            collect = getattr(space, '_mx_collect_cache', None)
            if collect:
                collect.clear()
        finally:
            if lock is not None:
                lock.release()


class BaseSpace(BaseParent):

    # Subclasses generated with use_slots=False declare no __slots__ of
    # their own and so still get a __dict__, exactly as before.
    __slots__ = ()

    # Instance variables
    _mx_is_cells_set: bool
    _mx_cells: dict

    @property
    def _cells(self):
        if not self._mx_is_cells_set:
            for name in getattr(sys.modules[self.__class__.__module__],
                                "_v_cells_names_" + self._name):
                self._mx_cells[name] = getattr(self, name)
            self._mx_is_cells_set = True

        return self._mx_cells


    def _mx_is_in(self, parent: BaseParent):
        p = self
        while True:
            if p is parent:
                return True
            elif p is None:
                return False
            else:
                p = p._parent


    def _mx_get_object(self, keys):
        obj = self
        for name in keys:
            if name[0] == ".":
                for _ in name[1:]:
                    obj = obj._parent
            else:
                obj = getattr(obj, name)

        return obj


# The versions of the collect hook this runtime calls. See the page
# "collect hook" of the modelx reference: a compiled Space class takes
# over collect() by defining _mx_collect_hook and _mx_collect_hook_version.
COLLECT_HOOK_VERSIONS = (1,)

# The cache key, for the same arguments, of the domain tuple a result was last read with
_SAME_DOMAIN = object()


# id() of the private ItemSpaces that collect() is evaluating
_PRIVATE_ROOTS = set()


def _is_private(space):
    roots = space._mx_roots
    for root in roots:
        if id(root) in _PRIVATE_ROOTS:
            return True
    return False


def check_private_args(callee, args):
    """Refuse a private collect item as an argument of a public cached call.

    As in modelx: the cache would keep the item alive, and the value could
    depend on it after it is released. Called on a cache miss only, while
    collect() evaluates private items.
    """
    pending = list(args)
    while pending:
        value = pending.pop()
        kind = type(value)
        if kind is tuple or kind is frozenset:
            pending.extend(value)
            continue
        if isinstance(value, MethodType):
            value = value.__self__
        if isinstance(value, BaseSpace) and _is_private(value):
            if not (isinstance(callee, BaseSpace) and _is_private(callee)):
                raise RuntimeError(
                    'A cached external formula cannot take a temporary '
                    'Collect ItemSpace argument')


def release_private_item(item):
    """Release an item deleted from a private collect item, as collect()
    releases its items. A deleted Direct item is left as it is: a value
    can still hold it, as in modelx, where the graph clears such values."""
    if _PRIVATE_ROOTS and _is_private(item):
        release_collect_item(item)


def release_collect_item(item):
    """Break the links that keep a private ItemSpace tree alive."""
    _PRIVATE_ROOTS.discard(id(item))
    pending = [item]
    owned = set()
    candidates = []
    while pending:
        space: BaseSpace = pending.pop()
        owned.add(id(space))
        names = getattr(sys.modules[type(space).__module__], '_v_collect_refs_' + space._name, ())
        if names:
            candidates.append((space, names))
        pending.extend(space._mx_spaces.values())
        space._mx_spaces.clear()
        try:
            nested = space._mx_itemspaces
        except AttributeError:
            nested = None
        if nested is not None:
            pending.extend(nested.values())
            nested.clear()
        space._mx_cells.clear()
        space._mx_roots.clear()
        cache = getattr(space, '_mx_collect_cache', None)
        if cache:
            cache.clear()   # collect() results of a Space in the item
        space._space = None
        space._parent = None

    for space, names in candidates:
        for name, is_cell in names:
            value = getattr(space, name, None)
            if is_cell:
                if not isinstance(value, (MethodType, BuiltinMethodType)):
                    continue
                value = value.__self__
            if id(value) in owned:
                setattr(space, name, None)


def collect_from_space(space, domain, item, args, cache):
    """Evaluate ``collect()`` of an exported Space.

    ``domain`` is the value of the domain, ``item(c)`` a private ItemSpace
    at coordinate ``c``, ``args`` the other Space parameters in signature
    order, and ``cache`` the Space's dict of results.

    A result is read again without normalizing the domain when the arguments
    are equal and the domain is the very tuple object it was last read with:
    a tuple cannot change, so its coordinates are those of the result.
    """
    from ._mx_collect import Accumulator, CollectResult, normalize_domain, prepare_output

    same = (_SAME_DOMAIN, args)
    if type(domain) is tuple:
        held = cache.get(same)
        if held is not None and held[0] is domain:
            return held[1]
    coords = normalize_domain(domain)
    key = (coords, args)
    result = cache.get(key)
    if result is not None:
        if type(domain) is tuple:
            cache[same] = (domain, result)
        return result

    if _PRIVATE_ROOTS:
        check_private_args(space, args)
    cls = type(space)
    # A hook of version 1 takes over collect() of a Space outside
    # ItemSpaces only. modelx evaluates the copy of the Space in an ItemSpace.
    hook = None if space._mx_roots else getattr(cls, '_mx_collect_hook', None)
    if hook is not None:
        version = getattr(cls, '_mx_collect_hook_version', None)
        if type(version) is not int or version not in COLLECT_HOOK_VERSIONS:
            raise RuntimeError(
                "%s.%s defines _mx_collect_hook version %r; this exported "
                "model calls version %s" % (
                    cls.__module__, cls.__qualname__, version,
                    ', '.join(map(str, COLLECT_HOOK_VERSIONS))))
        result = hook(space, coords, args)
        if result is not None and type(result) is not CollectResult:
            raise TypeError(
                "_mx_collect_hook must return a CollectResult of _mx_collect "
                "or None, not %s" % type(result).__name__)

    if result is None and hook is None:
        workers = getattr(space._model, '_mx_collect_workers', 1)
        if type(workers) is not int or workers < 1:
            raise ValueError('_mx_collect_workers must be a positive int, not %r' % (workers,))
        if workers > 1 and not getattr(sys, '_is_gil_enabled', lambda: True)():
            from ._mx_collect import _collect_once
            result = _collect_once(space, coords, item, cache, key, workers)

    if result is None:
        accumulator = Accumulator()
        for coordinate in coords:
            root = item(coordinate)
            try:
                _PRIVATE_ROOTS.add(id(root))
                outputs = prepare_output(root.collect_outputs(), (BaseMxObject,))
            finally:
                release_collect_item(root)
                del root
            accumulator.add(coordinate, outputs)
        result = accumulator.result()
    result = cache.setdefault(key, result)
    if type(domain) is tuple:
        cache[same] = (domain, result)
    return result


class MiniBaseSharedIO:

    def __init__(self, path, load_from, kwargs):
        self.path = path
        self.load_from = load_from
        self.kwargs = kwargs

    def __getattr__(self, item):
        return self.kwargs[item]

    def load_io(self, root):
        raise NotImplementedError


class MiniBaseIOSpec:

    def __init__(self, io, kwargs):
        self._io = io
        self.kwargs = kwargs

    def load_value(self):
        raise NotImplementedError


class MiniPandasIO(MiniBaseSharedIO):

    def load_io(self, root):
        pass


class MiniPandasData(MiniBaseIOSpec):

    def load_value(self):
        self._on_unserialize(self.kwargs)
        return self._value

    def _on_unserialize(self, state):
        if self._io.file_type is None:
            self._io.file_type = state["filetype"]
        self._read_args = state["read_args"]
        if "squeeze" in state:
            self._squeeze = state["squeeze"]
        elif "squeeze" in self._read_args:
            self._squeeze = self._read_args.pop("squeeze")
        else:
            self._squeeze = False
        self.name = state["name"]
        self._sheet = state["sheet"] if "sheet" in state else None
        self._read_pandas()

    def _read_pandas(self):
        import pandas as pd

        if self._io.file_type == "excel":
            self._value = pd.read_excel(
                self._io.load_from, **self._read_args)
        elif self._io.file_type == "csv":
            self._value = pd.read_csv(
                self._io.load_from, **self._read_args)
        else:
            raise ValueError

        if self._squeeze:
            self._value = self._value.squeeze("columns")

        if isinstance(self._value, pd.Series):
            self._value.name = self.name

        if hasattr(self, "_is_hidden") and self._is_hidden:
            self._value._mx_dataclient = self


io_types = {
    'PandasIO': MiniPandasIO
}


iospec_types = {
    'PandasData': MiniPandasData
}

