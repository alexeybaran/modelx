"""Build an export-compatible model in memory, without importing a package."""
import ast
import builtins
from contextlib import contextmanager
from functools import lru_cache, wraps
from inspect import Parameter
from pathlib import Path
from types import CodeType, FunctionType, SimpleNamespace
from typing import NamedTuple, Optional
import pickle
import sys
import symtable
import threading

from . import _mx_sys
from .exporter import (
    BaseSpace, Cells, resolve_locked_spaces,
    DataManager, MacroTranslator, ModelTranslator, SpaceTranslator,
    MODEL_VAR, SPACE_CLS_PREFIX, SPACE_MODULE, SPACE_PKG_PREFIX, normalize,
)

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

    def __init__(self, parent, data, use_slots, locked, direct):
        super().__init__(parent, data, use_slots, locked)
        self.direct = direct

    def _formula_defs(self, space):
        plan = self.direct.get(space.fullname)
        if plan is None:
            return super()._formula_defs(space)
        specs = plan[0]
        if len(specs) == len(space.cells):
            return {}, '', set()
        return super()._formula_defs(space, skip=specs)

    def _base_class(self, space):
        return 'DirectSpace' if space.fullname in self.direct else 'BaseSpace'

    def _bind_item(self, space):
        fullname = space.fullname
        if fullname in self.direct or (space.spaces and any(
                name.startswith(fullname + '.') for name in self.direct)):
            # Parameters and relative References have been copied here. Bind
            # before another worker can find the new subtree in the registry.
            return '\n            _mx_sys.bind_direct(_mx_s)'
        return ''


_SPECIAL_NAMES = frozenset({'_self', '_space', '_model', '_parent', '_name', '_cells'})
_BUILTINS = vars(builtins)
_BUILTIN_NAMES = frozenset(name for name in _BUILTINS
                           if not (name.startswith('__') and name.endswith('__')))
_FRAME_NAMES = {'dir', 'eval', 'exec', 'globals', 'locals', 'super', 'vars',
                '__builtins__', '__class__', '__name__', '__file__'}
_FRAME_ATTRS = {'_getframe', 'currentframe', '__globals__', 'f_globals', 'f_locals'}
_ADAPTER_GLOBALS = {'__name__': __name__}
_memoize = lru_cache(maxsize=None)


class _FormulaSpec(NamedTuple):
    code: CodeType
    params: tuple
    defaults: Optional[tuple]
    doc: Optional[str]
    annotations: dict
    cached: bool
    stable_globals: bool
    facade_lookup: bool


@lru_cache(maxsize=512)
def _method_code(params):
    """Arrange for public calls to pass a complete positional key."""
    key = '_mx_cell'
    while key in params:
        key += '_'
    args = ', '.join(params)
    signature = ', '.join(('_self', *params))
    ns = {}
    exec(f'def make({key}):\n'
         f'    def method({signature}):\n'
         f'        return _self._mx_methods[{key}]({args})\n'
         f'    return method\n', ns)
    return ns['make'](None).__code__


def _symbol_tables(table):
    yield table
    for child in table.get_children():
        yield from _symbol_tables(child)


def _direct_formulas(space, params):
    """Accept formulas whose globals mean the same thing on an export Space."""
    cells = dict(space.cells)
    cell_names = set(cells)
    refs = {name for name in space.refs if not name.startswith('_')}
    children = set(space.spaces)
    names = cell_names | refs | children | params | _SPECIAL_NAMES
    if any(normalize(name) != name for name in names):
        return None, 'normalized name'
    if cell_names & (refs | children | params):
        return None, 'overlapping cell binding'

    subscriptable_cells = cell_names | {name for name in refs if isinstance(space.refs[name], Cells)}
    arities = {name: len(cell.formula.signature.parameters) for name, cell in cells.items()
               if cell.is_cached}
    bound_calls = set()
    specs, bindings = {}, set()
    reasons = {}
    for name, cell in cells.items():
        spec, reason = _formula_spec(cell, cell_names, refs,
                                     subscriptable_cells, arities)
        if spec is None:
            if reason in {'global assignment or class definition', 'frame-dependent attribute',
                          'frame-dependent global'}:
                return None, {name: reason}
            reasons[name] = reason
            continue
        spec, facade_globals, calls = spec
        specs[name] = spec
        bindings.update(facade_globals)
        bound_calls.update(calls)
    if not specs:
        return None, reasons
    # Translated Cells are available as ordinary bound methods in direct
    # formulas. Only a direct Cell can bypass its public method.
    bound_calls.intersection_update(specs)
    return (specs, frozenset(bindings - specs.keys()), frozenset(bound_calls)), reasons


def _formula_spec(cell, cell_names, refs, subscriptable_cells, arities):
    formula = cell.formula
    f = formula.func
    if not formula.source or f.__closure__ or f.__code__.co_freevars:
        return None, 'missing source or closure'
    signature = formula.signature
    if any(p.kind != Parameter.POSITIONAL_OR_KEYWORD
           or p.name == '_self' or p.name.startswith('__')
           for p in signature.parameters.values()):
        return None, 'extended signature'
    node = ast.parse(formula.source).body[0]
    if isinstance(node, ast.Expr):
        node = node.value
    if not isinstance(node, (ast.FunctionDef, ast.Lambda)) or getattr(node, 'decorator_list', ()):
        return None, 'function definition'
    if any(not isinstance(default, ast.Constant) for default in node.args.defaults):
        return None, 'nonliteral default'
    annotations = {}
    annotated = [(a.arg, a.annotation) for a in node.args.args]
    annotated.append(('return', getattr(node, 'returns', None)))
    for key, annotation in annotated:
        if annotation is None:
            continue
        if isinstance(annotation, ast.Constant):
            annotations[key] = annotation.value
        elif (isinstance(annotation, ast.Name) and annotation.id in _BUILTIN_NAMES
              and annotation.id not in (refs | cell_names)):
            annotations[key] = _BUILTINS[annotation.id]
        else:
            return None, 'extended signature'
    if cell.is_cached:
        # Export's public cache wrapper copies parameter annotations only.
        annotations.pop('return', None)

    nodes = tuple(ast.walk(node))
    calls = {n.func: n for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    bound_calls = set()
    subscriptions, values = set(), set()
    for n in nodes:
        if isinstance(n, (ast.Global, ast.ClassDef)):
            return None, 'global assignment or class definition'
        if isinstance(n, ast.Attribute):
            if n.attr in _FRAME_ATTRS:
                return None, 'frame-dependent attribute'
            if n.attr.startswith('__') and not n.attr.endswith('__'):
                return None, 'private attribute'
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in subscriptable_cells:
            subscriptions.add(n.value.id)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in cell_names:
            if n not in calls:
                values.add(n.id)
            elif n.id in arities:
                call = calls[n]
                if (call.keywords or len(call.args) != arities[n.id]
                        or any(isinstance(a, ast.Starred) for a in call.args)):
                    bound_calls.add(n.id)

    table = symtable.symtable(formula.source, f.__code__.co_filename, 'exec')
    globals_ = set()
    for scope in _symbol_tables(table):
        for symbol in scope.get_symbols():
            key = symbol.get_name()
            if key == '_self' and symbol.is_local():
                return None, 'local binding of _self'
            if symbol.is_global() and symbol.is_referenced():
                globals_.add(key)
    if subscriptions & globals_:
        return None, 'Cells subscription'
    if globals_ & _FRAME_NAMES:
        return None, 'frame-dependent global'
    if any(key.startswith('__') and not key.endswith('__') for key in globals_):
        return None, 'private global'

    # Export qualifies ordinary globals, including missing attributes. A
    # builtin is qualified only if the exporter's module declares a Cell
    # or Reference of that name. Parameters and child Spaces do not do so.
    facade_globals = globals_ - (_BUILTIN_NAMES - refs) - cell_names
    spec = _FormulaSpec(f.__code__, tuple(signature.parameters), f.__defaults__,
                        f.__doc__, annotations, cell.is_cached,
                        not (facade_globals - {'_self'}), bool(values & globals_))
    return (spec, facade_globals | (globals_ & cell_names), bound_calls), 'direct'


class _FormulaBuiltins(dict):
    """Resolve globals that need a lookup on the facade at call time."""
    __slots__ = ('space',)

    def __init__(self, space):
        self.space = space

    def __missing__(self, name):
        space = self.space
        cls = type(space)
        if name in cls._mx_bindings or name in cls._mx_formulas:
            return getattr(space, name)
        return _BUILTINS[name]


class _DirectSpace(_Space):
    __slots__ = ('_mx_namespace', '_mx_methods', '_mx_exact_builtins')
    _mx_thread_refs = frozenset()

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        namespace = getattr(self, '_mx_namespace', None)
        if namespace is not None:
            cls = type(self)
            if name in cls._mx_formulas:
                if self._mx_methods is namespace:
                    self._mx_methods = {key: namespace[key] for key in cls._mx_formulas}
                namespace[name] = value
            elif name in cls._mx_bindings and name not in cls._mx_thread_refs and name != '_self':
                namespace[name] = value

    def __delattr__(self, name):
        super().__delattr__(name)
        namespace = getattr(self, '_mx_namespace', None)
        if namespace is not None:
            cls = type(self)
            if name in cls._mx_formulas:
                namespace[name] = (getattr(self, name) if name in cls._mx_bound_calls
                                   else self._mx_methods[name])
            elif name in cls._mx_bindings and name != '_self':
                # Deleting an override can expose a translated Cell method.
                if name not in cls._mx_thread_refs and hasattr(self, name):
                    namespace[name] = getattr(self, name)
                    return
                namespace.pop(name, None)
                # A deleted Reference must still raise AttributeError on a
                # cache miss. Promote its evaluators to the dynamic lookup
                # path while keeping existing results and held methods.
                for memo in self._mx_exact_builtins:
                    formula = memo.evaluate
                    memo.evaluate = FunctionType(
                        formula.__code__, namespace, formula.__name__, formula.__defaults__)
                self._mx_exact_builtins.clear()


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
        if member:
            value = member.__get__(obj)
        else:
            try:
                value = vars(obj)[name]
            except KeyError:
                raise AttributeError(name) from None
        return table.value if value is table else value

    def assign(obj, value):
        # ItemSpace construction copies a reference from the current thread.
        if value is table.value:
            value = table
        if member:
            member.__set__(obj, value)
        else:
            vars(obj)[name] = value

    def delete(obj):
        if member:
            member.__delete__(obj)
        else:
            try:
                del vars(obj)[name]
            except KeyError:
                raise AttributeError(name) from None

    return property(read, assign, delete)


def _isolate_refs(obj, tables):
    cls = type(obj)
    for name in vars(cls).get('__slots__') or vars(obj):
        value = getattr(obj, name, None)
        table = tables.get(id(value))
        if table is not None:
            setattr(cls, name, _table_ref(name, vars(cls).get(name), table))
            setattr(obj, name, value)
            if isinstance(obj, _DirectSpace):
                cls._mx_thread_refs |= {name}


class _UnaryMemo(dict):
    """Use a scalar dictionary key and Python only on a cache miss."""
    __slots__ = ('evaluate',)

    def __missing__(self, key):
        result = self.evaluate(key)
        self[key] = result
        return result


class _LockedMemo(_UnaryMemo):
    __slots__ = ('lock',)

    def __missing__(self, key):
        with self.lock:
            if key in self:
                return self[key]
            return super().__missing__(key)


class _ZeroMemo:
    """Keep a single result and publish it only after successful evaluation."""

    __slots__ = ('evaluate', 'lock', 'ready', 'value')

    def __init__(self, evaluate, lock):
        self.evaluate = evaluate
        self.lock = lock
        self.ready = False

    def read(self):
        if not self.ready:
            if self.lock is None:
                self.value = self.evaluate()
                self.ready = True
            else:
                with self.lock:
                    if not self.ready:
                        self.value = self.evaluate()
                        self.ready = True
        return self.value


def _direct_cache(formula, spec, lock, isolate):
    evaluate = _snapshot(formula) if isolate else formula
    count = len(spec.params)
    store = None

    if not count:
        store = _ZeroMemo(evaluate, lock)
        memo = store.read
    elif count == 1:
        if lock is None:
            store = _UnaryMemo()
        else:
            store = _LockedMemo()
            store.lock = lock
        store.evaluate = evaluate
        memo = store.__getitem__
    elif lock is None:
        memo = _memoize(evaluate)
    else:
        store = _LockedMemo()
        store.lock = lock
        store.evaluate = lambda args: evaluate(*args)

        def memo(*args):
            return store[args]

    return _local_result(memo) if isolate else memo, store


def _direct_method(name, spec):
    closure = (lambda: name).__closure__
    method = FunctionType(_method_code(spec.params), _ADAPTER_GLOBALS, name, spec.defaults, closure)
    method.__qualname__ = name
    method.__doc__ = spec.doc
    if spec.annotations:
        method.__annotations__ = spec.annotations.copy()
    return method


def _bind_direct(obj):
    if not isinstance(obj, _DirectSpace):
        return
    cls = type(obj)
    # An exact globals dict lets CPython specialize the common names. The
    # builtins fallback handles thread-local and missing facade attributes.
    fallback = _FormulaBuiltins(obj)
    namespace = {'__name__': __name__, '__builtins__': fallback}
    facade = None
    for name in cls._mx_bindings - cls._mx_thread_refs - {'_cells'}:
        if name == '_self':
            namespace[name] = obj
        elif hasattr(obj, name):
            namespace[name] = getattr(obj, name)
    lock = getattr(obj, '_mx_lock', None)
    isolate = lock is not None and _free_threaded()
    exact_builtins = not isolate and cls._mx_bindings.issubset(namespace)
    evaluators = []
    for name, spec in cls._mx_formulas.items():
        switchable = (exact_builtins and not spec.facade_lookup and spec.cached
                      and len(spec.params) <= 1)
        exact = spec.stable_globals or switchable
        namespace['__builtins__'] = _BUILTINS if exact else fallback
        if spec.facade_lookup and facade is None:
            # First-class Cells values must see fresh bound methods.
            facade = {'__name__': __name__, '__builtins__': fallback, '_self': obj}
        formula = FunctionType(spec.code, facade if spec.facade_lookup else namespace, name, spec.defaults)
        if spec.cached:
            formula, store = _direct_cache(formula, spec, lock, isolate)
            if switchable and not spec.stable_globals:
                evaluators.append(store)
        namespace[name] = formula
    namespace['__builtins__'] = fallback
    methods = namespace
    if cls._mx_bound_calls:
        methods = {name: namespace[name] for name in cls._mx_formulas}
        namespace.update((name, getattr(obj, name)) for name in cls._mx_bound_calls)
    obj._mx_namespace = namespace
    obj._mx_methods = methods
    obj._mx_exact_builtins = evaluators


_runtime.DirectSpace = _DirectSpace
_runtime.bind_direct = _bind_direct


def _direct_plan(parent, params, direct, reasons):
    for space in parent.spaces.values():
        scope_params = params | set(space.parameters or ())
        spec, reason = _direct_formulas(space, scope_params)
        if spec:
            direct[space.fullname] = spec
        reasons[space.fullname] = reason
        _direct_plan(space, scope_params, direct, reasons)


def _classes(parent, data, use_slots, locked, direct, reasons):
    """Link child namespaces exactly where the package would import them."""
    ns = {'__name__': __name__, '_mx_sys': _runtime}
    for name, space in parent.spaces.items():
        if space.spaces:
            ns[SPACE_PKG_PREFIX + normalize(name)] = SimpleNamespace(**{
                SPACE_MODULE: _classes(space, data, use_slots, locked, direct, reasons)})

    source = _MemoryTranslator(parent, data, use_slots, locked, direct).class_defs
    exec(compile(source, '<modelx %s>' % parent.fullname, 'exec'), ns)
    for name, space in parent.spaces.items():
        cls = ns[SPACE_CLS_PREFIX + normalize(name)]
        cls._mx_cell_names = ns['_v_cells_names_' + normalize(name)]
        reason = reasons.get(space.fullname, 'translated control')
        cls._mx_translation_reasons = reason if isinstance(reason, dict) else {}
        cls._mx_direct_reason = reason if isinstance(reason, str) else next(iter(reason.values()), 'no formulas')
        specs = {}
        if space.fullname in direct:
            cls._mx_direct_reason = 'mixed' if reason else 'direct'
            cls._mx_formulas, cls._mx_bindings, cls._mx_bound_calls = direct[space.fullname]
            specs = cls._mx_formulas
            for key, spec in specs.items():
                setattr(cls, key, _direct_method(key, spec))
            if not reason:
                continue
        shared = space.fullname in locked
        isolate = shared and _free_threaded()
        if not isolate:
            continue
        for key, cell in space.cells.items():
            if key in specs or not cell.is_cached:
                continue
            attr = normalize(key)
            method = getattr(cls, attr)
            formula = '_f_' + attr
            setattr(cls, formula, _snapshot(getattr(cls, formula)))
            setattr(cls, attr, _local_result(method))
    return SimpleNamespace(**ns)


def _build(model, use_slots, *, direct=True):
    data = DataManager(model)
    plan, reasons = {}, {}
    if direct:
        _direct_plan(model, set(), plan, reasons)
    ns = {'__name__': __name__, '_mx_sys': _runtime, 'threading': threading,
          SPACE_MODULE: _classes(model, data, use_slots, _shared_spaces(model),
                                 plan, reasons)}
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
        if plan:
            _bind_direct(obj)
    if model.macros:
        macros = {MODEL_VAR: result, normalize(model.name): result}
        exec(MacroTranslator(model).macro_defs, macros)
        result._mx_macros = {name: macros[normalize(name)] for name in model.macros}
        for name, macro in result._mx_macros.items():
            if not hasattr(result, name):
                setattr(result, name, macro)
    return result


@contextmanager
def execution(model, mode, use_slots):
    if mode != 'fast':
        raise ValueError("Expected mode='fast'")
    yield _build(model, use_slots)
