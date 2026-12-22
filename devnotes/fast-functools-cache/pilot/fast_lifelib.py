"""Experimental runner for trusted lifelib models MYGA_US_SEC, ULSG_US_SEC, VA_US_SEC.

    from fast_lifelib import read_model
    model = read_model("path/to/MYGA_US_SEC")
    with model.Projection[0] as p:
        print(p.net_cf(2))
        cashflows = p.result_cf()

The folder reader uses pandas and NumPy. The optional from_modelx(m) accepts
a freshly loaded model after formula or scalar edits, before any calculations.
Each Projection[i] access creates a new item. Keep the item for repeated
queries. Leaving its with-block discards the item and releases its caches.
Keep CSVs unchanged while using the runner. Rebuild after edits.

Only the tested two-space layout and formula conventions are covered. Overrides
of individual cell values, dynamic bases and general modelx semantics are outside
scope. Load trusted files only. Formulas execute arbitrary Python.
"""
import ast
from functools import cache
from importlib import import_module
import json
from pathlib import Path
from types import FunctionType, ModuleType, SimpleNamespace

_NAMES = {"MYGA_US_SEC", "ULSG_US_SEC", "VA_US_SEC"}
_MODULES = {"math", "numpy", "pandas"}
_DATA_REF = ("Interface", ("..", "Data"), "auto")


def _require(ok, reason):
    if not ok:
        raise ValueError(f"Outside the tested SEC subset: {reason}")


def _source(path):
    """Read functions and literal declarations, skipping the serializer import."""
    file = path / "__init__.py"
    tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
    refs, defs = {}, []
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "modelx.serialize.jsonvalues":
            continue
        if isinstance(stmt, ast.FunctionDef):
            _require(not stmt.decorator_list, stmt.name)
            defs.append(stmt)
            continue
        _require(isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                 and isinstance(stmt.targets[0], ast.Name), f"{file.name} line {stmt.lineno}")
        name = stmt.targets[0].id
        if name == "_formula" and isinstance(stmt.value, ast.Lambda):
            refs[name] = ast.unparse(stmt.value)
        else:
            refs[name] = ast.literal_eval(stmt.value)
    scope = {}
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(file), "exec"), scope)
    return refs, {node.name: scope[node.name] for node in defs}


def _space(path, kind):
    refs, defs = _source(path / kind)
    _require(refs.pop("_bases") == [] and refs.pop("_spaces") == [], kind)
    _require(refs.pop("_allow_none") is None, "allow_none")
    _require(refs.pop("_formula") == (None if kind == "Data" else "lambda idx: None"), kind)
    if kind == "Projection":
        _require(refs.pop("data") == _DATA_REF, "Projection.data")
    for key, value in refs.items():
        if isinstance(value, tuple) and len(value) == 2 and value[0] == "Module":
            _require(value[1] in _MODULES, key)
            refs[key] = import_module(value[1])
        else:
            _require(type(value) in (str, int, float, bool), key)
    return refs, defs


class _Policy:
    def __init__(self, namespace):
        self.__dict__ = namespace

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.__dict__.clear()  # Break the function/globals cycle at the policy boundary.


def _bind(spec, **overrides):
    refs, functions = spec
    namespace = {**refs, **overrides}
    for name, f in functions.items():
        bound = FunctionType(f.__code__, namespace, name, f.__defaults__)
        bound.__kwdefaults__ = f.__kwdefaults__
        namespace[name] = cache(bound)
    return namespace


class _Projection:
    def __init__(self, spec, data):
        self._spec, self._data = spec, data

    def __getitem__(self, idx):
        # A new item has its own memo table. Keep the returned object for reuse.
        return _Policy(_bind(self._spec, data=self._data, idx=idx))


def _build(path, data_spec, projection_spec):
    data = SimpleNamespace(**_bind(data_spec, _model=SimpleNamespace(path=path)))
    return SimpleNamespace(path=path, Data=data, Projection=_Projection(projection_spec, data))


def read_model(path):
    """Load a trusted, unmodified SEC model folder directly, using its adjacent CSVs."""
    path = Path(path).resolve()
    info = json.loads((path / "_system.json").read_text(encoding="utf-8"))
    _require(info.get("serializer_version") == 8, "serializer version")
    meta, funcs = _source(path)
    _require(not funcs and meta.get("_name") in _NAMES, "model")
    _require(set(meta) == {"_name", "_allow_none", "_spaces"}
             and meta["_spaces"] == ["Data", "Projection"] and meta["_allow_none"] is False, "model layout")
    _require(not any((folder / "_data").exists() for folder in (path, path/"Data", path/"Projection")),
             "serialized inputs")
    return _build(path, _space(path, "Data"), _space(path, "Projection"))


def from_modelx(model):
    """Capture formulas and scalar references from a fresh trusted SEC modelx object."""
    path = Path(model.path).resolve()
    _require(path.name in _NAMES and set(model.spaces) == {"Data", "Projection"}, "model")
    _require(set(model.refs) <= {"__builtins__"}, "model references")
    _require(model.Projection.data is model.Data, "Projection.data")
    _require(model.Data.formula is None and model.Projection.formula.source.strip() == "lambda idx: None",
             "space formula")

    def snapshot(space):
        _require(not space.bases and not space.spaces and not space.itemspaces, "inheritance or existing items")
        refs = {k: v for k, v in space.refs.items() if k != "__builtins__"}
        if space is model.Projection:
            refs.pop("data")
        for key, value in refs.items():
            _require(type(value) in (bool, int, float, str)
                     or (isinstance(value, ModuleType) and value.__name__ in _MODULES), key)
        defs = {}
        for name, cell in space.cells.items():
            _require(cell.is_cached and len(cell) == 0, f"{name} must be cached and unevaluated")
            f = cell.formula.func
            _require(not f.__closure__, f"{name} closure")
            defs[name] = f
        return refs, defs

    return _build(path, snapshot(model.Data), snapshot(model.Projection))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run a trusted SEC model with its own CSV files.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--idx", type=int, default=0)
    args = parser.parse_args()
    with read_model(args.folder).Projection[args.idx] as item:
        print(item.result_cf().head())
