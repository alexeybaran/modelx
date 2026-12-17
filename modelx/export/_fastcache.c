/* CPython accelerators for the Python methods emitted by SpaceTranslator.
 * One immutable descriptor per cached cell. The generated instance owns
 * every cached value, including values created by the original wrapper. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stddef.h>

typedef struct {
    PyObject_HEAD
    vectorcallfunc call;
    PyObject *wrapper, *slot, *flag, *formula;
    Py_ssize_t nargs;
    int locked;
} Cached;

static int traverse(Cached *m, visitproc visit, void *arg) {
    Py_VISIT(m->wrapper);
    Py_VISIT(m->slot);
    Py_VISIT(m->flag);
    Py_VISIT(m->formula);
    return 0;
}

static int clear(Cached *m) {
    Py_CLEAR(m->wrapper);
    Py_CLEAR(m->slot);
    Py_CLEAR(m->flag);
    Py_CLEAR(m->formula);
    return 0;
}

static void destroy(Cached *m) {
    PyObject_GC_UnTrack(m);
    clear(m);
    PyObject_GC_Del(m);
}

/* Preserve bound methods, including __self__ for relative references. */
static PyObject *bind_cell(PyObject *self, PyObject *obj, PyObject *type) {
    return obj ? PyMethod_New(self, obj) : Py_NewRef(self);
}

static PyObject *metadata(PyObject *self, PyObject *name) {
    Cached *m = (Cached *)self;
    if (!PyUnicode_CompareWithASCIIString(name, "__wrapped__"))
        return Py_NewRef(m->wrapper);
    if (!PyUnicode_CompareWithASCIIString(name, "__name__") ||
        !PyUnicode_CompareWithASCIIString(name, "__qualname__") ||
        !PyUnicode_CompareWithASCIIString(name, "__module__") ||
        !PyUnicode_CompareWithASCIIString(name, "__doc__"))
        return PyObject_GetAttr(m->wrapper, name);
    return PyObject_GenericGetAttr(self, name);
}

/* Let CPython read a slot, including type checks and safe reference
 * acquisition on free-threaded builds. No raw object offsets. */
static PyObject *read_slot(PyObject *slot, PyObject *obj) {
    return PyMemberDescr_Type.tp_descr_get(slot, obj, (PyObject *)Py_TYPE(obj));
}

static PyObject *lookup(Cached *m, PyObject *const *args,
                        size_t nargsf, PyObject *names) {
    Py_ssize_t n = PyVectorcall_NARGS(nargsf);
    if (names || n != m->nargs)
        return PyObject_Vectorcall(m->wrapper, args, nargsf, names);

    if (n == 1) {
        PyObject *flag = read_slot(m->flag, args[0]);
        if (!flag) return NULL;
        int hit = flag == Py_True;
        Py_DECREF(flag);
        if (hit) return read_slot(m->slot, args[0]);
        return PyObject_Vectorcall(m->wrapper, args, nargsf, NULL);
    }

    PyObject *store = read_slot(m->slot, args[0]);
    if (!store) return NULL;
    if (!PyDict_CheckExact(store)) {
        Py_DECREF(store);
        return PyObject_Vectorcall(m->wrapper, args, nargsf, NULL);
    }
    PyObject *key;
    if (n == 2) key = args[1];
    else {
        key = PyTuple_New(n-1);
        if (!key) { Py_DECREF(store); return NULL; }
        for (Py_ssize_t i=1; i<n; i++)
            PyTuple_SET_ITEM(key, i-1, Py_NewRef(args[i]));
    }

    PyObject *result = NULL;
#if PY_VERSION_HEX >= 0x030D0000
    int found = PyDict_GetItemRef(store, key, &result);
#else
    result = Py_XNewRef(PyDict_GetItemWithError(store, key));
    int found = result || PyErr_Occurred();
#endif
    if (!found) {
        /* The generated locked wrapper takes the shared model lock and
         * checks again. Unlocked misses call the actual formula directly. */
        if (m->locked)
            result = PyObject_Vectorcall(m->wrapper, args, nargsf, NULL);
        else {
            result = PyObject_VectorcallMethod(m->formula, args, (size_t)n, NULL);
            if (result && PyDict_SetItem(store, key, result) < 0)
                Py_CLEAR(result);
        }
    }
    if (n > 2) Py_DECREF(key);
    Py_DECREF(store);
    return result;
}

/* A formula can re-enter via hashing, argument binding or a cache miss. */
static PyObject *call_cell(PyObject *self, PyObject *const *args,
                           size_t nargsf, PyObject *names) {
    if (Py_EnterRecursiveCall(" in a cached formula")) return NULL;
    PyObject *result = lookup((Cached *)self, args, nargsf, names);
    Py_LeaveRecursiveCall();
    return result;
}

static PyTypeObject CachedType = {
    PyVarObject_HEAD_INIT(NULL,0)
    .tp_name = "modelx.export._fastcache.Cached",
    .tp_basicsize = sizeof(Cached),
    .tp_dealloc = (destructor)destroy,
    .tp_call = PyVectorcall_Call,
    .tp_getattro = metadata,
    .tp_descr_get = bind_cell,
    .tp_vectorcall_offset = offsetof(Cached, call),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC |
                Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_METHOD_DESCRIPTOR,
    .tp_traverse = (traverseproc)traverse,
    .tp_clear = (inquiry)clear,
};

static PyObject *field(PyObject *cls, PyObject *name, const char *pattern) {
    PyObject *attr = PyUnicode_FromFormat(pattern, name);
    if (!attr) return NULL;
    PyObject *member = PyObject_GetAttr(cls, attr);
    Py_DECREF(attr);
    return member;
}

static PyObject *cached(PyObject *module, PyObject *args) {
    PyObject *cls, *fn;
    int locked;
    if (!PyArg_ParseTuple(args, "O!O!p:cached", &PyType_Type, &cls,
                          &PyFunction_Type, &fn, &locked))
        return NULL;
    PyCodeObject *code = (PyCodeObject *)PyObject_GetAttrString(fn, "__code__");
    if (!code) return NULL;
    Py_ssize_t n = code->co_argcount;
    int skip = n < 1 || code->co_kwonlyargcount || code->co_posonlyargcount ||
               (code->co_flags & (CO_VARARGS | CO_VARKEYWORDS));
    Py_DECREF(code);
    if (skip) return Py_NewRef(fn);
    PyObject *name = PyObject_GetAttrString(fn, "__name__");
    if (!name) return NULL;
    Cached *m = PyObject_GC_New(Cached, &CachedType);
    if (!m) { Py_DECREF(name); return NULL; }
    m->call = call_cell;
    m->nargs = n;
    m->locked = locked;
    m->wrapper = Py_NewRef(fn);
    m->slot = field(cls, name, "_v_%U");
    m->flag = m->slot && n == 1 ? field(cls, name, "_has_%U") : NULL;
    m->formula = m->slot && n > 1 ? PyUnicode_FromFormat("_f_%U", name) : NULL;
    Py_DECREF(name);
    if (!m->slot || !(n == 1 ? m->flag : m->formula)) {
        clear(m);
        PyObject_GC_Del(m);
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return NULL;
        PyErr_Clear();
        return Py_NewRef(fn);
    }
    if (!Py_IS_TYPE(m->slot, &PyMemberDescr_Type) ||
        (m->flag && !Py_IS_TYPE(m->flag, &PyMemberDescr_Type))) {
        clear(m);
        PyObject_GC_Del(m);
        return Py_NewRef(fn);
    }
    PyObject_GC_Track(m);
    return (PyObject *)m;
}

static PyMethodDef methods[] = {
    {"cached", cached, METH_VARARGS, "Specialize a generated Cells wrapper."},
    {NULL}
};
static PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_fastcache", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__fastcache(void) {
    if (PyType_Ready(&CachedType) < 0) return NULL;
    PyObject *mod = PyModule_Create(&module);
#ifdef Py_GIL_DISABLED
    if (mod && PyUnstable_Module_SetGIL(mod, Py_MOD_GIL_NOT_USED) < 0)
        Py_CLEAR(mod);
#endif
    return mod;
}
