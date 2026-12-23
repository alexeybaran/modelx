"""Exercise export-compatible keys, alias lifetime and exception retry on the Fast view."""
from contextlib import closing
from functools import cache
import modelx as mx


def verify():
    # Plain @cache may report different results for equal numeric keys on CPython.
    @cache
    def raw(x=1):
        return 10 if isinstance(x, int) else 20

    print("Bare cache, f(1) + f(1.0):", raw(1) + raw(1.0))
    with closing(mx.new_model()) as source:
        p = source.new_space("P", formula="lambda i: None")
        p.new_cells("amount", "lambda x=1: 10 if isinstance(x, int) else 20")
        p.new_cells("total", "lambda: amount(1) + amount(1.0)")
        p.new_cells("two", "lambda x, y=2: [i, x, y]")
        p.new_cells("fail", "lambda x: i / x")
        p.alias = p.two
        for slots in (True, False):
            with source.execution("fast", use_slots=slots) as m:
                assert m.P[1].total() == 20
                assert m.P[2].amount() + m.P[2].amount(x=1.0) == 20
                item = m.P[3]
                alias = item.alias
                result = alias(1)
                assert item is m.P[3]
                assert result is item.two(y=2, x=1) is item.two(1.0, 2)
                for _ in range(2):
                    try:
                        item.fail(0)
                    except ZeroDivisionError:
                        pass
                    else:
                        raise AssertionError("failed formula did not raise")
                del m.P[3]
                assert item is not m.P[3] and result is not m.P[3].two(1)
            assert alias(1) is result and item.fail(1) == 3
            assert not source.P.itemspaces
    print("Fast key and lifetime checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
