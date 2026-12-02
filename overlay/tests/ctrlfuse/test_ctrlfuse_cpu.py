"""CPU unit tests for inkling_ctrlfuse wrapper, dispatch guards, and grid selection."""
import sys
from pathlib import Path

OVERLAY = Path(__file__).resolve().parents[2]
if str(OVERLAY) not in sys.path:
    sys.path.insert(0, str(OVERLAY))

import inkling_ctrlfuse
from inkling_ctrlfuse import kernel


def test_choose_cols_per_cta():
    # RTX PRO 6000 (188 SMs): NUM=1 -> kC=16 (144 CTAs), NUM=3 -> kC=48 (144 CTAs)
    assert kernel.choose_cols_per_cta(1, 188) == 16
    assert kernel.choose_cols_per_cta(3, 188) == 48
    # GB10 (48 SMs): NUM=1 -> kC=48 (48 CTAs), NUM=3 -> fallback (None)
    assert kernel.choose_cols_per_cta(1, 48) == 48
    assert kernel.choose_cols_per_cta(3, 48) is None
    # H100 (132 SMs): NUM=1 -> kC=32 (72 CTAs), NUM=3 -> None (48*3=144 > 132)
    assert kernel.choose_cols_per_cta(1, 132) == 32
    assert kernel.choose_cols_per_cta(3, 132) is None


def test_normalize_inputs():
    class FakeT:
        def __init__(self, shape):
            self.shape = shape
            self.ndim = len(shape)

        def __getitem__(self, i):
            return FakeT(self.shape[1:])

    d1 = (FakeT((8, 2304)),)
    m1 = (FakeT((8, 2304)),)
    dl, ml = inkling_ctrlfuse._normalize_inputs(d1, m1)
    assert len(dl) == 1 and len(ml) == 1

    d3 = FakeT((3, 32, 2304))
    m3 = [FakeT((32, 2304))] * 3
    dl, ml = inkling_ctrlfuse._normalize_inputs(d3, m3)
    assert len(dl) == 3 and len(ml) == 3

    # Unsupported NUM=2
    assert inkling_ctrlfuse._normalize_inputs([FakeT((8, 2304))] * 2, [FakeT((8, 2304))] * 2) == (None, None)


def test_wrapper_fallback_and_idempotence():
    calls = []

    def stock(dests, msgs, down, gain, forget, *args, **kwargs):
        calls.append(("stock", args, kwargs))
        return "stock_out"

    w = inkling_ctrlfuse.make_wrapper(stock, max_m=64, forward_fn=lambda *a, **kw: "fused_out")
    assert inkling_ctrlfuse.make_wrapper(w, max_m=64) is w  # idempotent
    # Extra positional args fall through to stock untouched
    assert w(None, None, None, None, None, 1e-5) == "stock_out"
    assert calls[-1] == ("stock", (1e-5,), {})


if __name__ == "__main__":
    test_choose_cols_per_cta()
    test_normalize_inputs()
    test_wrapper_fallback_and_idempotence()
    print("PASS: test_ctrlfuse_cpu")
