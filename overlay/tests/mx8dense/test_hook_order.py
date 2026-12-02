"""Verify inkling_mx8dense wraps Inkling2Attention._project_sources outermost (above prefill/wide)."""
import importlib.abc
import importlib.machinery
import sys
import types
from pathlib import Path

OVERLAY = Path(__file__).resolve().parents[2]
if str(OVERLAY) not in sys.path:
    sys.path.insert(0, str(OVERLAY))


def test_mx8dense_wraps_outside_prefill_and_wide():
    # Install hooks in the exact order of overlay/sitecustomize.py:
    # moe2 -> prefill -> wide -> mx8dense
    from inkling_moe2 import _hook as moe2_hook
    from inkling_prefill import _hook as prefill_hook
    from inkling_wide import _hook as wide_hook
    from inkling_mx8dense import _hook as mx8_hook

    mod_name = "_fake_sglang_inkling2_attn_order_test"
    call_order: list[str] = []

    class _DummyLoader(importlib.abc.Loader):
        def create_module(self, spec):
            return types.ModuleType(spec.name)

        def exec_module(self, module):
            class FakeAttn:
                def _project_sources(self, sources):
                    call_order.append("stock")
                    return "stock"

            module.Inkling2Attention = FakeAttn

    class _DummyFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == mod_name:
                return importlib.machinery.ModuleSpec(fullname, _DummyLoader())
            return None

    dummy_finder = _DummyFinder()
    sys.meta_path.append(dummy_finder)

    def _wrap(tag):
        def cb(mod):
            prev = mod.Inkling2Attention._project_sources

            def wrapped(self, sources):
                call_order.append(tag)
                return prev(self, sources)

            mod.Inkling2Attention._project_sources = wrapped

        return cb

    try:
        # Simulate sitecustomize.py registration order:
        moe2_hook.when_imported("_unrelated_moe2_mod", lambda m: None)
        prefill_hook.when_imported(mod_name, _wrap("prefill"))
        wide_hook.when_imported(mod_name, _wrap("wide"))
        mx8_hook.when_imported(mod_name, _wrap("mx8dense"))

        mod = __import__(mod_name)
        res = mod.Inkling2Attention()._project_sources(None)
        assert res == "stock"
        # Outermost wrapper runs first: mx8dense -> wide -> prefill -> stock
        assert call_order == ["mx8dense", "wide", "prefill", "stock"], f"wrong order: {call_order}"
    finally:
        sys.modules.pop(mod_name, None)
        if dummy_finder in sys.meta_path:
            sys.meta_path.remove(dummy_finder)


if __name__ == "__main__":
    test_mx8dense_wraps_outside_prefill_and_wide()
    print("PASS: test_mx8dense_wraps_outside_prefill_and_wide")
