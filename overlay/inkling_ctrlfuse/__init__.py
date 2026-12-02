"""SM120 single-launch small-M fused loop controller (decode/verify, M <= 64).

Replaces SGLang's 3 sequential Triton kernels (_controller_norm -> _controller_down
-> _controller_mix, 48 visits x 3 = 144 launches/step) with 1 CUDA C++ SM120 kernel
that reads dest, msg, down, gain, and forget exactly once.

Leaves prefill pfuse/phoist (M >= 512) completely untouched.

Env:
  INKLING_CTRLFUSE        1/all/on to enable (default off if unset)
  INKLING_CTRLFUSE_MAX_M  maximum M rows to fuse (default 64, hard max 64)
"""

from __future__ import annotations

import os
import sys

MARK = "_inkling_ctrlfuse"
STATE = {"installed": False, "max_m": 64, "hits": 0}


class CtrlFuseFatal(BaseException):
    """Unrecoverable startup error (not caught by SGLang's model registry)."""


def _log(msg: str) -> None:
    print(f"[inkling_ctrlfuse pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)


def _normalize_inputs(dests, msgs):
    """Accept either tuple/list of [M, D] tensors or a single [NUM, M, D] tensor."""
    if isinstance(dests, (tuple, list)):
        d_list = list(dests)
    elif getattr(dests, "ndim", 0) == 3:
        d_list = [dests[i] for i in range(dests.shape[0])]
    else:
        return None, None
    if isinstance(msgs, (tuple, list)):
        m_list = list(msgs)
    elif getattr(msgs, "ndim", 0) == 3:
        m_list = [msgs[i] for i in range(msgs.shape[0])]
    else:
        return None, None
    if len(d_list) != len(m_list) or len(d_list) not in (1, 3):
        return None, None
    return d_list, m_list


def make_wrapper(stock, max_m: int, forward_fn=None):
    """Wrap sglang's message_controllers(dests, msgs, down, gain, forget[, eps])."""
    if getattr(stock, MARK, False):
        return stock

    def _message_controllers_fused(dests, msgs, down, gain, forget, *args, **kwargs):
        if args or (kwargs and set(kwargs.keys()) - {"eps"}):
            return stock(dests, msgs, down, gain, forget, *args, **kwargs)
        import torch

        if torch.compiler.is_compiling():
            return stock(dests, msgs, down, gain, forget, *args, **kwargs)
        eps = float(kwargs.get("eps", 1e-6))
        d_list, m_list = _normalize_inputs(dests, msgs)
        if d_list is None:
            return stock(dests, msgs, down, gain, forget, *args, **kwargs)
        num = len(d_list)
        d0 = d_list[0]
        if (
            d0.ndim != 2
            or d0.shape[1] != 2304
            or not (1 <= d0.shape[0] <= max_m)
            or d0.dtype != torch.float32
            or not d0.is_cuda
            or down.dtype != torch.bfloat16
            or gain.dtype != torch.bfloat16
            or forget.dtype != torch.bfloat16
            or tuple(down.shape) != (num, 64, 4608)
            or tuple(gain.shape) != (num, 2304, 64)
            or tuple(forget.shape) != (num, 2304, 64)
            or not down.is_contiguous()
            or not gain.is_contiguous()
            or not forget.is_contiguous()
        ):
            return stock(dests, msgs, down, gain, forget, *args, **kwargs)
        m = d0.shape[0]
        for t in (*d_list, *m_list):
            if (
                t.ndim != 2
                or t.shape[0] != m
                or t.shape[1] != 2304
                or t.dtype != torch.float32
                or not t.is_cuda
                or not t.is_contiguous()
            ):
                return stock(dests, msgs, down, gain, forget, *args, **kwargs)

        fn = forward_fn
        if fn is None:
            from . import kernel

            fn = kernel.forward
        out = fn(torch, d_list, m_list, down, gain, forget, eps=eps)
        if out is None:
            return stock(dests, msgs, down, gain, forget, *args, **kwargs)
        STATE["hits"] += 1
        return out

    _message_controllers_fused.__wrapped__ = stock
    setattr(_message_controllers_fused, MARK, True)
    return _message_controllers_fused


def _patch_module(mod, max_m: int) -> None:
    fn = getattr(mod, "message_controllers", None)
    if fn is None or getattr(fn, MARK, False):
        return
    mod.message_controllers = make_wrapper(fn, max_m)


def _hook_prepare() -> None:
    """Pre-build JIT extension & allocate static workspace at model load time (outside CUDA graph capture)."""
    from . import _hook, kernel

    def _wrap_model(model_mod):
        for cls_name in ("Inkling2LoopForConditionalGeneration", "Inkling2ForConditionalGeneration", "Inkling2CausalLLM"):
            cls = getattr(model_mod, cls_name, None)
            orig_load = getattr(cls, "load_weights", None) if cls is not None else None
            if orig_load is None or getattr(orig_load, "_inkling_ctrlfuse_prep", False):
                continue

            def _make(orig):
                def _load_and_prep(self, *args, **kwargs):
                    res = orig(self, *args, **kwargs)
                    import torch

                    if torch.cuda.is_available():
                        dev = torch.device("cuda", torch.cuda.current_device())
                        kernel.module()
                        _, sms = kernel.prepare(torch, dev)
                        _log(f"prepared SM120 JIT + workspace (hash={kernel.source_hash()}, sms={sms})")
                    return res

                _load_and_prep._inkling_ctrlfuse_prep = True
                return _load_and_prep

            cls.load_weights = _make(orig_load)

    _hook.when_imported("sglang.srt.models.inkling2", _wrap_model)


def install() -> bool:
    if STATE["installed"]:
        return True
    raw = os.environ.get("INKLING_CTRLFUSE", "").strip().lower()
    if raw in ("", "0", "off", "none", "false", "no"):
        return False
    max_m = min(64, max(1, int(os.environ.get("INKLING_CTRLFUSE_MAX_M", "64") or 64)))
    from . import _hook

    _hook.when_imported("sglang.kernels.ops.elementwise.inkling2_loop", lambda m: _patch_module(m, max_m))
    _hook.when_imported("sglang.srt.models.inkling_common.inkling2_loop", lambda m: _patch_module(m, max_m))
    _hook_prepare()
    STATE["installed"] = True
    STATE["max_m"] = max_m
    _log(f"enabled small-M fused loop controller (max_m={max_m})")
    return True
