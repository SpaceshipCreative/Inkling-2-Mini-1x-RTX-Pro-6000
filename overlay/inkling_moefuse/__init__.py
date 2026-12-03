"""SM120 MoE prefill fusion overlay for Inkling-2-Mini (Items 3 & 4).

Env:
  INKLING_MOEFUSE                    comma list: swiglu, combine, w13, all (all = swiglu,combine; unset/0 = off)
  INKLING_MOEFUSE_W13                1: also enable zero-SMEM fused w13+swiglu+quant_known_amax (opt-in A/B lever)
  INKLING_MOEFUSE_W2_MODE            auto (default: swap64 <=1792, swap128 <=3072, noswap above) | noswap | swap64 | swap128
  INKLING_MOEFUSE_SWIGLU_MIN_ROWS    min routed rows (tokens * top_k) for fast_swiglu_quant_1152 (default 1024)
  INKLING_MOEFUSE_COMBINE_MIN_TOKENS min tokens for fused w2_combine_bf16_sm120 (default 1024; keeps scodes for decode <= 768)
"""

from __future__ import annotations

import os
import sys

MARK_SWIGLU = "_inkling_moefuse_swiglu"
MARK_COMBINE = "_inkling_moefuse_combine"
STATE = {"installed": False, "parts": ()}


def _log(msg: str) -> None:
    print(f"[inkling_moefuse pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)


def _parse_parts(raw: str) -> tuple[str, ...]:
    raw = (raw or "").strip().lower()
    if not raw or raw in ("0", "false", "off", "none"):
        return ()
    out = []
    if raw in ("1", "true", "on", "all"):
        out = ["swiglu", "combine"]
    else:
        for tok in raw.split(","):
            tok = tok.strip()
            if tok == "all":
                for p in ("swiglu", "combine"):
                    if p not in out:
                        out.append(p)
            elif tok in ("swiglu", "combine", "w13") and tok not in out:
                out.append(tok)
    if os.environ.get("INKLING_MOEFUSE_W13", "").strip().lower() in ("1", "true", "on", "yes"):
        if "combine" in out and "w13" not in out:
            out.append("w13")
    return tuple(out)


def _patch_experts_sm120(mod, min_rows: int) -> None:
    orig = getattr(mod, "nvfp4_routed_swiglu_quantize", None)
    if orig is None or getattr(orig, MARK_SWIGLU, False):
        return
    from . import kernel

    def _fast_swiglu_quantize(acc, acc_amax, w_amax, w_denominator, gammas, offsets, gate_cap, up_cap):
        import torch

        if (
            acc.ndim == 2
            and acc.shape[1] == 2304
            and acc.shape[0] >= min_rows
            and acc.dtype == torch.bfloat16
            and acc.is_cuda
            and acc.is_contiguous()
            and offsets.numel() - 1 <= 128
            and not torch.compiler.is_compiling()
        ):
            return kernel.swiglu_quant_1152(
                torch, acc, acc_amax, w_amax, w_denominator, gammas, offsets, gate_cap, up_cap
            )
        return orig(
            acc=acc,
            acc_amax=acc_amax,
            w_amax=w_amax,
            w_denominator=w_denominator,
            gammas=gammas,
            offsets=offsets,
            gate_cap=gate_cap,
            up_cap=up_cap,
        )

    _fast_swiglu_quantize.__wrapped__ = orig
    setattr(_fast_swiglu_quantize, MARK_SWIGLU, True)
    mod.nvfp4_routed_swiglu_quantize = _fast_swiglu_quantize


def _patch_moe_forward(moe_mod, min_tokens: int, use_w13: bool = False) -> None:
    cls = getattr(moe_mod, "Inkling2Experts", None)
    if cls is None:
        return
    orig = getattr(cls, "_forward_sm120", None)
    if orig is None or getattr(orig, MARK_COMBINE, False):
        return
    from . import kernel

    RoutedOutput = getattr(moe_mod, "RoutedOutput")
    experts_sm120 = getattr(moe_mod, "experts_sm120")
    grouped_sm120 = getattr(moe_mod, "grouped_sm120")
    route_max_ids = getattr(moe_mod, "ROUTE_MAX_IDS", 4096)
    compute_grouped_gemm_metadata = getattr(moe_mod, "compute_grouped_gemm_metadata", None)
    if compute_grouped_gemm_metadata is None:
        try:
            from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata
        except Exception:  # noqa: BLE001
            compute_grouped_gemm_metadata = None
    skip_src2dst = os.environ.get("INKLING_MOEFUSE_SKIP_SRC2DST", "1").strip().lower() not in ("", "0", "off", "false", "no")

    def _forward_sm120_fused(self, x, weights, ids, combine):
        import torch

        tokens, top_k = ids.shape
        if (
            self._routed_kernels != torch.uint8
            or tokens < min_tokens
            or x.dtype != torch.bfloat16
            or not x.is_cuda
            or torch.compiler.is_compiling()
        ):
            return orig(self, x, weights, ids, combine)

        # Skip get_src2dst when routing directly into fused w2_combine (only dst2src is needed!).
        # Preserves _sm120_route (route_metadata / noexp / padx) whenever flat.numel() <= route_max_ids.
        flat = ids.flatten()
        if (
            skip_src2dst
            and compute_grouped_gemm_metadata is not None
            and flat.numel() > route_max_ids
            and getattr(self, "ep_size", 1) == 1
            and getattr(self, "expert_start", 0) == 0
            and getattr(self, "num_local_experts", self.num_global_experts) == self.num_global_experts
        ):
            sorted_ids, dst2src = torch.sort(flat.to(torch.int16), stable=True)
            dst2src = dst2src.int()
            _, offsets, _, _ = compute_grouped_gemm_metadata(
                sorted_ids, self.num_global_experts, block_size_m=128
            )
            gammas = weights.flatten().float()[dst2src]
        else:
            _, dst2src, gammas, offsets = self._sm120_route(ids, weights)

        xc = x.contiguous()
        values, scales, amax = experts_sm120.nvfp4_routed_quantize(
            x=xc, dst2src=dst2src, top_k=top_k, offsets=offsets
        )
        if (
            use_w13
            and self.w13_weight.shape[1] == 2304
            and self.w13_weight.shape[2] * 2 == 2304
            and offsets.numel() - 1 <= 128
        ):
            w13_scale = self.w13_scale
            if w13_scale.stride() == (0,) * w13_scale.ndim:
                import inkling_scodes
                w13_scale = inkling_scodes.materialize_scale(w13_scale, self.w13_weight.shape[0])
            values, scales, amax = kernel.w13_swiglu_quant_1152(
                torch,
                values,
                scales,
                self.w13_weight,
                w13_scale,
                offsets,
                amax,
                self.w13_amax,
                self.w13_outer_scale_denominator,
                gammas,
                self.gate_cap,
                self.up_cap,
            )
        else:
            gate_up = grouped_sm120.nvfp4_expert_matmul(
                values=values,
                scales=scales,
                weight=self.w13_weight,
                weight_scales=self.w13_scale,
                offsets=offsets,
                tokens=tokens,
            )
            values, scales, amax = experts_sm120.nvfp4_routed_swiglu_quantize(
                acc=gate_up,
                acc_amax=amax,
                w_amax=self.w13_amax,
                w_denominator=self.w13_outer_scale_denominator,
                gammas=gammas,
                offsets=offsets,
                gate_cap=self.gate_cap,
                up_cap=self.up_cap,
            )
        w2_scale = self.w2_scale
        if w2_scale.stride() == (0,) * w2_scale.ndim:
            import inkling_scodes
            w2_scale = inkling_scodes.materialize_scale(w2_scale, self.w2_weight.shape[0])
        out = kernel.w2_combine_bf16(
            torch,
            values,
            scales,
            self.w2_weight,
            w2_scale,
            offsets,
            amax,
            self.w2_amax,
            self.w2_outer_scale_denominator,
            dst2src,
            top_k,
            tokens,
        )
        return out if combine else RoutedOutput(out, None, 0)

    _forward_sm120_fused.__wrapped__ = orig
    setattr(_forward_sm120_fused, MARK_COMBINE, True)
    cls._forward_sm120 = _forward_sm120_fused


def _hook_prepare():
    """Pre-build JIT module and pre-allocate SM120 workspaces at model load time (outside CUDA graph capture)."""
    from inkling_moe2 import _hook
    from . import kernel

    def _wrap_model(model_mod):
        for cls_name in ("Inkling2LoopForConditionalGeneration", "Inkling2ForConditionalGeneration", "Inkling2CausalLLM"):
            cls = getattr(model_mod, cls_name, None)
            orig_load = getattr(cls, "load_weights", None) if cls is not None else None
            if orig_load is None or getattr(orig_load, "_inkling_moefuse_prep", False):
                continue

            def _make(orig):
                def _load_and_prep(self, *args, **kwargs):
                    res = orig(self, *args, **kwargs)
                    import torch

                    if torch.cuda.is_available():
                        dev = torch.device("cuda", torch.cuda.current_device())
                        kernel.module()
                        kernel.prepare(torch, dev)
                        _log(f"prepared SM120 JIT + workspaces (hash={kernel.source_hash()})")
                    return res

                _load_and_prep._inkling_moefuse_prep = True
                return _load_and_prep

            cls.load_weights = _make(orig_load)

    _hook.when_imported("sglang.srt.models.inkling2", _wrap_model)


def install() -> bool:
    if STATE["installed"]:
        return True
    parts = _parse_parts(os.environ.get("INKLING_MOEFUSE", ""))
    if not parts:
        return False
    min_rows = int(os.environ.get("INKLING_MOEFUSE_SWIGLU_MIN_ROWS", "1024") or 1024)
    min_tokens = int(os.environ.get("INKLING_MOEFUSE_COMBINE_MIN_TOKENS", "1024") or 1024)
    from inkling_moe2 import _hook

    if "swiglu" in parts:
        _hook.when_imported(
            "sglang.kernels.ops.moe.inkling2_experts_sm120",
            lambda mod: _patch_experts_sm120(mod, min_rows),
        )
    if "combine" in parts:
        _hook.when_imported(
            "sglang.srt.models.inkling_common.inkling2_moe",
            lambda mod: _patch_moe_forward(mod, min_tokens, use_w13=("w13" in parts)),
        )
    _hook_prepare()
    STATE["installed"] = True
    STATE["parts"] = parts
    from . import kernel
    _log(
        f"enabled {','.join(parts)} (swiglu_min_rows={min_rows}, combine_min_tokens={min_tokens}, "
        f"w2_mode={kernel.W2_MODE})"
    )
    return True
