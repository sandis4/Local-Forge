"""
Ð£Ð½Ð¸Ð²ÐµÑ€ÑÐ°Ð»ÑŒÐ½Ñ‹Ð¹ Ð·Ð°Ð³Ñ€ÑƒÐ·Ñ‡Ð¸Ðº Ð¼Ð¾Ð´ÐµÐ»ÐµÐ¹ Ð´Ð»Ñ Ð´Ð¾Ð¾Ð±ÑƒÑ‡ÐµÐ½Ð¸Ñ Ð½Ð° CPU.

ÐžÐ±Ñ‹Ñ‡Ð½Ð°Ñ Ð·Ð°Ð³Ñ€ÑƒÐ·ÐºÐ°, ÐµÑÐ»Ð¸ Ð²ÐµÑÐ° Ð²Ð»ÐµÐ·Ð°ÑŽÑ‚ Ð² RAM. Ð•ÑÐ»Ð¸ Ð¼Ð¾Ð´ÐµÐ»ÑŒ Ð±Ð¾Ð»ÑŒÑˆÐµ Ð´Ð¾ÑÑ‚ÑƒÐ¿Ð½Ð¾Ð¹ Ð¿Ð°Ð¼ÑÑ‚Ð¸
(Ð½Ð°Ð¿Ñ€Ð¸Ð¼ÐµÑ€ Qwen3.5-9B = ~18 Ð“Ð‘ bf16 Ð½Ð° Ð¼Ð°ÑˆÐ¸Ð½Ðµ Ñ 16 Ð“Ð‘ RAM) â€” mmap-Ð·Ð°Ð³Ñ€ÑƒÐ·ÐºÐ°:
ÑÐºÐµÐ»ÐµÑ‚ Ð¼Ð¾Ð´ÐµÐ»Ð¸ ÑÑ‚Ñ€Ð¾Ð¸Ñ‚ÑÑ Ð½Ð° meta-ÑƒÑÑ‚Ñ€Ð¾Ð¹ÑÑ‚Ð²Ðµ, Ð²ÐµÑÐ° Ð¿Ð¾Ð´ÑÑ‚Ð°Ð²Ð»ÑÑŽÑ‚ÑÑ zero-copy
Ð¸Ð· safetensors (ÑÑ‚Ñ€Ð°Ð½Ð¸Ñ†Ñ‹ Ñ‡Ð¸Ñ‚Ð°ÑŽÑ‚ÑÑ Ñ Ð´Ð¸ÑÐºÐ° Ð¿Ð¾ Ð¼ÐµÑ€Ðµ Ð¾Ð±Ñ€Ð°Ñ‰ÐµÐ½Ð¸Ñ).

Ð Ð°Ð±Ð¾Ñ‚Ð°ÐµÑ‚ Ñ Ð»ÑŽÐ±Ñ‹Ð¼Ð¸ HF-Ð°Ñ€Ñ…Ð¸Ñ‚ÐµÐºÑ‚ÑƒÑ€Ð°Ð¼Ð¸ (Qwen, Gemma, Llama Ð¸ Ñ‚.Ð´.).
"""

import glob
import os
import threading
import types
from collections import OrderedDict

import psutil
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}
_DTYPE_SIZES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}

# Ð§Ð°ÑÑ‚Ð¸ Ð¸Ð¼ÐµÐ½Ð¸ Ð¼Ð¾Ð´ÑƒÐ»Ñ, ÐºÐ¾Ñ‚Ð¾Ñ€Ñ‹Ðµ Ð½Ðµ Ñ‚Ñ€Ð¾Ð³Ð°ÐµÐ¼ LoRA-Ñ„Ð¸Ð»ÑŒÑ‚Ñ€Ð¾Ð¼ (Ð¼ÑƒÐ»ÑŒÑ‚Ð¸Ð¼Ð¾Ð´Ð°Ð»ÑŒÐ½Ñ‹Ðµ Ð±Ð°ÑˆÐ½Ð¸)
VISION_AUDIO_HINTS = ("visual", "vision", "audio", "multi_modal", "projector", "patch_embed", "conv")


def _shard_paths(model_dir: str):
    return sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))


def build_shard_index(model_dir: str):
    """ÐšÐ°Ñ€Ñ‚Ð° key -> Ð¿ÑƒÑ‚ÑŒ ÑˆÐ°Ñ€Ð´Ð° + ÑÑƒÐ¼Ð¼Ð°Ñ€Ð½Ñ‹Ð¹ Ñ€Ð°Ð·Ð¼ÐµÑ€ Ð²ÐµÑÐ¾Ð² + dtype Ð¿ÐµÑ€Ð²Ð¾Ð³Ð¾ float-Ñ‚ÐµÐ½Ð·Ð¾Ñ€Ð°."""
    index, total_bytes, first_dtype = {}, 0, torch.float32
    for path in _shard_paths(model_dir):
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                sl = f.get_slice(key)
                shape, dt = sl.get_shape(), sl.get_dtype()
                numel = 1
                for s in shape:
                    numel *= s
                total_bytes += numel * _DTYPE_SIZES.get(str(dt), 4)
                index.setdefault(key, path)
                if str(dt) in _DTYPES and first_dtype == torch.float32:
                    first_dtype = _DTYPES[str(dt)]
    return index, total_bytes, first_dtype


def _resolve_dtype(dtype_str: str, fallback: torch.dtype) -> torch.dtype:
    return {"auto": fallback, "bf16": torch.bfloat16, "float16": torch.float16,
            "fp16": torch.float16, "float32": torch.float32, "fp32": torch.float32}.get(dtype_str, fallback)


def _set_param(model, full_name: str, tensor):
    parent = model
    parts = full_name.split(".")
    for p in parts[:-1]:
        parent = getattr(parent, p)
    parent._parameters[parts[-1]] = torch.nn.Parameter(tensor, requires_grad=False)


def _find_rope_base(cfg):
    """rope_theta Ð¼Ð¾Ð¶ÐµÑ‚ Ð»ÐµÐ¶Ð°Ñ‚ÑŒ Ð½Ð° Ð²ÐµÑ€Ñ…Ð½ÐµÐ¼ ÑƒÑ€Ð¾Ð²Ð½Ðµ Ð¸Ð»Ð¸ Ð²Ð¾ Ð²Ð»Ð¾Ð¶ÐµÐ½Ð½Ñ‹Ñ… ÐºÐ¾Ð½Ñ„Ð¸Ð³Ð°Ñ… (gemma4: text_config)."""
    for obj in (cfg, getattr(cfg, "text_config", None), getattr(cfg, "vision_config", None),
                getattr(cfg, "audio_config", None)):
        base = getattr(obj, "rope_theta", None)
        if base:
            return float(base)
    return 10000.0


def _rope_scaling_factor(cfg):
    rs = getattr(cfg, "rope_scaling", None) or getattr(getattr(cfg, "text_config", None), "rope_scaling", None)
    if isinstance(rs, dict) and rs.get("rope_type") in ("linear", "llama3") and rs.get("factor"):
        return float(rs["factor"])
    return 1.0


def _reconstruct_buffer(module, bname: str, meta_buf: torch.Tensor, cfg, module_name: str = "") -> torch.Tensor:
    """Ð—Ð°Ð¿Ð°ÑÐ½Ñ‹Ðµ Ñ„Ð¾Ñ€Ð¼ÑƒÐ»Ñ‹ Ð´Ð»Ñ Ð±ÑƒÑ„ÐµÑ€Ð¾Ð², ÐºÐ¾Ñ‚Ð¾Ñ€Ñ‹Ñ… Ð½ÐµÑ‚ Ð½Ð¸ Ð² Ñ‡ÐµÐºÐ¿Ð¾Ð¸Ð½Ñ‚Ðµ, Ð½Ð¸ Ð² Ð¿ÐµÑ€ÐµÑÐ¾Ð·Ð´Ð°Ð½Ð½Ð¾Ð¼ Ð¼Ð¾Ð´ÑƒÐ»Ðµ."""
    shape, dtype = meta_buf.shape, meta_buf.dtype
    if "inv_freq" in bname:
        length = shape[-1]
        dim = length * 2
        base = _find_rope_base(cfg)
        inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        return (inv / _rope_scaling_factor(cfg)).reshape(shape)
    if bname == "embed_scale":  # Ð¼Ð°ÑÑˆÑ‚Ð°Ð± ÑÐ¼Ð±ÐµÐ´Ð´Ð¸Ð½Ð³Ð¾Ð²
        # per-layer ÑÐ¼Ð±ÐµÐ´Ð´Ð¸Ð½Ð³Ð¸ (PLE) Ð¼Ð°ÑÑˆÑ‚Ð°Ð±Ð¸Ñ€ÑƒÑŽÑ‚ÑÑ Ð¿Ð¾ hidden_size_per_layer_input, Ð½Ðµ Ð¿Ð¾ dim Ð²ÐµÑÐ°
        tc = getattr(cfg, "text_config", cfg)
        if "per_layer" in module_name:
            v = float(getattr(tc, "hidden_size_per_layer_input", 0)) or float(getattr(tc, "hidden_size", 1))
        else:
            w = module._parameters.get("weight")
            v = float(w.shape[1]) if (w is not None and w.dim() == 2) else float(getattr(tc, "hidden_size", 1))
        return torch.tensor(v ** 0.5, dtype=dtype)
    if "softcap" in bname:
        cap = 50.0
        for obj in (getattr(module, "config", None), getattr(cfg, "audio_config", None),
                    getattr(cfg, "text_config", None), cfg):
            v = getattr(obj, "attention_logit_cap", None)
            if v:
                cap = float(v)
                break
        return torch.full(shape, cap, dtype=dtype)
    if "timescale" in bname:  # Ð¾Ñ‚Ð½Ð¾ÑÐ¸Ñ‚ÐµÐ»ÑŒÐ½Ñ‹Ðµ Ð¿Ð¾Ð·Ð¸Ñ†Ð¸Ð¾Ð½Ð½Ñ‹Ðµ ÐºÐ¾Ð´Ð¸Ñ€Ð¾Ð²ÐºÐ¸ (Ð°ÑƒÐ´Ð¸Ð¾)
        num = shape[-1]
        ts = 1.0 * torch.exp(torch.arange(num, dtype=torch.float32) * -__import__("math").log(10000.0) / max(1, num - 1))
        return ts.reshape(shape).to(dtype)
    return torch.zeros(shape, dtype=dtype)


def _rebuild_module_buffers(module, cfg):
    """ÐŸÑ‹Ñ‚Ð°ÐµÑ‚ÑÑ Ð¿ÐµÑ€ÐµÑÐ¾Ð·Ð´Ð°Ñ‚ÑŒ Ð¼Ð¾Ð´ÑƒÐ»ÑŒ Ð¸Ð· ÐµÐ³Ð¾ ÐºÐ¾Ð½Ñ„Ð¸Ð³Ð° Ð¸ ÑÐºÐ¾Ð¿Ð¸Ñ€Ð¾Ð²Ð°Ñ‚ÑŒ Ð¶Ð¸Ð²Ñ‹Ðµ Ð±ÑƒÑ„ÐµÑ€Ñ‹.
    Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ True, ÐµÑÐ»Ð¸ Ð²ÑÐµ Ð¼ÐµÑ‚Ð°-Ð±ÑƒÑ„ÐµÑ€Ñ‹ Ð¼Ð¾Ð´ÑƒÐ»Ñ Ð·Ð°ÐºÑ€Ñ‹Ñ‚Ñ‹."""
    meta_bufs = [bn for bn, b in module._buffers.items() if b is not None and b.device.type == "meta"]
    if not meta_bufs:
        return True
    mod_cfg = getattr(module, "config", None)
    if mod_cfg is None:
        return False
    fresh = None
    for kwargs in ({"device": torch.device("cpu")}, {}):
        try:
            fresh = type(module)(mod_cfg, **kwargs)
            break
        except Exception:
            continue
    if fresh is None:
        return False
    for bn, bb in fresh._buffers.items():
        if bn in meta_bufs and bb is not None and bb.device.type != "meta":
            old = module._buffers[bn]
            if bb.shape == old.shape and bb.is_floating_point() == old.is_floating_point():
                bb = bb.to(old.dtype)
            module._buffers[bn] = bb
    return all(module._buffers[bn].device.type != "meta" for bn in meta_bufs)


def _alias_keys(index):
    """ÐÐ»Ð¸Ð°ÑÑ‹ Ð¸Ð¼Ñ‘Ð½ ÐºÐ»ÑŽÑ‡ÐµÐ¹ ÑˆÐ°Ñ€Ð´Ð°: Ñ‡ÐµÐºÐ¿Ð¾Ð¸Ð½Ñ‚ Ð¼Ð¾Ð¶ÐµÑ‚ Ð±Ñ‹Ñ‚ÑŒ Ð¼ÑƒÐ»ÑŒÑ‚Ð¸Ð¼Ð¾Ð´Ð°Ð»ÑŒÐ½Ñ‹Ð¼
    (model.language_model.*, model.visual.*), Ð° ÑÐºÐµÐ»ÐµÑ‚ â€” Ñ‚ÐµÐºÑÑ‚Ð¾Ð²Ñ‹Ð¼ (model.*).
    Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ ÑÐ»Ð¾Ð²Ð°Ñ€ÑŒ Ð°Ð»Ð¸Ð°Ñ -> Ð¾Ñ€Ð¸Ð³Ð¸Ð½Ð°Ð»ÑŒÐ½Ñ‹Ð¹ ÐºÐ»ÑŽÑ‡ ÑˆÐ°Ñ€Ð´Ð°."""
    alias = {}
    for k in index:
        alias.setdefault(k, k)
        if ".language_model." in k:
            alias.setdefault(k.replace(".language_model.", "."), k)
        if k.startswith("language_model."):
            alias.setdefault("model." + k[len("language_model."):], k)
        if k.startswith("model.language_model."):
            alias.setdefault("model." + k[len("model.language_model."):], k)
    return alias


def _resolve_attn(attn: str = None):
    """auto/sdpa -> None (Ð´ÐµÑ„Ð¾Ð»Ñ‚ transformers, Ð½Ð° CPU ÑÑ‚Ð¾ sdpa);
    fa2 -> flash_attention_2 Ð¿Ñ€Ð¸ Ð½Ð°Ð»Ð¸Ñ‡Ð¸Ð¸ Ð¿Ð°ÐºÐµÑ‚Ð°, Ð¸Ð½Ð°Ñ‡Ðµ None + Ð¿Ñ€ÐµÐ´ÑƒÐ¿Ñ€ÐµÐ¶Ð´ÐµÐ½Ð¸Ðµ."""
    if attn in (None, "auto", "sdpa"):
        return None
    if attn == "fa2":
        import importlib
        if importlib.util.find_spec("flash_attn") is None:
            print("[Attn] ÐŸÐ°ÐºÐµÑ‚ flash-attn Ð½Ðµ ÑƒÑÑ‚Ð°Ð½Ð¾Ð²Ð»ÐµÐ½ â€” Ð¾Ñ‚ÐºÐ°Ñ‚ Ð½Ð° sdpa.")
            return None
        print("[Attn] FlashAttention-2 Ð²ÐºÐ»ÑŽÑ‡Ñ‘Ð½.")
        return "flash_attention_2"
    print(f"[Attn] ÐÐµÐ¸Ð·Ð²ÐµÑÑ‚Ð½Ñ‹Ð¹ Ð±ÑÐºÐµÐ½Ð´ '{attn}' â€” Ð¸ÑÐ¿Ð¾Ð»ÑŒÐ·ÑƒÑŽ Ð´ÐµÑ„Ð¾Ð»Ñ‚.")
    return None


def _is_moe_config(cfg):
    """Ð•ÑÑ‚ÑŒ Ð»Ð¸ Ð² ÐºÐ¾Ð½Ñ„Ð¸Ð³Ðµ ÑÐºÑÐ¿ÐµÑ€Ñ‚Ñ‹ (Gemma 4 E2B, Mixtral, Qwen-MoE Ð¸ Ñ‚.Ð¿.)."""
    for obj in (cfg, getattr(cfg, "text_config", None), getattr(cfg, "llm_config", None)):
        if obj is None:
            continue
        for key in ("num_experts", "num_local_experts", "n_routed_experts",
                    "num_experts_per_tok", "num_experts_per_token",
                    "moe_intermediate_size", "expert_intermediate_size"):
            if getattr(obj, key, None):
                return True
    return False


def _expert_tensors(model):
    """ÐŸÐ°Ñ€Ð°Ð¼ÐµÑ‚Ñ€Ñ‹ ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð² Ð¿Ð¾ Ð¸Ð¼ÐµÐ½Ð¸ Ð¼Ð¾Ð´ÑƒÐ»Ñ (experts / moe): ÑÐ±Ñ€Ð°ÑÑ‹Ð²Ð°ÐµÐ¼ Ð¸Ð· RAM
    Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð¸Ñ… ÑÑ‚Ñ€Ð°Ð½Ð¸Ñ†Ñ‹, Ð° Ð½Ðµ Ð²ÑÑŽ Ð¼Ð¾Ð´ÐµÐ»ÑŒ."""
    out, seen = [], set()
    for name, p in model.named_parameters(remove_duplicate=False):
        if p is None or p.device.type == "meta":
            continue
        low = name.lower()
        if "expert" not in low and ".moe." not in low and "block_sparse_moe" not in low:
            continue
        key = (p.data_ptr(), p.numel())
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def trim_expert_pages(model):
    """Ð­ÐºÑÐ¿ÐµÑ€Ð¸Ð¼ÐµÐ½Ñ‚Ð°Ð»ÑŒÐ½Ñ‹Ð¹ Ð»ÐµÐ½Ð¸Ð²Ñ‹Ð¹ MoE: Ð²Ñ‹Ð³Ñ€ÑƒÐ·Ð¸Ñ‚ÑŒ ÑÑ‚Ñ€Ð°Ð½Ð¸Ñ†Ñ‹ Ð²ÐµÑÐ¾Ð² ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð².

    Linux/macOS â€” madvise(MADV_DONTNEED) Ð¿Ð¾ Ð´Ð¸Ð°Ð¿Ð°Ð·Ð¾Ð½Ð°Ð¼ ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð½Ñ‹Ñ… Ñ‚ÐµÐ½Ð·Ð¾Ñ€Ð¾Ð²
    (Ð¾Ð½Ð¸ file-backed Ð¸Ð· safetensors, Ð¿Ð¾ÑÑ‚Ð¾Ð¼Ñƒ Ñ‡Ð¸Ñ‚Ð°ÑŽÑ‚ÑÑ ÑÐ½Ð¾Ð²Ð° Ñ Ð´Ð¸ÑÐºÐ°).
    Windows â€” EmptyWorkingSet Ð¿Ñ€Ð¾Ñ†ÐµÑÑÐ°.

    Ð’Ñ‹Ð·Ñ‹Ð²Ð°Ñ‚ÑŒ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð¿Ð¾ÑÐ»Ðµ Ð³ÐµÐ½ÐµÑ€Ð°Ñ†Ð¸Ð¸ Ð¸ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð´Ð»Ñ mmap-Ð·Ð°Ð³Ñ€ÑƒÐ·ÐºÐ¸: Ð´Ð»Ñ
    Ð°Ð½Ð¾Ð½Ð¸Ð¼Ð½Ð¾Ð¹ Ð¿Ð°Ð¼ÑÑ‚Ð¸ MADV_DONTNEED Ð¾Ð±Ð½ÑƒÐ»Ð¸Ð» Ð±Ñ‹ Ð²ÐµÑÐ°.
    """
    if not getattr(model, "_moe_lazy", False):
        return
    import ctypes
    import sys
    try:
        if os.name == "nt":
            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            psapi.EmptyWorkingSet.restype = ctypes.c_int
            if not psapi.EmptyWorkingSet(kernel32.GetCurrentProcess()):
                print("[MoE] EmptyWorkingSet Ð½Ðµ ÑƒÐ´Ð°Ð»ÑÑ", file=sys.stderr)
            return
        import mmap as _mmap
        libc = ctypes.CDLL(None)
        madvise = libc.madvise
        madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        madvise.restype = ctypes.c_int
        page = _mmap.PAGESIZE
        for t in getattr(model, "_moe_expert_tensors", None) or []:
            try:
                size = t.numel() * t.element_size()
                if size <= 0:
                    continue
                addr = t.data_ptr()
                start = addr - (addr % page)
                end = (addr + size + page - 1) // page * page
                madvise(ctypes.c_void_p(start), ctypes.c_size_t(end - start), 4)  # MADV_DONTNEED
            except Exception:
                continue
    except Exception as e:
        print(f"[MoE] ÑÐ±Ñ€Ð¾Ñ ÑÑ‚Ñ€Ð°Ð½Ð¸Ñ† Ð½Ðµ ÑƒÐ´Ð°Ð»ÑÑ: {e}", file=sys.stderr)


class _StreamExpertCache:
    """ÐžÐ³Ñ€Ð°Ð½Ð¸Ñ‡ÐµÐ½Ð½Ñ‹Ð¹ LRU-ÐºÑÑˆ Ð²ÐµÑÐ¾Ð² ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð², Ñ‡Ð¸Ñ‚Ð°ÐµÐ¼Ñ‹Ñ… Ð¿Ñ€ÑÐ¼Ð¾ Ð¸Ð· safetensors.

    Ð”Ð»Ñ ÑƒÐ¿Ð°ÐºÐ¾Ð²Ð°Ð½Ð½Ñ‹Ñ… ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð² (3D gate_up_proj/down_proj) Ñ‡Ð¸Ñ‚Ð°ÐµÑ‚ÑÑ Ñ‚Ð¾Ð»ÑŒÐºÐ¾
    ÑÑ€ÐµÐ· [expert_idx]; Ð´Ð»Ñ Ð¿Ð¾-ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð½Ñ‹Ñ… ÐºÐ»ÑŽÑ‡ÐµÐ¹ â€” Ð¾Ñ‚Ð´ÐµÐ»ÑŒÐ½Ñ‹Ð¹ Ñ‚ÐµÐ½Ð·Ð¾Ñ€. Ð¢Ð°Ðº RAM
    Ð¾Ð³Ñ€Ð°Ð½Ð¸Ñ‡ÐµÐ½ ÐºÑÑˆÐµÐ¼, Ð° Ð½Ðµ Ñ€Ð°Ð·Ð¼ÐµÑ€Ð¾Ð¼ Ð²ÑÐµÑ… ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð².
    """

    def __init__(self, index, max_bytes):
        self.index = index
        self.max_bytes = max(64 * 1024 * 1024, int(max_bytes))
        self.handles = {}
        self.cache = OrderedDict()
        self.bytes = 0
        self.lock = threading.Lock()

    def _handle(self, path):
        h = self.handles.get(path)
        if h is None:
            h = safe_open(path, framework="pt", device="cpu")
            self.handles[path] = h
        return h

    def tensor(self, key):
        def load():
            return self._handle(self.index[key]).get_tensor(key)
        return self._cached(key, load)

    def slice(self, key, idx):
        def load():
            return self._handle(self.index[key]).get_slice(key)[idx]
        return self._cached((key, idx), load)

    def _cached(self, cache_key, load):
        with self.lock:
            hit = self.cache.get(cache_key)
            if hit is not None:
                self.cache.move_to_end(cache_key)
                return hit[0]
        t = load()
        size = t.numel() * t.element_size()
        with self.lock:
            hit = self.cache.get(cache_key)
            if hit is not None:
                return hit[0]
            while self.bytes + size > self.max_bytes and self.cache:
                _, (_, old_size) = self.cache.popitem(last=False)
                self.bytes -= old_size
            self.cache[cache_key] = (t, size)
            self.bytes += size
        return t


def _stream_specs(model, alias):
    """ÐÐ°Ð¹Ñ‚Ð¸ Ð¼Ð¾Ð´ÑƒÐ»Ð¸ ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð², ÐºÐ¾Ñ‚Ð¾Ñ€Ñ‹Ðµ ÑƒÐ¼ÐµÐµÐ¼ Ñ‡Ð¸Ñ‚Ð°Ñ‚ÑŒ Ð¿Ð¾ Ñ‚Ñ€ÐµÐ±Ð¾Ð²Ð°Ð½Ð¸ÑŽ.

    ÐŸÐ¾Ð´Ð´ÐµÑ€Ð¶Ð°Ð½Ñ‹ Ð°Ñ€Ñ…Ð¸Ñ‚ÐµÐºÑ‚ÑƒÑ€Ñ‹ Ñ `*Experts` Ð¸ Ð¿Ð¾Ð»ÑÐ¼Ð¸ gate_up_proj/down_proj:
    Gemma 4 MoE, Qwen2/3-MoE, Mixtral Ð¸ Ñ‚.Ð¿. Ð§ÐµÐºÐ¿Ð¾Ð¸Ð½Ñ‚ Ð¼Ð¾Ð¶ÐµÑ‚ Ñ…Ñ€Ð°Ð½Ð¸Ñ‚ÑŒ ÐºÐ°Ðº
    ÑƒÐ¿Ð°ÐºÐ¾Ð²Ð°Ð½Ð½Ñ‹Ðµ 3D-Ñ‚ÐµÐ½Ð·Ð¾Ñ€Ñ‹, Ñ‚Ð°Ðº Ð¸ Ð¾Ñ‚Ð´ÐµÐ»ÑŒÐ½Ñ‹Ðµ gate/up/down Ð½Ð° ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð°.
    """
    specs = []
    for name, mod in model.named_modules():
        if not type(mod).__name__.endswith("Experts"):
            continue
        if not (hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj")):
            continue
        # ÐŸÐ¾Ñ‚Ð¾ÐºÐ¾Ð²Ñ‹Ð¹ forward Ð¿Ð¾Ð²Ñ‚Ð¾Ñ€ÑÐµÑ‚ ÐºÐ¾Ð½ÐºÑ€ÐµÑ‚Ð½ÑƒÑŽ ÑÐ¸Ð³Ð½Ð°Ñ‚ÑƒÑ€Ñƒ. Ð•ÑÐ»Ð¸ Ñƒ ÐºÐ»Ð°ÑÑÐ°
        # Ð´Ñ€ÑƒÐ³Ð°Ñ â€” Ð½Ðµ Ñ€Ð¸ÑÐºÑƒÐµÐ¼, ÑƒÑ…Ð¾Ð´Ð¸Ð¼ Ð² Ð·Ð°Ð¿Ð°ÑÐ½Ð¾Ð¹ Ñ€ÐµÐ¶Ð¸Ð¼.
        try:
            import inspect
            params = [p.name for p in inspect.signature(type(mod).forward).parameters.values()
                      if p.name != "self"]
            if params[:3] != ["hidden_states", "top_k_index", "top_k_weights"]:
                continue
        except (TypeError, ValueError):
            continue
        gu_key = alias.get(f"{name}.gate_up_proj")
        down_key = alias.get(f"{name}.down_proj")
        stacked = bool(gu_key and down_key)
        per_expert = None
        if not stacked:
            n = int(getattr(mod, "num_experts", 0) or 0)
            per_expert = []
            for e in range(n):
                gk = alias.get(f"{name}.{e}.gate_proj.weight")
                uk = alias.get(f"{name}.{e}.up_proj.weight")
                dk = alias.get(f"{name}.{e}.down_proj.weight")
                if not (gk and uk and dk):
                    per_expert = None
                    break
                per_expert.append((gk, uk, dk))
        if stacked or per_expert:
            specs.append((name, mod, stacked, gu_key, down_key, per_expert))
    return specs


class _StreamLinear(torch.autograd.Function):
    """linear(x, W) Ñ W Ñ Ð´Ð¸ÑÐºÐ°: Ð² Ð³Ñ€Ð°Ñ„Ðµ Ð½Ðµ Ð´ÐµÑ€Ð¶Ð¸Ð¼ W, Ð² backward Ñ‡Ð¸Ñ‚Ð°ÐµÐ¼ ÑÐ½Ð¾Ð²Ð°.

    Ð”Ð»Ñ Ð¸Ð½Ñ„ÐµÑ€ÐµÐ½ÑÐ° ÑÑ‚Ð¾ Ð¾Ð±Ñ‹Ñ‡Ð½Ñ‹Ð¹ forward; Ð´Ð»Ñ Ð¾Ð±ÑƒÑ‡ÐµÐ½Ð¸Ñ Ð±Ð°Ð·Ð¾Ð²Ñ‹Ðµ Ð²ÐµÑÐ° ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð²
    Ð·Ð°Ð¼Ð¾Ñ€Ð¾Ð¶ÐµÐ½Ñ‹, Ð¿Ð¾ÑÑ‚Ð¾Ð¼Ñƒ Ð½ÑƒÐ¶ÐµÐ½ Ñ‚Ð¾Ð»ÑŒÐºÐ¾ grad Ð¿Ð¾ x.
    """

    @staticmethod
    def forward(ctx, x, cache, key, idx):
        ctx.cache = cache
        ctx.key = key
        ctx.idx = idx
        w = cache.tensor(key) if idx is None else cache.slice(key, idx)
        return torch.nn.functional.linear(x, w)

    @staticmethod
    def backward(ctx, grad_out):
        w = ctx.cache.tensor(ctx.key) if ctx.idx is None else ctx.cache.slice(ctx.key, ctx.idx)
        return grad_out @ w, None, None, None


def _make_stream_forward(module, cache, name, stacked, gu_key, down_key, per_expert):
    """forward, Ð¿Ð¾Ð²Ñ‚Ð¾Ñ€ÑÑŽÑ‰Ð¸Ð¹ ÑˆÑ‚Ð°Ñ‚Ð½ÑƒÑŽ Ð¼Ð°Ñ‚ÐµÐ¼Ð°Ñ‚Ð¸ÐºÑƒ ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð², Ð½Ð¾ Ð²ÐµÑÐ° Ñ‡Ð¸Ñ‚Ð°ÐµÑ‚ Ñ Ð´Ð¸ÑÐºÐ°."""
    num_experts = int(module.num_experts)
    act_fn = module.act_fn

    def forward(self, hidden_states, top_k_index, top_k_weights, *args, **kwargs):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = torch.nn.functional.one_hot(top_k_index, num_classes=num_experts).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = int(e[0])
            if e == num_experts:
                continue
            pos, tok = torch.where(mask[e])
            x = hidden_states[tok]
            if stacked:
                gate, up = _StreamLinear.apply(x, cache, gu_key, e).chunk(2, dim=-1)
                down = _StreamLinear.apply(act_fn(gate) * up, cache, down_key, e)
            else:
                gk, uk, dk = per_expert[e]
                gate = _StreamLinear.apply(x, cache, gk, None)
                up = _StreamLinear.apply(x, cache, uk, None)
                down = _StreamLinear.apply(act_fn(gate) * up, cache, dk, None)
            y = down * top_k_weights[tok, pos, None]
            final.index_add_(0, tok, y.to(final.dtype))
        return final

    return forward


def load_model_auto(model_dir: str, dtype_str: str = "auto", gradient_checkpointing: bool = True,
                    force_mmap: bool = None, attn: str = None, quant4=None,
                    moe_lazy: bool = False):
    """
    Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ (model, info_dict). info: mmap=bool, weights_gb=float, dtype=str, quant=bool.
    mmap Ð²ÐºÐ»ÑŽÑ‡Ð°ÐµÑ‚ÑÑ Ð°Ð²Ñ‚Ð¾Ð¼Ð°Ñ‚Ð¸Ñ‡ÐµÑÐºÐ¸, ÐµÑÐ»Ð¸ Ð²ÐµÑÐ° Ð·Ð°Ð½Ð¸Ð¼Ð°ÑŽÑ‚ > 70% Ð´Ð¾ÑÑ‚ÑƒÐ¿Ð½Ð¾Ð¹ RAM.
    quant4 (None=auto): Ð½Ð° CUDA Ñ bitsandbytes Ð³Ñ€ÑƒÐ·Ð¸Ð¼ Ð±Ð°Ð·Ñƒ Ð² NF4 â€” Ð¸Ð½Ð°Ñ‡Ðµ 9B bf16
    (19 Ð“Ð‘) Ð½Ðµ Ð²Ð»ÐµÐ·ÐµÑ‚ Ð² 16 Ð“Ð‘ T4/P100. Ð’Ð¾Ð·Ð²Ñ€Ð°Ñ‰Ð°ÐµÑ‚ quant=True (Ð²ÐµÑÐ° ÑƒÐ¶Ðµ Ð½Ð° GPU).
    """
    if not _shard_paths(model_dir):
        raise FileNotFoundError(f"Ð’ {model_dir} Ð½ÐµÑ‚ *.safetensors â€” Ð½ÐµÑ‡ÐµÐ³Ð¾ Ð·Ð°Ð³Ñ€ÑƒÐ¶Ð°Ñ‚ÑŒ")

    index, total_bytes, first_dtype = build_shard_index(model_dir)
    avail = psutil.virtual_memory().available

    # Ð­ÐºÑÐ¿ÐµÑ€Ð¸Ð¼ÐµÐ½Ñ‚Ð°Ð»ÑŒÐ½Ñ‹Ð¹ Ð»ÐµÐ½Ð¸Ð²Ñ‹Ð¹ MoE: cfg Ð½ÑƒÐ¶ÐµÐ½ Ð´Ð¾ Ð²Ñ‹Ð±Ð¾Ñ€Ð° ÑÑ‚Ñ€Ð°Ñ‚ÐµÐ³Ð¸Ð¸ Ð·Ð°Ð³Ñ€ÑƒÐ·ÐºÐ¸.
    cfg = None
    moe_active = False
    if moe_lazy:
        cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        moe_active = _is_moe_config(cfg)
        if moe_active:
            print("[MoE] Ð­ÐºÑÐ¿ÐµÑ€Ð¸Ð¼ÐµÐ½Ñ‚Ð°Ð»ÑŒÐ½Ñ‹Ð¹ Ñ€ÐµÐ¶Ð¸Ð¼: Ð²ÐµÑÐ° ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð² Ñ‡Ð¸Ñ‚Ð°ÑŽÑ‚ÑÑ Ñ SSD Ð¿Ð¾ Ñ‚Ñ€ÐµÐ±Ð¾Ð²Ð°Ð½Ð¸ÑŽ "
                  "Ð¸ ÐºÑÑˆÐ¸Ñ€ÑƒÑŽÑ‚ÑÑ Ð¾Ð³Ñ€Ð°Ð½Ð¸Ñ‡ÐµÐ½Ð½Ð¾. Ð­Ñ‚Ð¾ ÑÐ¸Ð»ÑŒÐ½Ð¾ Ð½Ð°Ð³Ñ€ÑƒÐ¶Ð°ÐµÑ‚ Ð´Ð¸ÑÐº Ð¸ CPU; Ñ€Ð°Ð±Ð¾Ñ‚Ð°ÐµÑ‚ "
                  "Ñ‚Ð¾Ð»ÑŒÐºÐ¾ Ð´Ð»Ñ transformers (safetensors), Ð½Ðµ Ð´Ð»Ñ GGUF.")
        else:
            print("[MoE] Ð’ ÐºÐ¾Ð½Ñ„Ð¸Ð³Ðµ Ð¼Ð¾Ð´ÐµÐ»Ð¸ Ð½ÐµÑ‚ ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð² â€” Ð»ÐµÐ½Ð¸Ð²Ñ‹Ð¹ Ñ€ÐµÐ¶Ð¸Ð¼ Ð²Ñ‹ÐºÐ»ÑŽÑ‡ÐµÐ½.")

    # 50% Ð´Ð¾ÑÑ‚ÑƒÐ¿Ð½Ð¾Ð¹ RAM: ÐµÑÐ»Ð¸ Ð²ÐµÑÐ° Ð±Ð¾Ð»ÑŒÑˆÐµ â€” mmap. ÐÐ° 16 Ð“Ð‘ Ð¼Ð°ÑˆÐ¸Ð½Ðµ ÑÑ‚Ð¾ Ð·Ð½Ð°Ñ‡Ð¸Ñ‚,
    # Ñ‡Ñ‚Ð¾ Ð²ÑÑ‘ ÐºÑ€ÑƒÐ¿Ð½ÐµÐµ ~4 Ð“Ð‘ Ð²ÑÐµÐ³Ð´Ð° Ð¸Ð´Ñ‘Ñ‚ Ñ‡ÐµÑ€ÐµÐ· mmap (Ð±ÐµÐ·Ð¾Ð¿Ð°ÑÐ½Ð¾ Ð´Ð»Ñ Ñ€Ð°Ð±Ð¾Ñ‚Ñ‹ Ð·Ð° ÐŸÐš)
    need_mmap = force_mmap if force_mmap is not None else (total_bytes > 0.50 * avail)
    if moe_active:
        need_mmap = True  # Ð±ÐµÐ· mmap Ð½ÐµÑ‚ Ð»ÐµÐ½Ð¸Ð²Ð¾Ð¹ Ð¿Ð¾Ð´ÐºÐ°Ñ‡ÐºÐ¸ ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð²
    dtype = _resolve_dtype(dtype_str, first_dtype)
    attn_impl = _resolve_attn(attn)
    info = {"mmap": need_mmap, "weights_gb": total_bytes / 1e9, "dtype": str(dtype),
            "quant": False, "moe_lazy": moe_active}

    if moe_active and quant4 is True:
        print("[MoE] 4-bit GPU Ð½ÐµÑÐ¾Ð²Ð¼ÐµÑÑ‚Ð¸Ð¼ Ñ Ð»ÐµÐ½Ð¸Ð²Ñ‹Ð¼ MoE â€” quant4 Ð¾Ñ‚ÐºÐ»ÑŽÑ‡Ñ‘Ð½, "
              "Ð³Ñ€ÑƒÐ·Ð»ÑŽ Ñ‡ÐµÑ€ÐµÐ· mmap Ñ Ð´Ð¸ÑÐºÐ°.")

    # QLoRA: 4-Ð±Ð¸Ñ‚Ð½Ð°Ñ Ð±Ð°Ð·Ð° Ð´Ð»Ñ CUDA (Ð°Ð²Ñ‚Ð¾ â€” ÐºÐ¾Ð³Ð´Ð° bf16 Ð½Ðµ Ð²Ð»ÐµÐ·ÐµÑ‚ Ð² VRAM)
    import torch as _torch
    use_cuda = _torch.cuda.is_available()
    vram = 0
    if use_cuda:
        try:
            vram = _torch.cuda.get_device_properties(0).total_memory / 1e9
        except Exception:
            vram = 0
    want_quant = (not moe_active) and (quant4 is True or
                  (quant4 in (None, "auto") and use_cuda and vram > 0
                   and total_bytes / 1e9 > 0.60 * vram))
    if want_quant:
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
            qconf = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=_torch.bfloat16)
            kw = dict(quantization_config=qconf, device_map={"": 0},
                      low_cpu_mem_usage=True)
            if attn_impl:
                kw["attn_implementation"] = attn_impl
            model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, **kw)
            if gradient_checkpointing:
                try:
                    model.gradient_checkpointing_enable()
                except Exception:
                    pass
            info["quant"] = True
            info["mmap"] = False
            print(f"[Loader] QLoRA: Ð±Ð°Ð·Ð° Ð² NF4-4bit Ð½Ð° GPU "
                  f"({total_bytes/1e9:.1f} Ð“Ð‘ -> ~{total_bytes/1e9/4:.1f} Ð“Ð‘ VRAM).")
            return model, info
        except Exception as e:
            print(f"[Loader] 4-bit Ð½Ðµ Ð²Ð·Ð»ÐµÑ‚ÐµÐ» ({str(e)[:150]}) â€” ÐµÐ´Ñƒ Ð¾Ð±Ñ‹Ñ‡Ð½Ñ‹Ð¼ Ð¿ÑƒÑ‚Ñ‘Ð¼.")
            if quant4 is True:
                raise RuntimeError(f"--quant4 on Ñ‚Ñ€ÐµÐ±ÑƒÐµÑ‚ bitsandbytes+CUDA: {e}")

    if not need_mmap:
        kw = dict(dtype=dtype, low_cpu_mem_usage=True)
        if attn_impl:
            kw["attn_implementation"] = attn_impl
        model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, **kw)
        if gradient_checkpointing:
            model.gradient_checkpointing_enable()
        return model, info

    print(f"[Loader] Ð’ÐµÑÐ° {total_bytes/1e9:.1f} Ð“Ð‘ > 50% Ð´Ð¾ÑÑ‚ÑƒÐ¿Ð½Ð¾Ð¹ RAM ({avail/1e9:.1f} Ð“Ð‘) â€” mmap-Ð·Ð°Ð³Ñ€ÑƒÐ·ÐºÐ°")
    if cfg is None:
        cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    if attn_impl:
        try:
            cfg.attn_implementation = attn_impl
        except Exception:
            pass
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, dtype=first_dtype)

    alias = _alias_keys(index)
    handles = {}

    # Ð›ÐµÐ½Ð¸Ð²Ñ‹Ð¹ MoE: Ð¼Ð¾Ð´ÑƒÐ»Ð¸ ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð² Ð½Ðµ Ð·Ð°Ð¿Ð¾Ð»Ð½ÑÐµÐ¼ â€” Ð¸Ñ… Ð²ÐµÑÐ° Ñ‡Ð¸Ñ‚Ð°ÐµÑ‚ ÐºÑÑˆ Ð¿Ð¾ Ñ‚Ñ€ÐµÐ±Ð¾Ð²Ð°Ð½Ð¸ÑŽ.
    stream_specs = _stream_specs(model, alias) if moe_active else []
    stream_names = set()
    for _n, _m, _stacked, *_rest in stream_specs:
        stream_names.add(f"{_n}.gate_up_proj")
        stream_names.add(f"{_n}.down_proj")

    def get_tensor(key):
        path = index[key]
        if path not in handles:
            handles[path] = safe_open(path, framework="pt", device="cpu")
        return handles[path].get_tensor(key)

    # 1) ÐŸÐ¾Ð´ÑÑ‚Ð°Ð½Ð¾Ð²ÐºÐ° Ð²ÐµÑÐ¾Ð² (zero-copy) Ð¿Ð¾ Ñ‚Ð¾Ñ‡Ð½Ñ‹Ð¼ Ð¸Ð¼ÐµÐ½Ð°Ð¼ Ð¸ Ð°Ð»Ð¸Ð°ÑÐ°Ð¼
    filled = {}
    for name, module in model.named_modules():
        for pname, p in list(module._parameters.items()):
            if p is None:
                continue
            full = f"{name}.{pname}" if name else pname
            if full in stream_names:
                continue
            key = alias.get(full)
            if key is not None:
                w = get_tensor(key)
                module._parameters[pname] = torch.nn.Parameter(w, requires_grad=False)
                filled[full] = w

    # 2) Ð”Ð¾Ð³Ñ€ÑƒÐ¶Ð°ÐµÐ¼ Ð¿Ñ€Ð¾Ð¿ÑƒÑÐºÐ¸ (ties Ð²Ñ€Ð¾Ð´Ðµ lm_head.weight, Ð½ÐµÑÑ‚Ð°Ð½Ð´Ð°Ñ€Ñ‚Ð½Ñ‹Ðµ ÐºÐ»ÑŽÑ‡Ð¸)
    for full, p in model.named_parameters(remove_duplicate=False):
        if p is None or p.device.type != "meta" or full in stream_names:
            continue
        key = alias.get(full)
        if full in filled:
            _set_param(model, full, filled[full])
        elif key is not None:
            w = get_tensor(key)
            _set_param(model, full, w)
            filled[full] = w
        elif full.endswith("lm_head.weight"):
            # Tied-Ð³Ð¾Ð»Ð¾Ð²Ð°: Ð±ÐµÑ€Ñ‘Ð¼ Ñ‚ÐµÐ½Ð·Ð¾Ñ€ ÑÐ¼Ð±ÐµÐ´Ð´Ð¸Ð½Ð³Ð¾Ð² (Ð² Ð»ÑŽÐ±Ð¾Ð¼ Ð¼ÐµÑÑ‚Ðµ Ð¸ÐµÑ€Ð°Ñ€Ñ…Ð¸Ð¸)
            src_key = next((k for k in list(filled) + list(index) if k.endswith("embed_tokens.weight")), None)
            if src_key is not None:
                w = filled[src_key] if src_key in filled else get_tensor(src_key)
                _set_param(model, full, w)
                filled[full] = w

    # 3) Ð‘ÑƒÑ„ÐµÑ€Ñ‹: persistent Ð¸Ð· Ñ‡ÐµÐºÐ¿Ð¾Ð¸Ð½Ñ‚Ð°; Ð´Ð»Ñ non-persistent ÑÐ½Ð°Ñ‡Ð°Ð»Ð° Ð¿ÐµÑ€ÐµÑÐ¾Ð·Ð´Ð°Ñ‘Ð¼ Ð¼Ð¾Ð´ÑƒÐ»ÑŒ
    #    Ñ†ÐµÐ»Ð¸ÐºÐ¾Ð¼ (Ð·Ð½Ð°ÐµÑ‚ ÑÐ²Ð¾Ð¹ rope_theta/Ð¼Ð°ÑÑˆÑ‚Ð°Ð±Ñ‹), Ñ„Ð¾Ñ€Ð¼ÑƒÐ»Ñ‹ â€” Ð·Ð°Ð¿Ð°ÑÐ½Ð¾Ð¹ Ð¿ÑƒÑ‚ÑŒ
    for name, module in model.named_modules():
        has_meta_buf = any(b is not None and b.device.type == "meta" for b in module._buffers.values())
        if not has_meta_buf:
            continue
        closed = _rebuild_module_buffers(module, cfg)
        for bname, b in list(module._buffers.items()):
            if b is None or b.device.type != "meta":
                continue
            if closed:
                break
            full = f"{name}.{bname}" if name else bname
            key = alias.get(full)
            if key is not None:
                module._buffers[bname] = get_tensor(key)
            else:
                module._buffers[bname] = _reconstruct_buffer(module, bname, b, cfg, module_name=name)
        if not closed:
            still = [bn for bn, b in module._buffers.items() if b is not None and b.device.type == "meta"]
            if still:
                print(f"[Loader] Ð’ÐÐ˜ÐœÐÐÐ˜Ð•: Ñƒ {name} Ð½Ðµ Ð·Ð°ÐºÑ€Ñ‹Ð»Ð¸ÑÑŒ Ð±ÑƒÑ„ÐµÑ€Ñ‹: {still}")

    # 4) ÐšÐ¾Ð½Ñ‚Ñ€Ð¾Ð»ÑŒ: meta-Ñ‚ÐµÐ½Ð·Ð¾Ñ€Ð¾Ð² Ð½Ðµ Ð¾ÑÑ‚Ð°Ð»Ð¾ÑÑŒ (ÐºÑ€Ð¾Ð¼Ðµ Ð½Ð°Ð¼ÐµÑ€ÐµÐ½Ð½Ð¾ Ð¿Ð¾Ñ‚Ð¾ÐºÐ¾Ð²Ñ‹Ñ… ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð²)
    leftovers = [n for n, p in model.named_parameters(remove_duplicate=False)
                 if p is not None and p.device.type == "meta" and n not in stream_names]
    leftovers += [f"{n}.{bn}" for n, m in model.named_modules() for bn, b in m._buffers.items()
                  if b is not None and b.device.type == "meta"]
    if leftovers:
        raise RuntimeError(f"ÐŸÐ¾ÑÐ»Ðµ mmap-Ð·Ð°Ð³Ñ€ÑƒÐ·ÐºÐ¸ Ð¾ÑÑ‚Ð°Ð»Ð¸ÑÑŒ meta-Ñ‚ÐµÐ½Ð·Ð¾Ñ€Ñ‹: {leftovers[:10]}")

    model._mmap_handles = handles  # Ð´ÐµÑ€Ð¶Ð¸Ð¼ Ð´ÐµÑÐºÑ€Ð¸Ð¿Ñ‚Ð¾Ñ€Ñ‹ Ð¶Ð¸Ð²Ñ‹Ð¼Ð¸, Ð¿Ð¾ÐºÐ° Ð¶Ð¸Ð²Ñ‹ mmap-Ð²ÐµÑÐ°
    if stream_specs:
        budget_mb = int(os.environ.get("LOCAL_FORGE_MOE_CACHE_MB", "0") or 0)
        if budget_mb <= 0:
            budget_mb = int(min(2048.0, max(256.0, psutil.virtual_memory().available / 1e6 * 0.25)))
        streamer = _StreamExpertCache(index, budget_mb * 1024 * 1024)
        for name, mod, stacked, gu_key, down_key, per_expert in stream_specs:
            mod.forward = types.MethodType(
                _make_stream_forward(mod, streamer, name, stacked, gu_key, down_key, per_expert), mod)
        model._moe_stream_cache = streamer
        model._moe_stream = True
        info["moe_stream"] = True
        mode = "ÑƒÐ¿Ð°ÐºÐ¾Ð²Ð°Ð½Ð½Ñ‹Ðµ 3D" if all(s[2] for s in stream_specs) else "Ð¿Ð¾-ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð½Ñ‹Ðµ ÐºÐ»ÑŽÑ‡Ð¸"
        print(f"[MoE] ÐŸÐ¾Ñ‚Ð¾ÐºÐ¾Ð²Ñ‹Ð¹ Ñ€ÐµÐ¶Ð¸Ð¼: {len(stream_specs)} ÑÐ»Ð¾Ñ‘Ð², {mode}, "
              f"ÐºÑÑˆ ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð² {budget_mb} ÐœÐ‘. Ð’ÐµÑÐ° ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð² Ð½Ðµ Ð·Ð°Ð½Ð¸Ð¼Ð°ÑŽÑ‚ RAM Ñ†ÐµÐ»Ð¸ÐºÐ¾Ð¼.")
    if moe_active and not stream_specs:
        experts = _expert_tensors(model)
        model._moe_lazy = True
        model._moe_expert_tensors = experts
        print("[MoE] ÐÑ€Ñ…Ð¸Ñ‚ÐµÐºÑ‚ÑƒÑ€Ð° ÑÐºÑÐ¿ÐµÑ€Ñ‚Ð¾Ð² Ð½Ðµ Ð¿Ð¾Ð´Ð´ÐµÑ€Ð¶Ð°Ð½Ð° Ð¿Ð¾Ñ‚Ð¾ÐºÐ¾Ð²Ð¾ â€” ÑÑ‚Ð°Ñ€Ñ‹Ð¹ Ñ€ÐµÐ¶Ð¸Ð¼ "
              "(mmap + ÑÐ±Ñ€Ð¾Ñ ÑÑ‚Ñ€Ð°Ð½Ð¸Ñ† Ð¿Ð¾ÑÐ»Ðµ Ð³ÐµÐ½ÐµÑ€Ð°Ñ†Ð¸Ð¸).")
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    gc_collect = __import__("gc").collect()
    print(f"[Loader] mmap-Ð·Ð°Ð³Ñ€ÑƒÐ·ÐºÐ° Ð·Ð°Ð²ÐµÑ€ÑˆÐµÐ½Ð°: {len(filled)} Ñ‚ÐµÐ½Ð·Ð¾Ñ€Ð¾Ð², {total_bytes/1e9:.1f} Ð“Ð‘ Ð½Ð° Ð´Ð¸ÑÐºÐµ")
    return model, info

