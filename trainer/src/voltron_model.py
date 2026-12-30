"""Exact, low-memory LFM3 (Voltron 1.1 Mini) implementation for streaming calibration and GPU inference.

Matches Akahsizrr/voltron-1.1-mini (modeling_lfm3.py) numerically while supporting:
1. Layer-by-layer safetensors streaming (zero 16 GB RAM OOM; peak < 1.5 GB VRAM per layer).
2. Resident BF16 or 2-bit PackedTernary inference with KV + Conv cache on a 4 GB RTX 3050.
3. Exact SpinQuant R2 absorption and shared/per-linear orthogonal rotations (phi).
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


_ST_DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
}


class NoMmapSafetensorsReader:
    """Pure-Python seek+read safetensors reader that avoids Windows mmap OSError 1455 (small pagefile).

    Reads only the exact bytes of each requested tensor directly into a fresh bytearray buffer.
    """

    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "rb")
        header_len = struct.unpack("<Q", self._f.read(8))[0]
        self._header = json.loads(self._f.read(header_len).decode("utf-8"))
        self._data_start = 8 + header_len

    def __enter__(self) -> "NoMmapSafetensorsReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._f is not None and not self._f.closed:
            self._f.close()

    def keys(self) -> list[str]:
        return [k for k in self._header.keys() if k != "__metadata__"]

    def get_tensor(self, name: str) -> torch.Tensor:
        info = self._header[name]
        start, end = info["data_offsets"]
        nbytes = end - start
        dtype = _ST_DTYPE_MAP[info["dtype"]]
        shape = tuple(info["shape"])
        # Low-RAM chunked read: avoids allocating a second full-size bytearray.
        out = torch.empty(shape, dtype=dtype)
        flat = out.reshape(-1)
        elem_bytes = torch.empty((), dtype=dtype).element_size()
        total_elems = flat.numel()
        chunk_elems = max(1, (64 << 20) // elem_bytes)
        pos = self._data_start + start
        for off in range(0, total_elems, chunk_elems):
            n = min(chunk_elems, total_elems - off)
            buf = bytearray(n * elem_bytes)
            self._f.seek(pos + off * elem_bytes)
            nread = self._f.readinto(buf)
            if nread != n * elem_bytes:
                raise IOError(f"Short read for {name}: expected {nbytes}, got {off * elem_bytes + nread}")
            flat[off : off + n].copy_(torch.frombuffer(buf, dtype=torch.uint8).view(dtype).reshape(n))
        return out


def resolve_voltron_snapshot(override: Optional[str] = None) -> str:
    """Resolve Voltron 1.1 Mini snapshot directory portably (zero hardcoded user paths).

    Search order:
      1. Explicit `override` path or `VOLTRON_SNAP_DIR` environment variable
      2. Standard HuggingFace hub caches (`HF_HOME`, `~/.cache/huggingface/hub`, `~/hf_cache`)
         preferring a snapshot with both `config.json` and `model.safetensors`, then any snapshot
         with `config.json`
      3. Repository-local fallback `trainer/voltron_src` if `config.json` is present
    """
    candidates: list[str] = []
    for explicit in (override, os.environ.get("VOLTRON_SNAP_DIR")):
        if explicit:
            candidates.append(os.path.expanduser(explicit))

    hf_roots: list[str] = []
    if os.environ.get("HF_HUB_CACHE"):
        hf_roots.append(os.path.expanduser(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        hf_roots.append(os.path.join(os.path.expanduser(os.environ["HF_HOME"]), "hub"))
    hf_roots.append(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"))
    hf_roots.append(os.path.expanduser("~/hf_cache"))

    for root in hf_roots:
        snap_root = os.path.join(root, "models--Akahsizrr--voltron-1.1-mini", "snapshots")
        if os.path.isdir(snap_root):
            snaps = sorted(
                (os.path.join(snap_root, d) for d in os.listdir(snap_root)),
                key=lambda p: os.path.getmtime(p) if os.path.exists(p) else 0.0,
                reverse=True,
            )
            candidates.extend(snaps)

    local_src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "voltron_src"))
    candidates.append(local_src)

    # Pass 1: prefer full snapshot with model.safetensors + config.json
    for cand in candidates:
        if os.path.isfile(os.path.join(cand, "config.json")) and os.path.isfile(os.path.join(cand, "model.safetensors")):
            return cand
    # Pass 2: accept snapshot with config.json + tokenizer (works with --edge_cache)
    for cand in candidates:
        if os.path.isfile(os.path.join(cand, "config.json")):
            return cand
    return candidates[0] if candidates else local_src


VOLTRON_SNAP_DEFAULT = resolve_voltron_snapshot()


@dataclass
class Lfm3MinimalConfig:
    hidden_size: int = 2048
    intermediate_size: int = 7680
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    vocab_size: int = 128000
    norm_eps: float = 1e-5
    conv_L_cache: int = 7
    conv_bias: bool = False
    sliding_window: int = 256
    use_sandwich_norm: bool = True
    layer_types: tuple[str, ...] = ()
    rope_parameters: dict[str, dict[str, Any]] = None
    bos_token_id: int = 124894
    eos_token_id: int = 124900
    pad_token_id: int = 124893

    @classmethod
    def from_json(cls, path: str) -> "Lfm3MinimalConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_hidden_layers=d["num_hidden_layers"],
            num_attention_heads=d["num_attention_heads"],
            num_key_value_heads=d["num_key_value_heads"],
            head_dim=d["head_dim"],
            vocab_size=d["vocab_size"],
            norm_eps=d["norm_eps"],
            conv_L_cache=d["conv_L_cache"],
            conv_bias=d.get("conv_bias", False),
            sliding_window=d["sliding_window"],
            use_sandwich_norm=d.get("use_sandwich_norm", True),
            layer_types=tuple(d["layer_types"]),
            rope_parameters=d["rope_parameters"],
            bos_token_id=d["bos_token_id"],
            eos_token_id=d["eos_token_id"],
            pad_token_id=d["pad_token_id"],
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * xf.to(dtype)


def compute_rope_cos_sin(
    cfg: Lfm3MinimalConfig,
    layer_type: str,
    position_ids: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact LFM3 zero-tail partial RoPE."""
    rp = cfg.rope_parameters[layer_type]
    base = float(rp["rope_theta"])
    prf = float(rp.get("partial_rotary_factor", 1.0))
    dim = cfg.head_dim
    rope_angles = int(prf * dim) // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32, device=device) / dim))
    if dim // 2 > rope_angles:
        inv_freq = torch.cat([inv_freq, torch.zeros(dim // 2 - rope_angles, dtype=torch.float32, device=device)])
    freqs = position_ids.to(device=device, dtype=torch.float32)[..., None] * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cos_f = cos.unsqueeze(1).float()
    sin_f = sin.unsqueeze(1).float()
    qf = (q.float() * cos_f) + (rotate_half(q.float()) * sin_f)
    kf = (k.float() * cos_f) + (rotate_half(k.float()) * sin_f)
    return qf.to(q.dtype), kf.to(k.dtype)


def make_causal_attn_mask(q_len: int, kv_len: int, sliding_window: Optional[int], device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
    """Build additive attention mask [1, 1, q_len, kv_len] matching causal / sliding window rules."""
    if q_len == 1:
        if sliding_window is not None and kv_len > sliding_window:
            mask = torch.zeros(1, 1, 1, kv_len, device=device, dtype=dtype)
            mask[..., : kv_len - sliding_window] = torch.finfo(dtype).min
            return mask
        return None
    past_len = kv_len - q_len
    q_pos = torch.arange(past_len, kv_len, device=device)[:, None]
    k_pos = torch.arange(0, kv_len, device=device)[None, :]
    allowed = k_pos <= q_pos
    if sliding_window is not None:
        allowed = allowed & ((q_pos - k_pos) < sliding_window)
    mask = torch.zeros(1, 1, q_len, kv_len, device=device, dtype=dtype)
    mask.masked_fill_(~allowed[None, None, :, :], torch.finfo(dtype).min)
    return mask


class Lfm3AttentionBlock(nn.Module):
    def __init__(self, cfg: Lfm3MinimalConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.head_dim = cfg.head_dim
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.n_rep = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim ** -0.5
        self.sliding_window = cfg.sliding_window if cfg.layer_types[layer_idx] == "sliding_attention" else None

        self.q_proj: nn.Module = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj: nn.Module = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj: nn.Module = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj: nn.Module = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.gate_proj = nn.Linear(cfg.hidden_size, self.num_heads, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            if "k" in kv_cache:
                k = torch.cat([kv_cache["k"], k], dim=2)
                v = torch.cat([kv_cache["v"], v], dim=2)
            if self.sliding_window is not None and k.shape[2] > self.sliding_window:
                kv_cache["k"] = k[:, :, -self.sliding_window :, :].contiguous()
                kv_cache["v"] = v[:, :, -self.sliding_window :, :].contiguous()
            else:
                kv_cache["k"] = k
                kv_cache["v"] = v

        # Repeat KV heads for GQA
        if self.n_rep > 1:
            k_rep = k[:, :, None, :, :].expand(B, self.num_kv_heads, self.n_rep, k.shape[2], self.head_dim).reshape(B, self.num_heads, k.shape[2], self.head_dim)
            v_rep = v[:, :, None, :, :].expand(B, self.num_kv_heads, self.n_rep, v.shape[2], self.head_dim).reshape(B, self.num_heads, v.shape[2], self.head_dim)
        else:
            k_rep, v_rep = k, v

        kv_len = k_rep.shape[2]
        attn_mask = make_causal_attn_mask(T, kv_len, self.sliding_window, x.device, q.dtype)
        # Use PyTorch SDPA (fast and exact in fp32/bf16)
        attn_out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=self.scaling
        )
        attn_out = attn_out.transpose(1, 2).contiguous()  # [B, T, H, D]
        gate = torch.sigmoid(self.gate_proj(x)).unsqueeze(-1)  # [B, T, H, 1]
        attn_out = (attn_out * gate).reshape(B, T, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class Lfm3ShortConvBlock(nn.Module):
    def __init__(self, cfg: Lfm3MinimalConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.kernel_size = cfg.conv_L_cache
        self.in_proj: nn.Module = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=cfg.conv_bias)
        self.out_proj: nn.Module = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=cfg.conv_bias)
        self.conv = nn.Conv1d(
            cfg.hidden_size,
            cfg.hidden_size,
            kernel_size=self.kernel_size,
            groups=cfg.hidden_size,
            bias=cfg.conv_bias,
            padding=self.kernel_size - 1,
        )

    def forward(
        self,
        x: torch.Tensor,
        conv_cache: Optional[dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        BCx = self.in_proj(x).transpose(-1, -2)  # [B, 3D, T]
        b_gate, c_gate, x_val = BCx.chunk(3, dim=-2)
        bx = b_gate * x_val  # [B, D, T]

        if conv_cache is not None and "state" in conv_cache and T == 1:
            state = conv_cache["state"]  # [B, D, K-1]
            window = torch.cat([state, bx], dim=-1)  # [B, D, K]
            conv_cache["state"] = window[:, :, 1:].contiguous()
            w = self.conv.weight.squeeze(1).to(window.dtype)  # [D, K]
            conv_out = (window * w.unsqueeze(0)).sum(dim=-1, keepdim=True)
        else:
            if conv_cache is not None:
                # Save last K-1 steps (left-padded with zeros if T < K-1)
                need = self.kernel_size - 1
                if T >= need:
                    conv_cache["state"] = bx[:, :, -need:].contiguous()
                else:
                    pad = torch.zeros(B, D, need - T, device=bx.device, dtype=bx.dtype)
                    conv_cache["state"] = torch.cat([pad, bx], dim=-1).contiguous()
            conv_out = F.conv1d(
                bx.to(self.conv.weight.dtype),
                self.conv.weight,
                self.conv.bias,
                padding=self.kernel_size - 1,
                groups=D,
            )[:, :, :T].to(bx.dtype)

        y = (c_gate * conv_out).transpose(-1, -2).contiguous()
        return self.out_proj(y)


class Lfm3MLPBlock(nn.Module):
    def __init__(self, cfg: Lfm3MinimalConfig):
        super().__init__()
        self.w1: nn.Module = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.w3: nn.Module = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.w2: nn.Module = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Lfm3Layer(nn.Module):
    def __init__(self, cfg: Lfm3MinimalConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.layer_type = cfg.layer_types[layer_idx]
        self.is_attn = self.layer_type != "conv"
        if self.is_attn:
            self.self_attn = Lfm3AttentionBlock(cfg, layer_idx)
        else:
            self.conv = Lfm3ShortConvBlock(cfg, layer_idx)
        self.feed_forward = Lfm3MLPBlock(cfg)
        self.operator_norm = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.ffn_norm = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.use_sandwich_norm = cfg.use_sandwich_norm
        if self.use_sandwich_norm:
            self.post_operator_norm = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
            self.post_ffn_norm = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)

    def linear_submodules(self) -> list[tuple[str, nn.Module]]:
        """Return all quantizable 2D linear projections in this layer (excludes 16-row gate_proj and 7-tap conv)."""
        if self.is_attn:
            return [
                ("self_attn.q_proj", self.self_attn.q_proj),
                ("self_attn.k_proj", self.self_attn.k_proj),
                ("self_attn.v_proj", self.self_attn.v_proj),
                ("self_attn.o_proj", self.self_attn.o_proj),
                ("feed_forward.w1", self.feed_forward.w1),
                ("feed_forward.w3", self.feed_forward.w3),
                ("feed_forward.w2", self.feed_forward.w2),
            ]
        else:
            return [
                ("conv.in_proj", self.conv.in_proj),
                ("conv.out_proj", self.conv.out_proj),
                ("feed_forward.w1", self.feed_forward.w1),
                ("feed_forward.w3", self.feed_forward.w3),
                ("feed_forward.w2", self.feed_forward.w2),
            ]

    def set_submodule_by_name(self, name: str, module: nn.Module) -> None:
        parent_name, attr = name.split(".")
        setattr(getattr(self, parent_name), attr, module)

    def forward(
        self,
        h: torch.Tensor,
        rope_cache: Optional[dict[str, tuple[torch.Tensor, torch.Tensor]]] = None,
        layer_cache: Optional[dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        x_op = self.operator_norm(h)
        if self.is_attn:
            cos, sin = rope_cache[self.layer_type]
            op_out = self.self_attn(x_op, cos, sin, kv_cache=layer_cache)
        else:
            op_out = self.conv(x_op, conv_cache=layer_cache)
        if self.use_sandwich_norm:
            op_out = self.post_operator_norm(op_out)
        h = h + op_out

        ffn_out = self.feed_forward(self.ffn_norm(h))
        if self.use_sandwich_norm:
            ffn_out = self.post_ffn_norm(ffn_out)
        h = h + ffn_out
        return h


def load_layer_from_safetensors(
    sf_handle,
    cfg: Lfm3MinimalConfig,
    layer_idx: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> Lfm3Layer:
    """Load exactly one decoder layer from an open safetensors handle onto device."""
    layer = Lfm3Layer(cfg, layer_idx)
    prefix = f"model.layers.{layer_idx}."
    sd = {}
    for name, _ in layer.named_parameters():
        full_key = prefix + name
        sd[name] = sf_handle.get_tensor(full_key).to(device=device, dtype=dtype)
    layer.load_state_dict(sd, strict=True, assign=True)
    layer.eval()
    return layer


def load_embeddings_and_head(
    sf_handle,
    cfg: Lfm3MinimalConfig,
    device_embed: str = "cpu",
    device_head: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[nn.Embedding, RMSNorm, nn.Linear]:
    embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
    embed.weight = nn.Parameter(
        sf_handle.get_tensor("model.embed_tokens.weight").to(device=device_embed, dtype=dtype),
        requires_grad=False,
    )
    norm = RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
    norm.weight = nn.Parameter(
        sf_handle.get_tensor("model.embedding_norm.weight").to(device=device_head, dtype=dtype),
        requires_grad=False,
    )
    lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    lm_head.weight = nn.Parameter(
        sf_handle.get_tensor("lm_head.weight").to(device=device_head, dtype=dtype),
        requires_grad=False,
    )
    return embed, norm, lm_head


class ResidentVoltronModel(nn.Module):
    """Full 24-layer Voltron model kept resident for fast greedy generation & energy benchmarking.

    Supports keeping embed_tokens/lm_head on CPU (for BF16 on 4 GB VRAM) or lm_head on GPU
    (for 2-bit packed ternary where all 24 layers fit in ~450 MB VRAM!).
    """

    def __init__(
        self,
        cfg: Lfm3MinimalConfig,
        embed: nn.Embedding,
        layers: nn.ModuleList,
        norm: RMSNorm,
        lm_head: nn.Linear,
        layer_device: torch.device,
        head_device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.cfg = cfg
        self.embed = embed
        self.layers = layers
        self.norm = norm
        self.lm_head = lm_head
        self.layer_device = layer_device
        self.head_device = head_device
        self.dtype = dtype

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor, caches: Optional[list[dict]] = None, past_len: int = 0) -> torch.Tensor:
        B, T = input_ids.shape
        h = self.embed(input_ids.to(self.embed.weight.device)).to(device=self.layer_device, dtype=self.dtype)
        pos_ids = torch.arange(past_len, past_len + T, device=self.layer_device).unsqueeze(0).expand(B, T)
        rope_cache = {
            lt: compute_rope_cos_sin(self.cfg, lt, pos_ids, self.layer_device, self.dtype)
            for lt in ("full_attention", "sliding_attention")
        }
        for i, layer in enumerate(self.layers):
            c = caches[i] if caches is not None else None
            h = layer(h, rope_cache=rope_cache, layer_cache=c)
        h_head = h.to(device=self.head_device, dtype=self.dtype)
        h_head = self.norm(h_head)
        logits = self.lm_head(h_head)
        return logits

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        eos_token_ids: Optional[set[int]] = None,
    ) -> tuple[list[int], int]:
        if eos_token_ids is None:
            eos_token_ids = {self.cfg.eos_token_id}
        caches: list[dict[str, torch.Tensor]] = [{} for _ in range(self.cfg.num_hidden_layers)]
        # Prefill
        logits = self.forward_logits(input_ids, caches=caches, past_len=0)
        next_tok = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        generated = [next_tok]
        past_len = input_ids.shape[1]
        for _ in range(max_new_tokens - 1):
            if next_tok in eos_token_ids:
                break
            step_ids = torch.tensor([[next_tok]], dtype=torch.long)
            logits = self.forward_logits(step_ids, caches=caches, past_len=past_len)
            next_tok = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            generated.append(next_tok)
            past_len += 1
        return generated, len(generated)
