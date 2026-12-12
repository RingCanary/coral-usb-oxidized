#!/usr/bin/env -S uv run --no-project --with numpy --with tokenizers python
"""Run unsloth/gemma-3-270m-it on Raspberry Pi 5 Coral USB via pure-rusb coral_worker.

Offloads transformer linear projections (fused [Q;K;V], O, gate, up, down) to
Coral's bundled dense_2048 template with zero edgetpu_compiler and zero tiling,
while keeping RMSNorm, QK-norm, RoPE, GQA attention, KV-cache, GeGLU, and the
262k-vocab tied LM head on the host CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Self

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coral_client import CoralClient

TEMPLATE_DIM = 2048
CORAL_DIV = 127.0


class SafeTensorReader:
    """Zero-dependency safetensors reader with native BF16/F16/F32 decoding."""

    def __init__(self, path: Path) -> None:
        self._file = path.open("rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        header_len = struct.unpack("<Q", self._mm[:8])[0]
        self._header = json.loads(self._mm[8 : 8 + header_len].decode("utf-8"))
        self._data_offset = 8 + header_len

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._mm.close()
        self._file.close()

    def get_f32(self, name: str) -> np.ndarray:
        meta = self._header[name]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        buf = memoryview(self._mm)[self._data_offset + start : self._data_offset + end]
        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype="<u2")
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(buf, dtype="<f2").astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
        raise ValueError(f"unsupported tensor dtype {dtype} for {name}")


def _load_tensor_f32(sf: SafeTensorReader, name: str) -> np.ndarray:
    return sf.get_f32(name)


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    # Gemma-3 uses (1.0 + weight) scaling
    var = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(var + eps)) * (1.0 + weight)


def _gelu_pytorch_tanh(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x * x * x))))


def _apply_rope(x: np.ndarray, positions: np.ndarray, base_freq: float) -> np.ndarray:
    # x: (S, n_heads, head_dim)
    head_dim = x.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (
        base_freq ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
    )
    angles = positions[:, None].astype(np.float32) * inv_freq[None, :]  # (S, half)
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def _softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _quantize_weight_2048(w: np.ndarray, qmax_w: int) -> tuple[bytes, np.ndarray]:
    """Per-output-channel symmetric quantization padded to 2048x2048 offset-binary u8."""
    out_dim, in_dim = w.shape
    assert out_dim <= TEMPLATE_DIM and in_dim <= TEMPLATE_DIM
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / float(qmax_w), 1.0).astype(np.float32)
    w_q = np.clip(np.rint(w / scales[:, None]), -qmax_w, qmax_w).astype(np.int8)

    padded = np.full((TEMPLATE_DIM, TEMPLATE_DIM), 128, dtype=np.uint8)
    padded[:out_dim, :in_dim] = (w_q.astype(np.int16) + 128).astype(np.uint8)
    return padded.tobytes(), scales


def _quantize_act_2048(
    x: np.ndarray, qmax_x: int, clip_percentile: float = 100.0
) -> tuple[bytes, np.ndarray]:
    """Per-token symmetric quantization padded to S x 2048 offset-binary u8."""
    seq_len, in_dim = x.shape
    assert in_dim <= TEMPLATE_DIM
    abs_x = np.abs(x)
    if clip_percentile < 100.0:
        max_abs = np.percentile(abs_x, clip_percentile, axis=1)
    else:
        max_abs = np.max(abs_x, axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / float(qmax_x), 1.0).astype(np.float32)
    x_q = np.clip(np.rint(x / scales[:, None]), -qmax_x, qmax_x).astype(np.int8)

    padded = np.full((seq_len, TEMPLATE_DIM), 128, dtype=np.uint8)
    padded[:, :in_dim] = (x_q.astype(np.int16) + 128).astype(np.uint8)
    return padded.tobytes(), scales


class CoralLinearStage:
    """One linear projection backed by Pi 5 coral_worker's dense_2048 template."""

    def __init__(
        self,
        name: str,
        weight_f32: np.ndarray,
        qmax_w: int,
        qmax_x: int,
        act_clip_percentile: float = 100.0,
    ) -> None:
        self.name = name
        self.out_dim, self.in_dim = weight_f32.shape
        self.qmax_w = qmax_w
        self.qmax_x = qmax_x
        self.act_clip_percentile = act_clip_percentile
        self.wire_w, self.w_scales = _quantize_weight_2048(weight_f32, qmax_w)
        # Keep unpadded int8 view only for --sim-coral exact simulation
        w_u8 = np.frombuffer(self.wire_w, dtype=np.uint8).reshape(
            TEMPLATE_DIM, TEMPLATE_DIM
        )
        self._sim_w_i32 = w_u8[: self.out_dim, : self.in_dim].astype(np.int32) - 128
        self.uploaded = False
        self.tpu_us = 0
        self.load_us = 0
        self.calls = 0
        self.rows = 0
        self.sat_count = 0
        self.total_elems = 0

    def forward(self, coral: CoralClient | str, x: np.ndarray) -> np.ndarray:
        seq_len = x.shape[0]
        x_wire, x_scales = _quantize_act_2048(x, self.qmax_x, self.act_clip_percentile)

        if coral == "sim":
            t0 = time.monotonic()
            x_u8 = np.frombuffer(x_wire, dtype=np.uint8).reshape(seq_len, TEMPLATE_DIM)
            x_i32 = x_u8[:, : self.in_dim].astype(np.int32) - 128
            acc = x_i32 @ self._sim_w_i32.T
            y_i16 = np.rint(acc / CORAL_DIV).clip(-128, 127).astype(np.int16)
            self.tpu_us += int((time.monotonic() - t0) * 1e6)
            self.calls += 1
            self.rows += seq_len
            self.sat_count += int(np.sum((y_i16 <= -127) | (y_i16 >= 127)))
            self.total_elems += int(y_i16.size)
            return (
                y_i16.astype(np.float32)
                * CORAL_DIV
                * x_scales[:, None]
                * self.w_scales[None, :]
            )

        assert isinstance(coral, CoralClient)
        if not self.uploaded:
            ld = coral.load_dense_weights(
                self.name,
                self.wire_w,
                template="dense_2048",
                rows=TEMPLATE_DIM,
                cols=TEMPLATE_DIM,
            )
            self.load_us += int(ld["elapsed_us"])
            self.uploaded = True
            self.wire_w = b""
            self._sim_w_i32 = np.empty((0, 0), dtype=np.int32)

        hdr, y_raw = coral.invoke(self.name, x_wire, count=seq_len)
        self.tpu_us += int(hdr["elapsed_us"])
        self.calls += 1
        self.rows += seq_len

        y_u8 = np.frombuffer(y_raw, dtype=np.uint8).reshape(seq_len, TEMPLATE_DIM)
        y_i16 = y_u8[:, : self.out_dim].astype(np.int16) - 128
        self.sat_count += int(np.sum((y_i16 <= -127) | (y_i16 >= 127)))
        self.total_elems += int(y_i16.size)
        return (
            y_i16.astype(np.float32)
            * CORAL_DIV
            * x_scales[:, None]
            * self.w_scales[None, :]
        )


class Gemma3Layer:
    def __init__(
        self,
        layer_idx: int,
        sf: Any,
        cfg: dict[str, Any],
        qmax_x: int,
        prepare_coral: bool,
        act_clip_percentile: float = 100.0,
    ) -> None:
        p = f"model.layers.{layer_idx}"
        self.idx = layer_idx
        self.is_full = cfg["layer_types"][layer_idx] == "full_attention"
        self.rope_base = float(
            cfg["rope_theta"] if self.is_full else cfg["rope_local_base_freq"]
        )
        self.sliding_window = int(cfg["sliding_window"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.attn_scale = 1.0 / math.sqrt(float(cfg["query_pre_attn_scalar"]))
        self.eps = float(cfg["rms_norm_eps"])

        self.in_norm = _load_tensor_f32(sf, f"{p}.input_layernorm.weight")
        self.post_attn_norm = _load_tensor_f32(
            sf, f"{p}.post_attention_layernorm.weight"
        )
        self.pre_ffn_norm = _load_tensor_f32(
            sf, f"{p}.pre_feedforward_layernorm.weight"
        )
        self.post_ffn_norm = _load_tensor_f32(
            sf, f"{p}.post_feedforward_layernorm.weight"
        )
        self.q_norm = _load_tensor_f32(sf, f"{p}.self_attn.q_norm.weight")
        self.k_norm = _load_tensor_f32(sf, f"{p}.self_attn.k_norm.weight")

        wq = _load_tensor_f32(sf, f"{p}.self_attn.q_proj.weight")  # (1024, 640)
        wk = _load_tensor_f32(sf, f"{p}.self_attn.k_proj.weight")  # (256, 640)
        wv = _load_tensor_f32(sf, f"{p}.self_attn.v_proj.weight")  # (256, 640)
        self.q_dim = wq.shape[0]
        self.kv_dim = wk.shape[0]
        self.w_qkv = np.concatenate([wq, wk, wv], axis=0)  # (1536, 640)
        self.w_o = _load_tensor_f32(sf, f"{p}.self_attn.o_proj.weight")  # (640, 1024)
        self.w_gate = _load_tensor_f32(sf, f"{p}.mlp.gate_proj.weight")  # (2048, 640)
        self.w_up = _load_tensor_f32(sf, f"{p}.mlp.up_proj.weight")  # (2048, 640)
        self.w_down = _load_tensor_f32(sf, f"{p}.mlp.down_proj.weight")  # (640, 2048)

        self.coral_stages: dict[str, CoralLinearStage] = {}
        if prepare_coral:
            # Tune qmax_w per input width to maximize precision while avoiding int8 saturation
            self.coral_stages["qkv"] = CoralLinearStage(
                f"L{layer_idx:02d}_qkv",
                self.w_qkv,
                qmax_w=48,
                qmax_x=qmax_x,
                act_clip_percentile=act_clip_percentile,
            )
            self.coral_stages["o"] = CoralLinearStage(
                f"L{layer_idx:02d}_o",
                self.w_o,
                qmax_w=40,
                qmax_x=qmax_x,
                act_clip_percentile=act_clip_percentile,
            )
            self.coral_stages["gate"] = CoralLinearStage(
                f"L{layer_idx:02d}_gate",
                self.w_gate,
                qmax_w=48,
                qmax_x=qmax_x,
                act_clip_percentile=act_clip_percentile,
            )
            self.coral_stages["up"] = CoralLinearStage(
                f"L{layer_idx:02d}_up",
                self.w_up,
                qmax_w=48,
                qmax_x=qmax_x,
                act_clip_percentile=act_clip_percentile,
            )
            self.coral_stages["down"] = CoralLinearStage(
                f"L{layer_idx:02d}_down",
                self.w_down,
                qmax_w=32,
                qmax_x=qmax_x,
                act_clip_percentile=act_clip_percentile,
            )

    def _linear(
        self, name: str, x: np.ndarray, coral: CoralClient | str | None
    ) -> np.ndarray:
        if coral is not None and name in self.coral_stages:
            return self.coral_stages[name].forward(coral, x)
        w = getattr(self, f"w_{name}")
        return x @ w.T

    def forward(
        self,
        x: np.ndarray,
        positions: np.ndarray,
        kv_cache: dict[int, tuple[np.ndarray, np.ndarray]],
        coral: CoralClient | None,
    ) -> np.ndarray:
        seq_len = x.shape[0]
        h = _rms_norm(x, self.in_norm, self.eps)
        qkv = self._linear("qkv", h, coral)
        q = qkv[:, : self.q_dim].reshape(seq_len, self.n_heads, self.head_dim)
        k = qkv[:, self.q_dim : self.q_dim + self.kv_dim].reshape(
            seq_len, self.n_kv, self.head_dim
        )
        v = qkv[:, self.q_dim + self.kv_dim :].reshape(
            seq_len, self.n_kv, self.head_dim
        )

        q = _rms_norm(q, self.q_norm, self.eps)
        k = _rms_norm(k, self.k_norm, self.eps)
        q = _apply_rope(q, positions, self.rope_base)
        k = _apply_rope(k, positions, self.rope_base)

        if self.idx in kv_cache:
            k_prev, v_prev = kv_cache[self.idx]
            k_all = np.concatenate([k_prev, k], axis=0)
            v_all = np.concatenate([v_prev, v], axis=0)
        else:
            k_all, v_all = k, v
        kv_cache[self.idx] = (k_all, v_all)

        total_len = k_all.shape[0]
        # Repeat KV heads for GQA (4 Q heads share 1 KV head)
        rep = self.n_heads // self.n_kv
        k_rep = np.repeat(k_all, rep, axis=1)  # (T, n_heads, D)
        v_rep = np.repeat(v_all, rep, axis=1)

        # Attention scores: (n_heads, S, T)
        q_t = np.transpose(q, (1, 0, 2))
        k_t = np.transpose(k_rep, (1, 2, 0))
        scores = (q_t @ k_t) * self.attn_scale

        # Causal + optional sliding-window mask
        k_pos = np.arange(total_len, dtype=np.int32)[None, :]
        q_pos = positions[:, None]
        mask = k_pos > q_pos
        if not self.is_full:
            mask |= (q_pos - k_pos) >= self.sliding_window
        scores = np.where(mask[None, :, :], -1e9, scores)

        probs = _softmax(scores)
        v_t = np.transpose(v_rep, (1, 0, 2))
        attn_out = np.transpose(probs @ v_t, (1, 0, 2)).reshape(seq_len, self.q_dim)

        o = self._linear("o", attn_out, coral)
        x = x + _rms_norm(o, self.post_attn_norm, self.eps)

        h2 = _rms_norm(x, self.pre_ffn_norm, self.eps)
        gate = self._linear("gate", h2, coral)
        up = self._linear("up", h2, coral)
        ffn = self._linear("down", _gelu_pytorch_tanh(gate) * up, coral)
        return x + _rms_norm(ffn, self.post_ffn_norm, self.eps)


class Gemma3Model:
    def __init__(
        self,
        model_dir: Path,
        max_layers: int,
        coral_layers: int,
        qmax_x: int,
        act_clip_percentile: float = 100.0,
    ) -> None:
        self.cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.hidden_size = int(self.cfg["hidden_size"])
        self.embed_scale = math.sqrt(float(self.hidden_size))
        self.eps = float(self.cfg["rms_norm_eps"])
        self.eos_ids = {1, 106}  # <eos>, <end_of_turn>

        n_layers = min(max_layers, int(self.cfg["num_hidden_layers"]))
        with SafeTensorReader(model_dir / "model.safetensors") as sf:
            self.embed = _load_tensor_f32(
                sf, "model.embed_tokens.weight"
            )  # (262144, 640)
            self.final_norm = _load_tensor_f32(sf, "model.norm.weight")
            self.layers = [
                Gemma3Layer(
                    i,
                    sf,
                    self.cfg,
                    qmax_x=qmax_x,
                    prepare_coral=(i < coral_layers),
                    act_clip_percentile=act_clip_percentile,
                )
                for i in range(n_layers)
            ]

    def forward_tokens(
        self,
        token_ids: list[int],
        start_pos: int,
        kv_cache: dict[int, tuple[np.ndarray, np.ndarray]],
        coral: CoralClient | None,
        collect_layers: bool = False,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        ids = np.asarray(token_ids, dtype=np.int64)
        x = self.embed[ids] * self.embed_scale  # (S, 640)
        positions = np.arange(start_pos, start_pos + len(token_ids), dtype=np.int32)
        layer_outs: list[np.ndarray] = []
        for layer in self.layers:
            x = layer.forward(x, positions, kv_cache, coral)
            if collect_layers:
                layer_outs.append(x[-1].copy())
        h_last = _rms_norm(x[-1:], self.final_norm, self.eps)[0]
        logits = self.embed @ h_last  # (262144,) on host CPU
        return logits, layer_outs

    def coral_stats(self) -> dict[str, Any]:
        stages = [s for layer in self.layers for s in layer.coral_stages.values()]
        total_tpu_us = sum(s.tpu_us for s in stages)
        total_load_us = sum(s.load_us for s in stages)
        total_rows = sum(s.rows for s in stages)
        sat = sum(s.sat_count for s in stages)
        elems = sum(s.total_elems for s in stages)
        return {
            "stages": len(stages),
            "load_ms_total": round(total_load_us / 1000.0, 2),
            "tpu_ms_total": round(total_tpu_us / 1000.0, 2),
            "total_rows": total_rows,
            "tpu_ms_per_row": round(total_tpu_us / max(1, total_rows) / 1000.0, 3),
            "saturation_pct": round(100.0 * sat / max(1, elems), 4),
        }


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _format_chat_prompt(prompt: str) -> str:
    return f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"


def _connect(args: argparse.Namespace) -> CoralClient:
    if args.tcp:
        host, _, port_s = args.tcp.partition(":")
        return CoralClient.tcp(host, int(port_s) if port_s else 8787)
    return CoralClient.ssh(args.pi_host)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, default=Path("/tmp/opencode/gemma-3-270m-it")
    )
    parser.add_argument(
        "--prompt",
        default="What is the capital of France? Answer in one short sentence.",
    )
    parser.add_argument("--max-layers", type=int, default=18)
    parser.add_argument(
        "--coral-layers",
        type=int,
        default=18,
        help="Number of initial layers offloaded to Coral (remaining run on CPU)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--qmax-x", type=int, default=64)
    parser.add_argument("--act-clip-percentile", type=float, default=100.0)
    parser.add_argument("--pi-host", default=os.environ.get("PI_HOST", "dsh-pi"))
    parser.add_argument("--tcp", help="Connect to TCP coral-worker HOST:PORT")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--prefill-bench", action="store_true")
    parser.add_argument(
        "--sim-coral",
        action="store_true",
        help="Simulate exact Coral dense_2048 integer math locally (no USB required)",
    )
    args = parser.parse_args()

    t_load0 = time.monotonic()
    model = Gemma3Model(
        args.model_dir,
        max_layers=args.max_layers,
        coral_layers=min(args.coral_layers, args.max_layers),
        qmax_x=args.qmax_x,
        act_clip_percentile=args.act_clip_percentile,
    )
    t_load = time.monotonic() - t_load0

    formatted = _format_chat_prompt(args.prompt)
    prompt_ids = model.tokenizer.encode(formatted).ids
    print(
        f"Loaded Gemma-3-270M ({len(model.layers)} layers) in {t_load:.2f}s | "
        f"prompt tokens={len(prompt_ids)}"
    )

    # 1) CPU fp32 reference prefill + decode
    cpu_kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    t0 = time.monotonic()
    cpu_logits, cpu_layers = model.forward_tokens(
        prompt_ids, 0, cpu_kv, coral=None, collect_layers=True
    )
    cpu_prefill_ms = (time.monotonic() - t0) * 1000.0
    cpu_top5 = np.argsort(cpu_logits)[-5:][::-1].tolist()

    cpu_gen: list[int] = [cpu_top5[0]]
    t0 = time.monotonic()
    pos = len(prompt_ids)
    for _ in range(args.max_new_tokens - 1):
        if cpu_gen[-1] in model.eos_ids:
            break
        nxt_logits, _ = model.forward_tokens([cpu_gen[-1]], pos, cpu_kv, coral=None)
        pos += 1
        cpu_gen.append(int(np.argmax(nxt_logits)))
    cpu_decode_ms = (time.monotonic() - t0) * 1000.0
    cpu_text = model.tokenizer.decode(cpu_gen)

    # 2) Pi 5 Coral pure-rusb (or bit-exact --sim-coral) prefill + decode
    if args.sim_coral:
        coral_kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        t0 = time.monotonic()
        coral_logits, coral_layers = model.forward_tokens(
            prompt_ids, 0, coral_kv, coral="sim", collect_layers=True
        )
        coral_prefill_wall_ms = (time.monotonic() - t0) * 1000.0
        prefill_stats = model.coral_stats()
        coral_top5 = np.argsort(coral_logits)[-5:][::-1].tolist()
        layer_cos = [
            round(_cosine(a, b), 5)
            for a, b in zip(cpu_layers, coral_layers, strict=True)
        ]
        logit_corr = float(np.corrcoef(cpu_logits, coral_logits)[0, 1])
        coral_gen: list[int] = [coral_top5[0]]
        t_dec0 = time.monotonic()
        pos = len(prompt_ids)
        decode_steps = 0
        for step in range(1, args.max_new_tokens):
            if coral_gen[-1] in model.eos_ids:
                break
            nxt_logits, _ = model.forward_tokens(
                [coral_gen[-1]], pos, coral_kv, coral="sim"
            )
            pos += 1
            decode_steps = step
            coral_gen.append(int(np.argmax(nxt_logits)))
        coral_decode_wall_ms = (time.monotonic() - t_dec0) * 1000.0
        coral_text = model.tokenizer.decode(coral_gen)
        prefill_sweep = []
        final_stats = model.coral_stats()
        worker_status = {"mode": "sim-coral", "recoveries": 0}
    else:
        with _connect(args) as coral:
            coral.ping()
            coral_kv = {}
            t0 = time.monotonic()
            coral_logits, coral_layers = model.forward_tokens(
                prompt_ids, 0, coral_kv, coral=coral, collect_layers=True
            )
            coral_prefill_wall_ms = (time.monotonic() - t0) * 1000.0
            prefill_stats = model.coral_stats()

            coral_top5 = np.argsort(coral_logits)[-5:][::-1].tolist()
            layer_cos = [
                round(_cosine(a, b), 5)
                for a, b in zip(cpu_layers, coral_layers, strict=True)
            ]
            logit_corr = float(np.corrcoef(cpu_logits, coral_logits)[0, 1])

            # Warm decode (all layer weights already cached in Pi 5 RAM!)
            coral_gen = [coral_top5[0]]
            t_dec0 = time.monotonic()
            pos = len(prompt_ids)
            decode_steps = 0
            for step in range(1, args.max_new_tokens):
                if coral_gen[-1] in model.eos_ids:
                    break
                nxt_logits, _ = model.forward_tokens(
                    [coral_gen[-1]], pos, coral_kv, coral=coral
                )
                pos += 1
                decode_steps = step
                coral_gen.append(int(np.argmax(nxt_logits)))
            coral_decode_wall_ms = (time.monotonic() - t_dec0) * 1000.0
            coral_text = model.tokenizer.decode(coral_gen)

            prefill_sweep = []
            if args.prefill_bench:
                for seq_len in (1, 16, 64, 128):
                    ids_s = (prompt_ids * ((seq_len // len(prompt_ids)) + 1))[:seq_len]
                    kv_s: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                    t_s = time.monotonic()
                    model.forward_tokens(ids_s, 0, kv_s, coral=coral)
                    ms = (time.monotonic() - t_s) * 1000.0
                    prefill_sweep.append(
                        {
                            "seq_len": seq_len,
                            "wall_ms": round(ms, 1),
                            "tok_per_s": round(seq_len / (ms / 1000.0), 2),
                        }
                    )

            final_stats = model.coral_stats()
            worker_status = coral.status()

    report = {
        "model": str(args.model_dir),
        "layers": len(model.layers),
        "prompt": args.prompt,
        "prompt_tokens": len(prompt_ids),
        "parity": {
            "layer_cosine_sim": layer_cos,
            "final_layer_cosine": layer_cos[-1],
            "logit_pearson_corr": round(logit_corr, 5),
            "cpu_top5": [
                {
                    "id": i,
                    "tok": model.tokenizer.decode([i]),
                    "logit": round(float(cpu_logits[i]), 3),
                }
                for i in cpu_top5
            ],
            "coral_top5": [
                {
                    "id": i,
                    "tok": model.tokenizer.decode([i]),
                    "logit": round(float(coral_logits[i]), 3),
                }
                for i in coral_top5
            ],
            "top1_match": cpu_top5[0] == coral_top5[0],
            "coral_top1_in_cpu_top5": coral_top5[0] in cpu_top5,
        },
        "generation": {
            "cpu_text": cpu_text,
            "coral_text": coral_text,
            "cpu_tokens": cpu_gen,
            "coral_tokens": coral_gen,
        },
        "timing": {
            "cpu_prefill_ms": round(cpu_prefill_ms, 1),
            "cpu_decode_ms_per_tok": round(cpu_decode_ms / max(1, len(cpu_gen) - 1), 1),
            "coral_prefill_cold_wall_ms": round(coral_prefill_wall_ms, 1),
            "coral_decode_warm_wall_ms_per_tok": round(
                coral_decode_wall_ms / max(1, decode_steps), 1
            ),
            "coral_prefill_stats": prefill_stats,
            "coral_total_stats": final_stats,
            "prefill_sweep": prefill_sweep,
        },
        "worker_status": worker_status,
    }

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== GEMMA-3-270M: CPU FP32 vs PI 5 CORAL PURE-RUSB ===")
    print(
        f"Layer cosine sim (L0..L{len(layer_cos) - 1}): min={min(layer_cos):.4f}, final={layer_cos[-1]:.4f}"
    )
    print(
        f"Logit correlation:  {logit_corr:.5f} | top1_match={report['parity']['top1_match']} | coral_top1_in_cpu_top5={report['parity']['coral_top1_in_cpu_top5']}"
    )
    print(
        f"Saturation rate:    {final_stats['saturation_pct']:.4f}% | TPU avg={final_stats['tpu_ms_per_row']:.3f} ms/row"
    )
    print(f"CPU   output:       {cpu_text!r}")
    print(f"Coral output:       {coral_text!r}")
    mode_desc = (
        "sim-coral local"
        if args.sim_coral
        else f"Pi 5 Coral ({args.tcp or args.pi_host})"
    )
    print(
        f"Warm decode:        {report['timing']['coral_decode_warm_wall_ms_per_tok']:.1f} ms/token "
        f"({mode_desc}, {min(args.coral_layers, len(model.layers))}/{len(model.layers)} Coral layers, "
        f"recoveries={worker_status['recoveries']})"
    )
    if prefill_sweep:
        print("Warm prefill sweep:", prefill_sweep)


if __name__ == "__main__":
    main()
