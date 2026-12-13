#!/usr/bin/env -S uv run --no-project --with numpy --with tokenizers python
"""Rerank passages with LiquidAI/LFM2.5-ColBERT-350M on Raspberry Pi 5 Coral USB.

Compares a CPU fp32 reference against the Pi 5 ``coral_worker`` for the
bidirectional LFM2.5 backbone (10 short-conv + 6 full-attention layers) and its
128-d ColBERT token projection:

- ``dense_2048``: fused ``[Q;K;V]`` (2048x1024, exact), attention ``out_proj``
  (1024x1024), short-conv ``out_proj`` (1024x1024) and short-conv ``in_proj``
  as two row tiles (2048x1024 + 1024x1024).
- ``dense_2304``: SwiGLU MLP as an exact two-tile split per matrix: ``w1`` and
  ``w3`` as two [2304, 1024] tiles each, ``w2`` as two [1024, 2304] tiles
  summed on the host.

Zero ``edgetpu_compiler``, zero USB resets. RMSNorm, QK-norm, RoPE, the
non-causal depthwise conv, bidirectional attention, the 128-d projection and
MaxSim run on the host.

All 3 queries and 12 passages are packed on one token axis, so every Coral
stage is streamed to the device once per pass for all 15 texts; only the conv
and attention are unpacked per text.

Text conventions follow the checkpoint's ``config_sentence_transformers.json``
(PyLate): no prompt, queries right-padded to 32 tokens with expansion tokens
that are scored in MaxSim but never attended to, passages truncated to 512
tokens with punctuation tokens encoded but skipped by MaxSim. The ``[Q]`` and
``[D]`` marker tokens are absent from the checkpoint vocabulary, so they are
not used.

Quantization defaults are tuned for this backbone: the device requantizes
every dot product with a fixed ``/127`` into int8, so ``qmax_w * qmax_x`` must
stay near 1280 or the largest outputs clip. The Gemma-style ``--qmax-w 48``
clips about 4% of outputs here (8.5% in the conv ``in_proj``) and flattens the
score spread; 20 keeps saturation near 0.04%.
"""

from __future__ import annotations

import argparse
import json
import os
import string
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from statistics import fmean
from typing import Any, Literal

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coral_client import CoralClient
from coral_gemma3_270m import SafeTensorReader, _apply_rope, _connect, _softmax
from decision_bench_cases import (
    RERANK_TASKS,
    ndcg_at_k,
    pearson_corr,
    spearman_corr,
    top1_rank_match,
)

DIM_2048 = 2048
DIM_2304 = 2304
CORAL_DIV = 127.0
QUERY_LEN = 32  # query_length: queries are padded to this many tokens
DOC_LEN = 512  # document_length
NDCG_K = 3
MAX_ROWS = 128  # rows per invoke RPC; largest batch proven on the device
NEG_INF = -1e9  # additive key-mask value of the HF eager/sdpa path

Backend = CoralClient | Literal["sim"] | None
Offloaded = CoralClient | Literal["sim"]


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    # Standard LFM2 RMSNorm: x * rsqrt(mean(x^2) + eps) * w (no 1 + w as in Gemma)
    var = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(var + eps)) * weight


def _silu(z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):  # exp(-z) -> inf for z < -88 gives -0.0
        return z / (1.0 + np.exp(-z))


def _quantize_weight(w: np.ndarray, dim: int, qmax_w: int) -> tuple[bytes, np.ndarray]:
    """Per-output-channel symmetric quantization padded to dim x dim offset-binary u8."""
    out_dim, in_dim = w.shape
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / float(qmax_w), 1.0).astype(np.float32)
    w_q = np.clip(np.rint(w / scales[:, None]), -qmax_w, qmax_w).astype(np.int8)

    padded = np.full((dim, dim), 128, dtype=np.uint8)
    padded[:out_dim, :in_dim] = (w_q.astype(np.int16) + 128).astype(np.uint8)
    return padded.tobytes(), scales


def _quantize_act(x: np.ndarray, dim: int, qmax_x: int) -> tuple[bytes, np.ndarray]:
    """Per-token symmetric quantization padded to S x dim offset-binary u8."""
    seq_len, in_dim = x.shape
    max_abs = np.max(np.abs(x), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / float(qmax_x), 1.0).astype(np.float32)
    x_q = np.clip(np.rint(x / scales[:, None]), -qmax_x, qmax_x).astype(np.int8)

    padded = np.full((seq_len, dim), 128, dtype=np.uint8)
    padded[:, :in_dim] = (x_q.astype(np.int16) + 128).astype(np.uint8)
    return padded.tobytes(), scales


class CoralDenseStage:
    """One linear projection backed by a Pi 5 coral_worker dense template.

    The device returns clip(rint((x_q @ w_q.T) / 127), -128, 127) per element
    as offset-binary u8; ``--sim-coral`` evaluates exactly that integer math.
    """

    def __init__(
        self,
        name: str,
        kind: str,
        weight_f32: np.ndarray,
        *,
        dim: int,
        qmax_w: int,
        qmax_x: int,
    ) -> None:
        self.out_dim, self.in_dim = weight_f32.shape
        if self.out_dim > dim or self.in_dim > dim:
            raise ValueError(f"{name}: {weight_f32.shape} does not fit dense_{dim}")
        self.name = name
        self.kind = kind
        self.dim = dim
        self.template = f"dense_{dim}"
        self.qmax_x = qmax_x
        self.wire_w, self.w_scales = _quantize_weight(weight_f32, dim, qmax_w)
        self.uploaded = False
        self.load_us = 0
        self.tpu_us = 0
        self.rpc_us = 0
        self.calls = 0  # stage evaluations
        self.invokes = 0  # invoke RPCs
        self.rows = 0
        self.sat_count = 0
        self.total_elems = 0

    def _account(self, y_i16: np.ndarray, seq_len: int) -> np.ndarray:
        self.calls += 1
        self.rows += seq_len
        self.sat_count += int(np.count_nonzero((y_i16 <= -127) | (y_i16 >= 127)))
        self.total_elems += int(y_i16.size)
        return y_i16

    def forward(self, coral: Offloaded, x: np.ndarray) -> np.ndarray:
        seq_len = x.shape[0]
        x_wire, x_scales = _quantize_act(x, self.dim, self.qmax_x)

        if coral == "sim":
            t0 = time.perf_counter()
            x_u8 = np.frombuffer(x_wire, dtype=np.uint8).reshape(seq_len, self.dim)
            w_u8 = np.frombuffer(self.wire_w, dtype=np.uint8).reshape(
                self.dim, self.dim
            )
            x_i = x_u8[:, : self.in_dim].astype(np.float64) - 128.0
            w_i = w_u8[: self.out_dim, : self.in_dim].astype(np.float64) - 128.0
            # Every partial sum is an integer far below 2**53, so float64 BLAS
            # matmul is bit-exact (and ~40x faster than numpy's int32 matmul).
            acc = x_i @ w_i.T
            y_i16 = self._account(
                np.rint(acc / CORAL_DIV).clip(-128, 127).astype(np.int16), seq_len
            )
            self.tpu_us += int((time.perf_counter() - t0) * 1e6)
            return (
                y_i16.astype(np.float32)
                * CORAL_DIV
                * x_scales[:, None]
                * self.w_scales[None, :]
            )

        assert isinstance(coral, CoralClient)
        t0 = time.perf_counter()
        if not self.uploaded:
            ld = coral.load_dense_weights(
                self.name,
                self.wire_w,
                template=self.template,
                rows=self.dim,
                cols=self.dim,
            )
            self.load_us += int(ld["elapsed_us"])
            self.uploaded = True
            self.wire_w = b""  # weights now live in Pi 5 RAM

        # Chunks stay within the row counts exercised on the device. The model
        # stays resident between chunks, so this costs no extra weight stream.
        y_raw = bytearray()
        for start in range(0, seq_len, MAX_ROWS):
            cnt = min(MAX_ROWS, seq_len - start)
            hdr, out = coral.invoke(
                self.name,
                x_wire[start * self.dim : (start + cnt) * self.dim],
                count=cnt,
            )
            self.invokes += 1
            self.tpu_us += int(hdr["elapsed_us"])
            y_raw += out
        self.rpc_us += int((time.perf_counter() - t0) * 1e6)

        y_u8 = np.frombuffer(y_raw, dtype=np.uint8).reshape(seq_len, self.dim)
        y_i16 = self._account(y_u8[:, : self.out_dim].astype(np.int16) - 128, seq_len)
        return (
            y_i16.astype(np.float32)
            * CORAL_DIV
            * x_scales[:, None]
            * self.w_scales[None, :]
        )


@dataclass(frozen=True)
class Text:
    """One query or passage: token ids plus per-token masks."""

    ids: list[int]
    real: np.ndarray  # attention mask; False for query-expansion tokens
    keep: np.ndarray  # scored by MaxSim; False for punctuation tokens


class _Pack:
    """Layout of several texts concatenated along the token axis."""

    def __init__(self, texts: list[Text]) -> None:
        self.lens = [len(t.ids) for t in texts]
        bounds = np.cumsum([0] + self.lens)
        index = np.arange(int(bounds[-1]))
        self.owner = np.repeat(np.arange(len(texts)), self.lens)
        self.slot = index - bounds[self.owner]  # position inside its own text
        self.key_bias = np.full((len(texts), max(self.lens)), NEG_INF, dtype=np.float32)
        self.key_bias[self.owner, self.slot] = np.where(
            np.concatenate([t.real for t in texts]), 0.0, NEG_INF
        )
        has_left = self.slot > 0
        has_right = self.slot < np.asarray(self.lens)[self.owner] - 1
        # (S, 3) window weights: zero padding at the first/last token of each text
        self.conv_tap = np.stack(
            [has_left, np.ones_like(has_left), has_right], axis=1
        ).astype(np.float32)
        self.conv_gather = np.stack(
            [index - has_left, index, index + has_right], axis=1
        )


def _attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, pack: _Pack, scale: float
) -> np.ndarray:
    """Bidirectional GQA attention, separately for every text in the pack."""
    n_heads, head_dim = q.shape[1:]
    n_texts, max_len = len(pack.lens), max(pack.lens)

    def padded(a: np.ndarray) -> np.ndarray:  # (n_texts, max_len, heads, head_dim)
        out = np.zeros((n_texts, max_len, a.shape[1], head_dim), dtype=np.float32)
        out[pack.owner, pack.slot] = a
        return out

    q_p = padded(q).transpose(0, 2, 1, 3)  # (n_texts, n_heads, max_len, head_dim)
    k_p = np.repeat(padded(k), n_heads // k.shape[1], axis=2)
    v_p = np.repeat(padded(v), n_heads // k.shape[1], axis=2)
    scores = (q_p @ k_p.transpose(0, 2, 3, 1)) * scale
    scores += pack.key_bias[:, None, None, :]
    out = _softmax(scores) @ v_p.transpose(0, 2, 1, 3)
    out = out.transpose(0, 2, 1, 3).reshape(n_texts, max_len, n_heads * head_dim)
    return out[pack.owner, pack.slot]


class Lfm2Layer:
    def __init__(
        self,
        layer_idx: int,
        sf: SafeTensorReader,
        cfg: dict[str, Any],
        *,
        qmax_w: int,
        qmax_x: int,
        prepare_coral: bool,
    ) -> None:
        p = f"layers.{layer_idx}"
        self.idx = layer_idx
        self.is_attn = cfg["layer_types"][layer_idx] == "full_attention"
        self.eps = float(cfg["norm_eps"])
        self.operator_norm = sf.get_f32(f"{p}.operator_norm.weight")
        self.ffn_norm = sf.get_f32(f"{p}.ffn_norm.weight")
        self.w1 = sf.get_f32(f"{p}.feed_forward.w1.weight")  # (ff_dim, hidden)
        self.w2 = sf.get_f32(f"{p}.feed_forward.w2.weight")  # (hidden, ff_dim)
        self.w3 = sf.get_f32(f"{p}.feed_forward.w3.weight")  # (ff_dim, hidden)

        if self.is_attn:
            wq = sf.get_f32(f"{p}.self_attn.q_proj.weight")
            wk = sf.get_f32(f"{p}.self_attn.k_proj.weight")
            wv = sf.get_f32(f"{p}.self_attn.v_proj.weight")
            self.w_qkv = np.concatenate([wq, wk, wv], axis=0)  # (2048, hidden)
            self.w_out = sf.get_f32(f"{p}.self_attn.out_proj.weight")
            self.q_norm = sf.get_f32(f"{p}.self_attn.q_layernorm.weight")
            self.k_norm = sf.get_f32(f"{p}.self_attn.k_layernorm.weight")
            self.q_dim, self.kv_dim = wq.shape[0], wk.shape[0]
            self.n_heads = int(cfg["num_attention_heads"])
            self.n_kv = int(cfg["num_key_value_heads"])
            self.head_dim = self.q_dim // self.n_heads
            self.scale = self.head_dim**-0.5
            self.rope_base = float(cfg["rope_theta"])
        else:
            self.w_in = sf.get_f32(f"{p}.conv.in_proj.weight")  # rows: B, C, x
            self.w_out = sf.get_f32(f"{p}.conv.out_proj.weight")
            self.conv_w = sf.get_f32(f"{p}.conv.conv.weight").reshape(-1, 3).T

        self.stages: dict[str, CoralDenseStage] = {}
        if not prepare_coral:
            return

        def stage(key: str, short: str, kind: str, w: np.ndarray, dim: int) -> None:
            self.stages[key] = CoralDenseStage(
                f"L{layer_idx:02d}_{short}",
                kind,
                w,
                dim=dim,
                qmax_w=qmax_w,
                qmax_x=qmax_x,
            )

        if self.is_attn:
            stage("qkv", "qkv", "qkv", self.w_qkv, DIM_2048)
            stage("out", "ao", "attn_out", self.w_out, DIM_2048)
        else:
            cut = self.w_in.shape[0] - DIM_2048  # 3072 -> 2048 + 1024 row tiles
            stage("in0", "ci0", "conv_in", self.w_in[:cut], DIM_2048)
            stage("in1", "ci1", "conv_in", self.w_in[cut:], DIM_2048)
            stage("out", "co", "conv_out", self.w_out, DIM_2048)
        half = self.w1.shape[0] // 2  # 4608 -> 2304 + 2304 tiles
        for tile, part in (("a", slice(0, half)), ("b", slice(half, None))):
            stage(f"w1{tile}", f"w1{tile}", "w1", self.w1[part], DIM_2304)
            stage(f"w3{tile}", f"w3{tile}", "w3", self.w3[part], DIM_2304)
            # w2 consumes this tile's half of the SwiGLU activations; host sums both
            stage(f"w2{tile}", f"w2{tile}", "w2", self.w2[:, part], DIM_2304)

    def _linear(self, name: str, x: np.ndarray, coral: Backend) -> np.ndarray:
        stage = self.stages.get(name) if coral is not None else None
        if stage is None:
            return x @ getattr(self, f"w_{name}").T
        return stage.forward(coral, x)

    def _conv_in(self, h: np.ndarray, coral: Backend) -> np.ndarray:
        if coral is None or "in0" not in self.stages:
            return h @ self.w_in.T
        return np.concatenate(
            [self.stages[n].forward(coral, h) for n in ("in0", "in1")], axis=1
        )

    def _mlp(self, h: np.ndarray, coral: Backend) -> np.ndarray:
        s = self.stages
        if coral is None or "w1a" not in s:
            return (_silu(h @ self.w1.T) * (h @ self.w3.T)) @ self.w2.T
        a1 = np.concatenate(
            [s["w1a"].forward(coral, h), s["w1b"].forward(coral, h)], axis=1
        )
        a3 = np.concatenate(
            [s["w3a"].forward(coral, h), s["w3b"].forward(coral, h)], axis=1
        )
        g = _silu(a1) * a3
        half = self.w1.shape[0] // 2
        return s["w2a"].forward(coral, g[:, :half]) + s["w2b"].forward(
            coral, g[:, half:]
        )

    def forward(self, x: np.ndarray, pack: _Pack, coral: Backend) -> np.ndarray:
        h = _rms_norm(x, self.operator_norm, self.eps)
        if self.is_attn:
            qkv = self._linear("qkv", h, coral)
            q_end, k_end = self.q_dim, self.q_dim + self.kv_dim
            q = qkv[:, :q_end].reshape(-1, self.n_heads, self.head_dim)
            k = qkv[:, q_end:k_end].reshape(-1, self.n_kv, self.head_dim)
            v = qkv[:, k_end:].reshape(-1, self.n_kv, self.head_dim)
            q = _apply_rope(
                _rms_norm(q, self.q_norm, self.eps), pack.slot, self.rope_base
            )
            k = _apply_rope(
                _rms_norm(k, self.k_norm, self.eps), pack.slot, self.rope_base
            )
            op_out = self._linear("out", _attention(q, k, v, pack, self.scale), coral)
        else:
            b, c, x_in = np.split(self._conv_in(h, coral), 3, axis=1)
            taps = (b * x_in)[pack.conv_gather] * pack.conv_tap[:, :, None]
            conv_out = np.sum(taps * self.conv_w, axis=1)  # depthwise k=3, zero padded
            op_out = self._linear("out", c * conv_out, coral)
        x = x + op_out
        return x + self._mlp(_rms_norm(x, self.ffn_norm, self.eps), coral)


class ColbertModel:
    def __init__(
        self, model_dir: Path, *, coral_layers: int, qmax_w: int, qmax_x: int
    ) -> None:
        self.cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.eps = float(self.cfg["norm_eps"])
        with (
            SafeTensorReader(model_dir / "model.safetensors") as sf,
            SafeTensorReader(model_dir / "1_Dense" / "model.safetensors") as head,
        ):
            self.embed = sf.get_f32("embed_tokens.weight")  # no embed_scale in LFM2
            self.embedding_norm = sf.get_f32("embedding_norm.weight")
            self.dense = head.get_f32("linear.weight")  # (128, hidden), no bias
            self.layers = [
                Lfm2Layer(
                    i,
                    sf,
                    self.cfg,
                    qmax_w=qmax_w,
                    qmax_x=qmax_x,
                    prepare_coral=i < coral_layers,
                )
                for i in range(int(self.cfg["num_hidden_layers"]))
            ]
        # PyLate pads query expansion with the mask token, else the EOS token.
        tok_cfg = model_dir / "tokenizer_config.json"
        eos = (
            json.loads(tok_cfg.read_text(encoding="utf-8")).get("eos_token")
            if tok_cfg.exists()
            else None
        )
        pad_id = self.tokenizer.token_to_id(eos) if eos else None
        self.pad_id = pad_id if pad_id is not None else int(self.cfg["eos_token_id"])
        self.skiplist = {
            tid
            for word in string.punctuation
            if (tid := self.tokenizer.token_to_id(word)) is not None
        }

    def tokenize(self, texts: list[str], *, is_query: bool) -> list[Text]:
        out: list[Text] = []
        for text in texts:
            ids = self.tokenizer.encode(text).ids[: QUERY_LEN if is_query else DOC_LEN]
            real = [True] * len(ids)
            if is_query:  # right-pad with expansion tokens up to QUERY_LEN
                real += [False] * (QUERY_LEN - len(ids))
                ids = ids + [self.pad_id] * (QUERY_LEN - len(ids))
                keep = [True] * len(ids)
            else:
                keep = [tok not in self.skiplist for tok in ids]
            out.append(Text(ids, np.asarray(real), np.asarray(keep)))
        return out

    def encode(self, texts: list[Text], coral: Backend) -> list[np.ndarray]:
        """Unit-norm (tokens, 128) vectors per text; all texts share one pass."""
        ids = np.concatenate([np.asarray(t.ids, dtype=np.int64) for t in texts])
        pack = _Pack(texts)
        x = self.embed[ids]
        for layer in self.layers:
            x = layer.forward(x, pack, coral)
        token = _rms_norm(x, self.embedding_norm, self.eps) @ self.dense.T
        token /= np.maximum(np.linalg.norm(token, axis=1, keepdims=True), 1e-12)
        bounds = np.cumsum([0] + pack.lens)
        return [token[a:b] for a, b in pairwise(bounds)]

    def coral_stats(self) -> dict[str, Any]:
        """Cumulative counters; difference two snapshots to isolate one pass."""
        out: dict[str, Any] = {
            "uploads": 0,
            "stage_evals": 0,
            "invokes": 0,
            "rows": 0,
            "load_us": 0,
            "tpu_us": 0,
            "rpc_us": 0,
            "sat_count": 0,
            "total_elems": 0,
            "kind_sat": {},
            "kind_elems": {},
        }
        for layer in self.layers:
            for s in layer.stages.values():
                out["uploads"] += int(s.uploaded)
                out["stage_evals"] += s.calls
                out["invokes"] += s.invokes
                out["rows"] += s.rows
                out["load_us"] += s.load_us
                out["tpu_us"] += s.tpu_us
                out["rpc_us"] += s.rpc_us
                out["sat_count"] += s.sat_count
                out["total_elems"] += s.total_elems
                sat = out["kind_sat"]
                elems = out["kind_elems"]
                sat[s.kind] = sat.get(s.kind, 0) + s.sat_count
                elems[s.kind] = elems.get(s.kind, 0) + s.total_elems
        return out


def _maxsim(q: np.ndarray, d: np.ndarray) -> float:
    """ColBERT late-interaction score: sum over query tokens of the best passage match."""
    return float(np.sum(np.max(q @ d.T, axis=1)))


def _score(texts: list[Text], vecs: list[np.ndarray], n_queries: int) -> np.ndarray:
    """(n_tasks, passages_per_task) MaxSim matrix; queries come first in ``texts``."""
    kept = [v.astype(np.float64)[t.keep] for t, v in zip(texts, vecs, strict=True)]
    per_task = (len(texts) - n_queries) // n_queries
    docs = kept[n_queries:]
    return np.asarray(
        [
            [_maxsim(q, d) for d in docs[i * per_task : (i + 1) * per_task]]
            for i, q in enumerate(kept[:n_queries])
        ]
    )


def _ranking(scores: np.ndarray, grades: np.ndarray, backend: str) -> dict[str, float]:
    """NDCG@3 and top-1 accuracy of one backend over all tasks."""
    pairs = list(zip(scores, grades, strict=True))
    return {
        f"ndcg_at_3_{backend}": fmean(ndcg_at_k(s, g, k=NDCG_K) for s, g in pairs),
        "top1_accuracy": fmean(
            int(np.argmax(s)) == int(np.argmax(g)) for s, g in pairs
        ),
    }


def _parity(cpu: np.ndarray, coral: np.ndarray) -> dict[str, Any]:
    """CPU-vs-Coral agreement on the (tasks, passages) MaxSim matrix."""
    matches = [top1_rank_match(c, p) for c, p in zip(cpu, coral, strict=True)]
    return {
        "top1_agreement": fmean(matches),
        "top1_agreement_tasks": f"{sum(matches)}/{len(matches)}",
        "spearman_corr": spearman_corr(cpu.ravel(), coral.ravel()),
        "pearson_corr": pearson_corr(cpu.ravel(), coral.ravel()),
        "score_mae": fmean(np.abs(cpu.ravel() - coral.ravel()).tolist()),
        "score_max_abs_diff": float(np.max(np.abs(cpu - coral))),
    }


def _stat_delta(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in a.items():
        if isinstance(value, dict):
            out[key] = {k: b[key][k] - value[k] for k in value}
        else:
            out[key] = b[key] - value
    return out


def _stat_report(
    delta: dict[str, Any], wall_ms: float, n_texts: int, n_tasks: int
) -> dict[str, Any]:
    rpc_ms = delta["rpc_us"] / 1000.0
    return {
        "wall_ms": round(wall_ms, 1),
        "ms_per_query": round(
            wall_ms / n_tasks, 1
        ),  # one query + its passages, batched
        "ms_per_text": round(wall_ms / n_texts, 1),
        "weight_load_ms": round(delta["load_us"] / 1000.0, 1),
        "tpu_ms": round(delta["tpu_us"] / 1000.0, 1),
        "tpu_ms_per_row": round(delta["tpu_us"] / max(1, delta["rows"]) / 1000, 4),
        "rpc_ms": round(rpc_ms, 1),
        "host_ms": round(wall_ms - rpc_ms, 1),
        "weight_uploads": delta["uploads"],
        "stage_evals": delta["stage_evals"],
        "invokes": delta["invokes"],
        "rows": delta["rows"],
        "saturation_pct": round(
            100.0 * delta["sat_count"] / max(1, delta["total_elems"]), 4
        ),
        "saturation_pct_by_stage": {
            k: round(100.0 * v / max(1, delta["kind_elems"][k]), 4)
            for k, v in delta["kind_sat"].items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model-dir", type=Path, default=Path("/tmp/opencode/lfm25-colbert-350m")
    )
    parser.add_argument(
        "--coral-layers",
        type=int,
        default=16,
        help="Number of initial layers offloaded to Coral (remaining run on CPU)",
    )
    parser.add_argument(
        "--qmax-w",
        type=int,
        default=20,
        help="Weight quantization levels per output channel (48 = Gemma-style, "
        "clips ~4%% of outputs for this backbone)",
    )
    parser.add_argument(
        "--qmax-x",
        type=int,
        default=64,
        help="Activation quantization levels per token",
    )
    parser.add_argument("--pi-host", default=os.environ.get("PI_HOST", "dsh-pi"))
    parser.add_argument("--tcp", help="Connect to a TCP coral_worker at HOST[:PORT]")
    parser.add_argument(
        "--sim-coral",
        action="store_true",
        help="Simulate exact Coral dense_2048/dense_2304 integer math locally (no USB required)",
    )
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    if (
        not 0 <= args.coral_layers <= 16
        or not 1 <= args.qmax_w <= 127
        or not 1 <= args.qmax_x <= 127
    ):
        parser.error(
            "--coral-layers must be 0..16 and --qmax-w/--qmax-x must be 1..127"
        )

    t_load = time.monotonic()
    model = ColbertModel(
        args.model_dir,
        coral_layers=args.coral_layers,
        qmax_w=args.qmax_w,
        qmax_x=args.qmax_x,
    )
    queries = model.tokenize([t["query"] for t in RERANK_TASKS], is_query=True)
    passages = model.tokenize(
        [p["text"] for t in RERANK_TASKS for p in t["passages"]], is_query=False
    )
    grades = np.asarray([[p["grade"] for p in t["passages"]] for t in RERANK_TASKS])
    texts = queries + passages
    n_tokens = sum(len(t.ids) for t in texts)
    n_stages = sum(len(layer.stages) for layer in model.layers)
    print(
        f"Loaded LFM2.5-ColBERT-350M ({len(model.layers)} layers, {n_stages} Coral stages) "
        f"in {time.monotonic() - t_load:.1f}s | {len(texts)} texts, {n_tokens} tokens "
        f"({sum(len(t.ids) for t in queries)} query + {sum(len(t.ids) for t in passages)} passage) "
        f"| qmax_w={args.qmax_w} qmax_x={args.qmax_x}"
    )

    # 1) CPU fp32 reference: one packed pass over all 15 texts
    n_tasks, n_pairs = len(RERANK_TASKS), int(grades.size)
    t0 = time.monotonic()
    cpu_vecs = model.encode(texts, None)
    cpu_ms = (time.monotonic() - t0) * 1000.0
    cpu_scores = _score(texts, cpu_vecs, len(queries))

    # 2) Pi 5 Coral pure-rusb (or bit-exact --sim-coral): cold pass streams every
    #    stage weight to the Pi; the warm pass reuses the weights cached in Pi RAM.
    coral_scores: dict[str, np.ndarray] = {}
    coral_vecs: dict[str, list[np.ndarray]] = {}
    passes: dict[str, dict[str, Any]] = {}
    with nullcontext(None) if args.sim_coral else _connect(args) as client:
        if client is not None:
            client.ping()
        coral: Backend = "sim" if client is None else client
        snap = model.coral_stats()
        for name in ("cold", "warm"):
            t0 = time.monotonic()
            vecs = model.encode(texts, coral)
            wall_ms = (time.monotonic() - t0) * 1000.0
            nxt = model.coral_stats()
            delta = _stat_delta(snap, nxt)
            passes[name] = _stat_report(delta, wall_ms, len(texts), n_tasks)
            snap = nxt
            coral_scores[name] = _score(texts, vecs, len(queries))
            coral_vecs[name] = vecs
        recoveries = 0 if client is None else int(client.status()["recoveries"])

    warm_scores = coral_scores["warm"]
    # Both are unit norm, so the dot product of matching tokens is their cosine.
    token_cos = float(
        np.mean(
            np.sum(
                np.concatenate(coral_vecs["warm"]) * np.concatenate(cpu_vecs), axis=1
            )
        )
    )
    report = {
        "model": str(args.model_dir),
        "backend": "sim-coral" if args.sim_coral else args.tcp or args.pi_host,
        "coral_layers": args.coral_layers,
        "qmax_w": args.qmax_w,
        "qmax_x": args.qmax_x,
        "n_pairs": n_pairs,
        "texts": len(texts),
        "tokens": n_tokens,
        "cpu_fp32": {
            **_ranking(cpu_scores, grades, "cpu"),
            "wall_ms": round(cpu_ms, 1),
            "ms_per_text": round(cpu_ms / len(texts), 1),
        },
        # The warm pass is the steady-state Coral result; ``cold`` adds weight uploads.
        "coral": {
            **_ranking(warm_scores, grades, "coral"),
            **passes["warm"],
            "cold": {
                **_ranking(coral_scores["cold"], grades, "coral"),
                **passes["cold"],
            },
        },
        "parity": {
            **_parity(cpu_scores, warm_scores),
            "mean_token_cosine": round(token_cos, 6),
            "cold_vs_warm_score_max_abs_diff": float(
                np.max(np.abs(coral_scores["cold"] - warm_scores))
            ),
        },
        "worker_recoveries": recoveries,
    }

    for i, task in enumerate(RERANK_TASKS):
        print(f"\ntask {i}: {task['query']}")
        for j, p in enumerate(task["passages"]):
            print(
                f"  grade {p['grade']}  CPU {cpu_scores[i, j]:8.4f}  "
                f"Coral {warm_scores[i, j]:8.4f}  {p['text'][:56]}..."
            )
    cpu_r, coral_r = report["cpu_fp32"], report["coral"]
    cold, par = coral_r["cold"], report["parity"]

    def hits(r: dict[str, Any]) -> str:
        return f"{round(r['top1_accuracy'] * n_tasks):.0f}/{n_tasks}"

    print("\n=== LFM2.5-ColBERT-350M: CPU FP32 vs PI 5 CORAL PURE-RUSB ===")
    print(
        f"NDCG@3:             CPU {cpu_r['ndcg_at_3_cpu']:.4f} | Coral {coral_r['ndcg_at_3_coral']:.4f}"
    )
    print(
        f"Top-1 match:        {par['top1_agreement_tasks']} tasks (CPU vs Coral) | "
        f"top-1 correct: CPU {hits(cpu_r)}, Coral {hits(coral_r)}"
    )
    print(
        f"Score correlation:  Spearman {par['spearman_corr']:.4f} | "
        f"Pearson {par['pearson_corr']:.4f} | MAE {par['score_mae']:.4f} | "
        f"token cosine {par['mean_token_cosine']:.6f}"
    )
    print(
        f"Saturation:         {coral_r['saturation_pct']:.4f}%  {coral_r['saturation_pct_by_stage']}"
    )
    how = "local sim" if args.sim_coral else f"{coral_r['invokes']} invokes"
    print(f"Timing ({len(texts)} texts, {n_tokens} tokens, {n_pairs} pairs):")
    print(
        f"  CPU fp32      {cpu_r['wall_ms']:10.1f} ms  ({cpu_r['ms_per_text']:.1f} ms/text)"
    )
    for label, p in (("Coral cold", cold), ("Coral warm", coral_r)):
        print(
            f"  {label:12}  {p['wall_ms']:10.1f} ms  (weight load {p['weight_load_ms']:.1f}, "
            f"TPU {p['tpu_ms']:.1f}, RPC {p['rpc_ms']:.1f}, host {p['host_ms']:.1f} ms) = "
            f"{p['ms_per_query']:.1f} ms/query, {p['tpu_ms_per_row']:.3f} TPU ms/row, "
            f"{p['stage_evals']} stage evals ({how})"
        )
    print(f"Worker recoveries:  {recoveries}")

    if args.out_json:
        per_task = len(passages) // n_tasks
        tasks = [
            {
                "query": task["query"],
                "query_tokens": len(queries[i].ids),
                "query_real_tokens": int(queries[i].real.sum()),
                "cpu_ndcg_at_3": ndcg_at_k(cpu_scores[i], grades[i], k=NDCG_K),
                "coral_ndcg_at_3": ndcg_at_k(warm_scores[i], grades[i], k=NDCG_K),
                "top1_agreement": top1_rank_match(cpu_scores[i], warm_scores[i]),
                "passages": [
                    {
                        "grade": p["grade"],
                        "tokens": len(passages[i * per_task + j].ids),
                        "text": p["text"],
                        "cpu": float(cpu_scores[i, j]),
                        "coral": float(warm_scores[i, j]),
                    }
                    for j, p in enumerate(task["passages"])
                ],
            }
            for i, task in enumerate(RERANK_TASKS)
        ]
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps({**report, "tasks": tasks}, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
