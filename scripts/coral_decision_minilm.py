#!/usr/bin/env -S uv run --no-project --with numpy --with tokenizers python
"""Run cross-encoder/ms-marco-MiniLM-L-6-v2 on Raspberry Pi 5 Coral USB via pure-rusb coral_worker.

Offloads the 4 dense projections per layer (fused [Q;K;V], O, fc1, fc2) to
Coral's bundled dense_2048 template with zero edgetpu_compiler and zero tiling,
while keeping embeddings, LayerNorm, attention softmax, GELU, pooler tanh, and
the classifier head on the host CPU.

CRITICAL OPTIMIZATION: all tokens across every query-passage pair are batched
into ONE concatenated token matrix per linear layer (keeping per-pair sequence
lengths/offsets for attention) so the whole batch runs through each of the 24
Coral matrices in ONE SINGLE pass (only 24 Coral switches total!).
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

try:
    from decision_bench_cases import (
        RERANK_TASKS,
        ndcg_at_k,
        pearson_corr,
        spearman_corr,
        top1_rank_match,
    )
except ImportError:
    RERANK_TASKS = [
        {
            "query": "what is the capital of france",
            "passages": [
                "Paris is the capital and largest city of France.",
                "Lyon is a major city in eastern France known for cuisine.",
                "The Eiffel Tower was completed in 1889 for the World's Fair.",
            ],
            "relevance": [3, 1, 0],
        },
        {
            "query": "how does photosynthesis work",
            "passages": [
                "Photosynthesis converts carbon dioxide and water into glucose using sunlight in chloroplasts.",
                "Cellular respiration breaks down glucose to release energy in mitochondria.",
                "Chlorophyll is the green pigment that absorbs light for photosynthesis.",
            ],
            "relevance": [3, 0, 2],
        },
        {
            "query": "symptoms of type 2 diabetes",
            "passages": [
                "Common symptoms include increased thirst, frequent urination, and fatigue.",
                "Type 1 diabetes is an autoimmune condition usually diagnosed in children.",
                "Drinking water is important for general health and hydration.",
            ],
            "relevance": [3, 1, 0],
        },
        {
            "query": "who wrote romeo and juliet",
            "passages": [
                "Romeo and Juliet was written by William Shakespeare in the 1590s.",
                "Hamlet is another famous tragedy by William Shakespeare.",
                "Juliet balcony designs are popular in modern architecture.",
            ],
            "relevance": [3, 1, 0],
        },
    ]

    def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        a = a - a.mean()
        b = b - b.mean()
        return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    def _ranks(x: np.ndarray) -> np.ndarray:
        order = np.argsort(np.argsort(x))
        return order.astype(np.float64)

    def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
        return pearson_corr(_ranks(np.asarray(a)), _ranks(np.asarray(b)))

    def ndcg_at_k(scores: Any, relevances: Any, k: int = 3) -> float:
        scores = np.asarray(scores)
        relevances = np.asarray(relevances, dtype=np.float64)
        order = np.argsort(scores)[::-1][:k]
        gains = np.power(2.0, relevances[order]) - 1.0
        discounts = np.log2(np.arange(2, 2 + len(order)))
        dcg = float(np.sum(gains / discounts))
        ideal = np.argsort(relevances)[::-1][:k]
        igains = np.power(2.0, relevances[ideal]) - 1.0
        idcg = float(np.sum(igains / discounts))
        return dcg / idcg if idcg > 0 else 0.0

    def top1_rank_match(a: Any, b: Any) -> bool:
        return int(np.argmax(np.asarray(a))) == int(np.argmax(np.asarray(b)))


TEMPLATE_DIM = 2048
CORAL_DIV = 127.0

N_LAYERS = 6
HIDDEN = 384
N_HEADS = 12
HEAD_DIM = 32
INTERMEDIATE = 1536
LN_EPS = 1e-12
MAX_SEQ = 512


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


def _load_tensor_f32(readers: list[SafeTensorReader], name: str) -> np.ndarray:
    for sf in readers:
        try:
            return sf.get_f32(name)
        except KeyError:
            continue
    raise KeyError(f"tensor {name} not found in any safetensors shard")


def _layer_norm(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


_erf_vec = np.vectorize(math.erf)


def _gelu_exact(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _erf_vec(x / math.sqrt(2.0)))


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


class MiniLMLayer:
    def __init__(
        self,
        layer_idx: int,
        readers: list[SafeTensorReader],
        qmax_w: int,
        qmax_x: int,
    ) -> None:
        p = f"bert.encoder.layer.{layer_idx}"
        w_q = _load_tensor_f32(readers, f"{p}.attention.self.query.weight")
        w_k = _load_tensor_f32(readers, f"{p}.attention.self.key.weight")
        w_v = _load_tensor_f32(readers, f"{p}.attention.self.value.weight")
        assert w_q.shape == (HIDDEN, HIDDEN)
        self.w_qkv = np.concatenate([w_q, w_k, w_v], axis=0)  # (1152, 384)
        self.b_qkv = np.concatenate(
            [
                _load_tensor_f32(readers, f"{p}.attention.self.query.bias"),
                _load_tensor_f32(readers, f"{p}.attention.self.key.bias"),
                _load_tensor_f32(readers, f"{p}.attention.self.value.bias"),
            ],
            axis=0,
        )
        self.w_o = _load_tensor_f32(readers, f"{p}.attention.output.dense.weight")
        self.b_o = _load_tensor_f32(readers, f"{p}.attention.output.dense.bias")
        self.attn_ln_w = _load_tensor_f32(
            readers, f"{p}.attention.output.LayerNorm.weight"
        )
        self.attn_ln_b = _load_tensor_f32(
            readers, f"{p}.attention.output.LayerNorm.bias"
        )
        self.w_fc1 = _load_tensor_f32(readers, f"{p}.intermediate.dense.weight")
        self.b_fc1 = _load_tensor_f32(readers, f"{p}.intermediate.dense.bias")
        assert self.w_fc1.shape == (INTERMEDIATE, HIDDEN)
        self.w_fc2 = _load_tensor_f32(readers, f"{p}.output.dense.weight")
        self.b_fc2 = _load_tensor_f32(readers, f"{p}.output.dense.bias")
        self.out_ln_w = _load_tensor_f32(readers, f"{p}.output.LayerNorm.weight")
        self.out_ln_b = _load_tensor_f32(readers, f"{p}.output.LayerNorm.bias")

        self.coral_stages: dict[str, CoralLinearStage] = {
            "qkv": CoralLinearStage(
                f"L{layer_idx:02d}_qkv", self.w_qkv, qmax_w, qmax_x
            ),
            "o": CoralLinearStage(f"L{layer_idx:02d}_o", self.w_o, qmax_w, qmax_x),
            "fc1": CoralLinearStage(
                f"L{layer_idx:02d}_fc1", self.w_fc1, qmax_w, qmax_x
            ),
            "fc2": CoralLinearStage(
                f"L{layer_idx:02d}_fc2", self.w_fc2, qmax_w, qmax_x
            ),
        }

    def _linear(
        self, name: str, x: np.ndarray, coral: CoralClient | str | None
    ) -> np.ndarray:
        if coral is not None:
            return self.coral_stages[name].forward(coral, x)
        w = getattr(self, f"w_{name}")
        return x @ w.T

    def forward_batch(
        self,
        x: np.ndarray,
        lens: list[int],
        coral: CoralClient | str | None,
    ) -> np.ndarray:
        # ONE concatenated Coral pass per dense matrix for the whole batch.
        qkv = self._linear("qkv", x, coral) + self.b_qkv  # (T, 1152)
        # Per-pair bidirectional attention over each pair's own span.
        ctx_parts: list[np.ndarray] = []
        off = 0
        for ln in lens:
            span = qkv[off : off + ln]
            q = np.transpose(span[:, :HIDDEN].reshape(ln, N_HEADS, HEAD_DIM), (1, 0, 2))
            k = np.transpose(
                span[:, HIDDEN : 2 * HIDDEN].reshape(ln, N_HEADS, HEAD_DIM), (1, 2, 0)
            )
            v = np.transpose(
                span[:, 2 * HIDDEN :].reshape(ln, N_HEADS, HEAD_DIM), (1, 0, 2)
            )
            scores = (q @ k) / math.sqrt(float(HEAD_DIM))
            probs = _softmax(scores)
            ctx_parts.append(np.transpose(probs @ v, (1, 0, 2)).reshape(ln, HIDDEN))
            off += ln
        ctx = np.concatenate(ctx_parts, axis=0)
        x = _layer_norm(
            x + self._linear("o", ctx, coral) + self.b_o,
            self.attn_ln_w,
            self.attn_ln_b,
            LN_EPS,
        )
        h = _gelu_exact(self._linear("fc1", x, coral) + self.b_fc1)
        x = _layer_norm(
            x + self._linear("fc2", h, coral) + self.b_fc2,
            self.out_ln_w,
            self.out_ln_b,
            LN_EPS,
        )
        return x


class MiniLMModel:
    def __init__(self, model_dir: Path, qmax_w: int, qmax_x: int) -> None:
        shards = sorted(model_dir.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"no *.safetensors found in {model_dir}")
        self._readers = [SafeTensorReader(p) for p in shards]
        try:
            self.word_emb = _load_tensor_f32(
                self._readers, "bert.embeddings.word_embeddings.weight"
            )
            assert self.word_emb.shape[1] == HIDDEN
            self.pos_emb = _load_tensor_f32(
                self._readers, "bert.embeddings.position_embeddings.weight"
            )
            self.tok_emb = _load_tensor_f32(
                self._readers, "bert.embeddings.token_type_embeddings.weight"
            )
            self.emb_ln_w = _load_tensor_f32(
                self._readers, "bert.embeddings.LayerNorm.weight"
            )
            self.emb_ln_b = _load_tensor_f32(
                self._readers, "bert.embeddings.LayerNorm.bias"
            )
            self.layers = [
                MiniLMLayer(i, self._readers, qmax_w=qmax_w, qmax_x=qmax_x)
                for i in range(N_LAYERS)
            ]
            self.pool_w = _load_tensor_f32(self._readers, "bert.pooler.dense.weight")
            self.pool_b = _load_tensor_f32(self._readers, "bert.pooler.dense.bias")
            self.cls_w = _load_tensor_f32(self._readers, "classifier.weight")
            assert self.cls_w.shape == (1, HIDDEN)
            self.cls_b = _load_tensor_f32(self._readers, "classifier.bias")
        finally:
            for r in self._readers:
                r._mm.close()
                r._file.close()
            self._readers = []

    def forward_batch(
        self,
        ids_list: list[list[int]],
        type_list: list[list[int]],
        coral: CoralClient | str | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        # Concatenate all pairs' tokens into ONE matrix; remember per-pair spans.
        lens = [len(ids) for ids in ids_list]
        offs: list[int] = []
        off = 0
        for ln in lens:
            offs.append(off)
            off += ln
        x = np.concatenate(
            [
                self.word_emb[np.asarray(ids, dtype=np.int64)]
                + self.pos_emb[np.arange(len(ids), dtype=np.int64)]
                + self.tok_emb[np.asarray(tids, dtype=np.int64)]
                for ids, tids in zip(ids_list, type_list, strict=True)
            ],
            axis=0,
        )
        x = _layer_norm(x, self.emb_ln_w, self.emb_ln_b, LN_EPS)
        for layer in self.layers:
            x = layer.forward_batch(x, lens, coral)
        cls = np.stack([x[o] for o in offs], axis=0)  # CLS token 0 of each pair
        pooled = np.tanh(cls @ self.pool_w.T + self.pool_b)
        logits = (pooled @ self.cls_w.T + self.cls_b)[:, 0]
        probs = 1.0 / (1.0 + np.exp(-logits))
        return logits, probs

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


def _load_tokenizer(model_dir: Path) -> tuple[Tokenizer, int]:
    tok_json = model_dir / "tokenizer.json"
    if tok_json.exists():
        tok = Tokenizer.from_file(str(tok_json))
        sep_id = tok.token_to_id("[SEP]")
        assert sep_id is not None
        return tok, sep_id
    # Fallback: build a BERT WordPiece tokenizer from vocab.txt.
    from tokenizers import normalizers, pre_tokenizers, processors
    from tokenizers.models import WordPiece

    vocab_file = model_dir / "vocab.txt"
    vocab = {
        t: i for i, t in enumerate(vocab_file.read_text(encoding="utf-8").splitlines())
    }
    cfg = {}
    if (model_dir / "config.json").exists():
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tok = Tokenizer(WordPiece(vocab, unk_token="[UNK]"))
    if cfg.get("do_lower_case", True):
        tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    cls_id = vocab["[CLS]"]
    sep_id = vocab["[SEP]"]
    tok.post_processor = processors.BertProcessing(("[SEP]", sep_id), ("[CLS]", cls_id))
    return tok, sep_id


def _connect(args: argparse.Namespace) -> CoralClient:
    if args.tcp:
        host, _, port_s = args.tcp.partition(":")
        return CoralClient.tcp(host, int(port_s) if port_s else 8787)
    return CoralClient.ssh(args.pi_host)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, default=Path("/tmp/opencode/ms-marco-minilm")
    )
    parser.add_argument("--qmax-w", type=int, default=32)
    parser.add_argument("--qmax-x", type=int, default=48)
    parser.add_argument("--pi-host", default=os.environ.get("PI_HOST", "dsh-pi"))
    parser.add_argument("--tcp", help="Connect to TCP coral-worker HOST:PORT")
    parser.add_argument(
        "--sim-coral",
        action="store_true",
        help="Simulate exact Coral dense_2048 integer math locally (no USB required)",
    )
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    t_load0 = time.monotonic()
    model = MiniLMModel(args.model_dir, qmax_w=args.qmax_w, qmax_x=args.qmax_x)
    tok, sep_id = _load_tokenizer(args.model_dir)
    t_load = time.monotonic() - t_load0

    # Flatten rerank tasks into (query_idx, query, passage) pairs.
    pair_task: list[int] = []
    ids_list: list[list[int]] = []
    type_list: list[list[int]] = []
    for qi, task in enumerate(RERANK_TASKS):
        for passage in task["passages"]:
            p_text = passage["text"] if isinstance(passage, dict) else passage
            enc = tok.encode(task["query"], p_text)
            ids = enc.ids
            tids = enc.type_ids
            if len(ids) > MAX_SEQ:
                ids = ids[: MAX_SEQ - 1] + [sep_id]
                tids = tids[:MAX_SEQ]
            pair_task.append(qi)
            ids_list.append(ids)
            type_list.append(tids)
    n_pairs = len(ids_list)
    n_tok = sum(len(ids) for ids in ids_list)
    print(
        f"Loaded MiniLM ({N_LAYERS} layers) in {t_load:.2f}s | "
        f"pairs={n_pairs} tokens={n_tok}"
    )

    # 1) CPU fp32 reference over the whole batch.
    t0 = time.monotonic()
    cpu_logits, _ = model.forward_batch(ids_list, type_list, coral=None)
    cpu_ms = (time.monotonic() - t0) * 1000.0

    # 2) Pi 5 Coral pure-rusb (or bit-exact --sim-coral), cold then warm pass.
    if args.sim_coral:
        t0 = time.monotonic()
        coral_logits, _ = model.forward_batch(ids_list, type_list, coral="sim")
        cold_ms = (time.monotonic() - t0) * 1000.0
        cold_stats = model.coral_stats()
        t0 = time.monotonic()
        model.forward_batch(ids_list, type_list, coral="sim")
        warm_ms = (time.monotonic() - t0) * 1000.0
        final_stats = model.coral_stats()
        worker_status = {"mode": "sim-coral", "recoveries": 0}
    else:
        with _connect(args) as coral:
            coral.ping()
            t0 = time.monotonic()
            coral_logits, _ = model.forward_batch(ids_list, type_list, coral=coral)
            cold_ms = (time.monotonic() - t0) * 1000.0
            cold_stats = model.coral_stats()
            # Warm pass: all 24 matrices already cached in Pi 5 RAM.
            t0 = time.monotonic()
            model.forward_batch(ids_list, type_list, coral=coral)
            warm_ms = (time.monotonic() - t0) * 1000.0
            final_stats = model.coral_stats()
            worker_status = coral.status()

    # 3) Per-query + overall decision parity metrics.
    per_query = []
    for qi, task in enumerate(RERANK_TASKS):
        idx = [i for i, q in enumerate(pair_task) if q == qi]
        c = [float(cpu_logits[i]) for i in idx]
        h = [float(coral_logits[i]) for i in idx]
        rel = (
            [int(p["grade"]) for p in task["passages"]]
            if task["passages"] and isinstance(task["passages"][0], dict)
            else task["relevance"]
        )
        per_query.append(
            {
                "query": task["query"],
                "n_passages": len(idx),
                "ndcg_at_3_cpu": round(ndcg_at_k(c, rel, 3), 5),
                "ndcg_at_3_coral": round(ndcg_at_k(h, rel, 3), 5),
                "top1_match": bool(top1_rank_match(c, h)),
                "cpu_logits": [round(v, 4) for v in c],
                "coral_logits": [round(v, 4) for v in h],
            }
        )
    pearson = float(pearson_corr(cpu_logits, coral_logits))
    spearman = float(spearman_corr(cpu_logits, coral_logits))

    report = {
        "model": str(args.model_dir),
        "layers": N_LAYERS,
        "n_pairs": n_pairs,
        "n_tokens": n_tok,
        "per_query": per_query,
        "overall": {
            "pearson_corr": round(pearson, 5),
            "spearman_corr": round(spearman, 5),
            "top1_match_all": all(q["top1_match"] for q in per_query),
        },
        "timing": {
            "cpu_fp32_ms": round(cpu_ms, 1),
            "coral_cold_wall_ms": round(cold_ms, 1),
            "coral_warm_wall_ms": round(warm_ms, 1),
            "coral_ms_per_pair": round(warm_ms / max(1, n_pairs), 2),
            "coral_cold_stats": cold_stats,
            "coral_total_stats": final_stats,
        },
        "worker_status": worker_status,
    }

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== MINILM: CPU FP32 vs PI 5 CORAL PURE-RUSB ===")
    for q in per_query:
        print(
            f"q={q['query'][:48]!r} ndcg_cpu={q['ndcg_at_3_cpu']:.4f} "
            f"ndcg_coral={q['ndcg_at_3_coral']:.4f} top1_match={q['top1_match']}"
        )
    print(f"Pearson={pearson:.5f} Spearman={spearman:.5f}")
    print(
        f"Saturation: {final_stats['saturation_pct']:.4f}% | "
        f"cold={cold_ms:.1f}ms warm={warm_ms:.1f}ms "
        f"({warm_ms / max(1, n_pairs):.2f} ms/pair) | "
        f"recoveries={worker_status.get('recoveries')}"
    )


if __name__ == "__main__":
    main()
