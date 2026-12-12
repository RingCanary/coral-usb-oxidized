#!/usr/bin/env -S uv run --no-project --with numpy python
"""Coral Media Studio: Video & Audio Analysis + FFmpeg Auto-Editing Engine.

Uses a persistent pure-rusb Coral worker on Raspberry Pi 5 for:
  1) Pass 1: MobileNet V1 1024-D visual embeddings (scene cuts, stasis, medoids)
  2) Pass 2: MobileNet V1 1001-class semantic tagging
  3) Pass 3A (optional): Dense 2688x2688 quantized acoustic filterbank + embedding
     with bit-exact CPU int32 spot-check parity
  4) Pass 3B (optional): Coral Voice Commands v0.8 audio log-mel spectrogram model

Combines visual + audio timelines on the workstation to render:
  - highlight.mp4 (auto-edited cutlist, crossfades, two-pass EBU R128 loudnorm, HUD)
  - storyboard.png (contact sheet of shot medoid keyframes with Coral labels)
  - report.json (full telemetry, shots, audio analysis, parity, edit plan)
  - cutlist.edl (CMX 3600 edit decision list) + hud.ass (subtitle HUD)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coral_client import CoralClient

IMAGENET_LABEL_URL = (
    "https://raw.githubusercontent.com/google-coral/test_data/"
    "104342d2d3480b3e66203073dac24f4e2dbb4c41/imagenet_labels.txt"
)
IMAGENET_LABEL_SHA256 = (
    "b8aaeb5630c62626a7d124a05c0e14230a7ffdd2136a31d0190a4fb71c1d82f1"
)

VOICE_LABEL_URL = (
    "https://raw.githubusercontent.com/google-coral/project-keyword-spotter/"
    "43a5fd0578c75c9140b4f057de74f2dbac96ceff/config/labels_gc2.raw.txt"
)
VOICE_LABEL_SHA256 = "67e8d86846966e9a2756a03ec86c82447345e1dcfdcbda3c75b0254819159d42"

AUDIO_SR = 16_000


def _load_verified_labels(
    local_path: Path | None, url: str, expected_sha: str, cache_name: str
) -> list[str]:
    if local_path and local_path.is_file():
        raw = local_path.read_bytes()
    else:
        cache = Path("/tmp/opencode") / cache_name
        if (
            cache.is_file()
            and hashlib.sha256(cache.read_bytes()).hexdigest() == expected_sha
        ):
            raw = cache.read_bytes()
        else:
            raw = subprocess.check_output(["curl", "-fsSL", "--retry", "3", url])
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha:
        raise ValueError(
            f"label checksum mismatch: expected {expected_sha}, got {digest}"
        )
    return raw.decode("utf-8").splitlines()


def _probe_media(path: Path) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    )
    info = json.loads(out)
    v_stream = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    a_stream = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if v_stream is None:
        raise ValueError(f"no video stream found in {path}")

    fps_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1"
    num, _, den = fps_str.partition("/")
    fps = float(num) / float(den) if den and float(den) > 0 else float(num)
    duration = float(info["format"].get("duration") or v_stream.get("duration") or 0.0)
    return {
        "path": str(path),
        "duration_sec": round(duration, 4),
        "fps": round(fps, 4),
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "has_audio": a_stream is not None,
        "audio_sample_rate": int(a_stream["sample_rate"]) if a_stream else None,
        "audio_channels": int(a_stream["channels"]) if a_stream else None,
    }


def _decode_video_frames(path: Path, sample_fps: float) -> bytes:
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-vf",
            f"fps={sample_fps},scale=224:224:flags=bilinear",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    stride = 224 * 224 * 3
    n = len(raw) // stride
    if n == 0:
        raise ValueError("decoded 0 video frames")
    return raw[: n * stride]


def _decode_audio_pcm(path: Path) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(AUDIO_SR),
            "-f",
            "f32le",
            "-",
        ]
    )
    return np.frombuffer(raw, dtype="<f4").copy()


def _run_batched(
    coral: CoralClient, model: str, payload: bytes, stride: int, batch_size: int
) -> tuple[bytes, int, list[str], int]:
    total_rows = len(payload) // stride
    out = bytearray()
    tpu_us = 0
    hashes: list[str] = []
    recoveries = 0
    for start in range(0, total_rows, batch_size):
        cnt = min(batch_size, total_rows - start)
        chunk = payload[start * stride : (start + cnt) * stride]
        hdr, res = coral.invoke(model, chunk, count=cnt)
        out.extend(res)
        tpu_us += int(hdr["elapsed_us"])
        hashes.append(hdr["fnv1a64"])
        recoveries = max(recoveries, int(hdr.get("recoveries", 0)))
    return bytes(out), tpu_us, hashes, recoveries


def _analyze_video(
    embeddings_u8: bytes,
    scores_u8: bytes,
    labels: list[str],
    sample_fps: float,
    duration_sec: float,
    cut_threshold: float,
    static_threshold: float,
    redundancy_sim: float,
) -> dict[str, Any]:
    n = len(embeddings_u8) // 1024
    emb = (
        np.frombuffer(embeddings_u8, dtype=np.uint8).reshape(n, 1024).astype(np.float32)
    )
    emb_norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)

    cos_dists = np.zeros(n, dtype=np.float32)
    if n > 1:
        sims = np.sum(emb_norm[1:] * emb_norm[:-1], axis=1)
        cos_dists[1:] = np.clip(1.0 - sims, 0.0, 2.0)

    # Adaptive + floor cut detection with local peak check
    med = float(np.median(cos_dists[1:])) if n > 1 else 0.0
    mad = float(np.median(np.abs(cos_dists[1:] - med))) if n > 1 else 0.0
    adaptive_thr = max(cut_threshold, med + 3.5 * 1.4826 * mad)
    min_shot_frames = max(1, round(1.0 * sample_fps))

    cut_indices: list[int] = []
    last_cut = 0
    for i in range(1, n):
        if cos_dists[i] >= adaptive_thr and (i - last_cut) >= min_shot_frames:
            # Local non-max suppression against immediate neighbors
            left = cos_dists[i - 1] if i > 1 else 0.0
            right = cos_dists[i + 1] if i + 1 < n else 0.0
            if cos_dists[i] >= left and cos_dists[i] >= right:
                cut_indices.append(i)
                last_cut = i

    shot_bounds: list[tuple[int, int]] = []
    start_idx = 0
    for c in cut_indices:
        shot_bounds.append((start_idx, c))
        start_idx = c
    shot_bounds.append((start_idx, n))

    # Rolling intra-shot stasis
    win = max(2, round(2.0 * sample_fps))
    rolling_dist = np.zeros(n, dtype=np.float32)
    for i in range(n):
        lo = max(1, i - win + 1)
        rolling_dist[i] = float(np.mean(cos_dists[lo : i + 1])) if i > 0 else 0.0

    scores = np.frombuffer(scores_u8, dtype=np.uint8).reshape(n, 1001)
    frame_shot_id = np.zeros(n, dtype=np.int32)
    for sid, (a, b) in enumerate(shot_bounds):
        frame_shot_id[a:b] = sid

    frames_out = []
    for i in range(n):
        row = scores[i]
        top3_idx = np.argsort(row)[-3:][::-1]
        probs = row.astype(np.float64) / (float(row.sum()) + 1e-9)
        nz = probs[probs > 0]
        ent = float(-np.sum(nz * np.log(nz)) / math.log(1001)) if len(nz) else 0.0
        frames_out.append(
            {
                "idx": i,
                "t_sec": round(i / sample_fps, 3),
                "shot_id": int(frame_shot_id[i]),
                "embed_cos_dist_prev": round(float(cos_dists[i]), 5),
                "rolling_static_dist": round(float(rolling_dist[i]), 5),
                "is_static": bool(rolling_dist[i] < static_threshold and i > 0),
                "top_labels": [
                    {
                        "id": int(idx),
                        "label": labels[int(idx)],
                        "score": int(row[int(idx)]),
                        "prob": round(int(row[int(idx)]) / 255.0, 4),
                    }
                    for idx in top3_idx
                ],
                "label_entropy": round(ent, 4),
            }
        )

    shots_out = []
    centroids: list[np.ndarray] = []
    for sid, (a, b) in enumerate(shot_bounds):
        shot_emb = emb_norm[a:b]
        centroid = shot_emb.mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-9
        sims_to_c = shot_emb @ centroid
        medoid_local = int(np.argmax(sims_to_c))
        medoid_idx = a + medoid_local

        mean_scores = scores[a:b].mean(axis=0)
        top_id = int(np.argmax(mean_scores))
        primary_prob = float(mean_scores[top_id] / 255.0)
        static_ratio = float(np.mean([frames_out[k]["is_static"] for k in range(a, b)]))

        redundant_of = None
        for prev_id, prev_c in enumerate(centroids):
            if float(centroid @ prev_c) >= redundancy_sim:
                redundant_of = prev_id
                break
        centroids.append(centroid)

        t_start = a / sample_fps
        t_end = min(duration_sec, b / sample_fps)
        shots_out.append(
            {
                "shot_id": sid,
                "start_sec": round(t_start, 3),
                "end_sec": round(t_end, 3),
                "duration_sec": round(max(0.0, t_end - t_start), 3),
                "medoid_t_sec": round(medoid_idx / sample_fps, 3),
                "primary_label": labels[top_id],
                "primary_label_id": top_id,
                "primary_prob": round(primary_prob, 4),
                "static_ratio": round(static_ratio, 3),
                "redundant_of_shot": redundant_of,
                "cut_distance": round(float(cos_dists[a]), 5),
            }
        )

    return {
        "sample_fps": sample_fps,
        "adaptive_cut_threshold": round(adaptive_thr, 5),
        "detected_cuts_sec": [round(c / sample_fps, 3) for c in cut_indices],
        "frames": frames_out,
        "shots": shots_out,
    }


def _htk_mel_matrix(
    num_mel_bins: int, num_spec_bins: int, sr: int, low_hz: float, high_hz: float
) -> np.ndarray:
    def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
        return 1127.0 * np.log(1.0 + np.asarray(hz) / 700.0)

    bins_hz = np.linspace(0.0, sr / 2.0, num_spec_bins)
    bins_mel = hz_to_mel(bins_hz)
    edges_mel = np.linspace(hz_to_mel(low_hz), hz_to_mel(high_hz), num_mel_bins + 2)
    mat = np.zeros((num_spec_bins, num_mel_bins), dtype=np.float32)
    for i in range(num_mel_bins):
        lo, mid, hi = edges_mel[i : i + 3]
        up = (bins_mel - lo) / (mid - lo)
        down = (hi - bins_mel) / (hi - mid)
        mat[:, i] = np.maximum(0.0, np.minimum(up, down))
    mat[0, :] = 0.0
    return mat


def _build_coral_audio_filterbank(seed: int = 2026) -> np.ndarray:
    """Build structured 2688x2688 int8 matrix W[out, in] for 10-frame STFT patches.

    Input layout (2688 bytes): 10 consecutive STFT frames x 257 bins (= 2570) + 118 zero pad.
    Output rows:
      0..128:    128-band Mel filterbank averaged over the 10-frame (100 ms) window
      128..256:  128-band temporal onset / delta filters (late frames - early frames)
      256..512:  256 speech-formant & harmonic sub-band detectors (250-3800 Hz)
      512..2688: 2176-D seeded sparse orthogonal acoustic embedding projection
    """
    n = 2688
    w = np.zeros((n, n), dtype=np.int8)
    mel128 = _htk_mel_matrix(128, 257, AUDIO_SR, 60.0, 7600.0)  # (257, 128)

    # 1) Mel filterbank rows 0..128
    mel_q = np.clip(np.rint(mel128.T * 6.0), -8, 8).astype(np.int8)  # (128, 257)
    for f in range(10):
        w[0:128, f * 257 : (f + 1) * 257] = mel_q

    # 2) Temporal onset delta filters rows 128..256 ([-1,-1,-1,0,0,0,0,+1,+1,+1])
    delta_t = [-1, -1, -1, 0, 0, 0, 0, 1, 1, 1]
    for f, coeff in enumerate(delta_t):
        if coeff != 0:
            w[128:256, f * 257 : (f + 1) * 257] = (mel_q * coeff).astype(np.int8)

    # 3) Speech-formant band filters rows 256..512
    freqs = np.linspace(0.0, AUDIO_SR / 2.0, 257)
    formant_centers = np.linspace(250.0, 3800.0, 256)
    for idx, center in enumerate(formant_centers):
        band = np.exp(-0.5 * ((freqs - center) / 140.0) ** 2)
        bq = np.clip(np.rint(band * 5.0), -8, 8).astype(np.int8)
        for f in range(10):
            w[256 + idx, f * 257 : (f + 1) * 257] = bq

    # 4) Seeded dense acoustic embedding rows 512..2688 (kept small to avoid saturation)
    rng = np.random.default_rng(seed)
    w[512:2688, :2570] = rng.integers(-3, 4, size=(2176, 2570), dtype=np.int8)
    return w


def _analyze_audio(
    pcm: np.ndarray,
    coral: CoralClient,
    audio_coral_mode: str,
    silence_db: float,
    min_silence_sec: float,
    verify_parity_rows: int,
    voice_labels: list[str] | None,
    batch_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n_fft = 512
    hop = 160  # 10 ms at 16 kHz -> 100 STFT frames/s
    if len(pcm) < n_fft:
        pcm = np.pad(pcm, (0, n_fft - len(pcm)))

    num_frames = 1 + (len(pcm) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + np.arange(num_frames)[:, None] * hop
    frames = pcm[idx]
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float32) / n_fft)
    mag = np.abs(np.fft.rfft(frames * hann, n=n_fft, axis=1)).astype(
        np.float32
    )  # (F, 257)
    log_mag = np.log1p(mag)

    # Half-wave rectified spectral flux on 10 ms grid
    flux_10ms = np.zeros(num_frames, dtype=np.float32)
    if num_frames > 1:
        diff = np.maximum(0.0, log_mag[1:] - log_mag[:-1])
        flux_10ms[1:] = diff.sum(axis=1)

    # Aggregate into 100 ms ticks (10 STFT frames per tick)
    num_ticks = max(1, num_frames // 10)
    freqs = np.linspace(0.0, AUDIO_SR / 2.0, 257)
    low_m = (freqs >= 20.0) & (freqs < 250.0)
    mid_m = (freqs >= 250.0) & (freqs < 3400.0)
    high_m = freqs >= 3400.0

    rms_db = np.zeros(num_ticks, dtype=np.float32)
    flux_tick = np.zeros(num_ticks, dtype=np.float32)
    centroid_hz = np.zeros(num_ticks, dtype=np.float32)
    flatness = np.zeros(num_ticks, dtype=np.float32)
    bands = np.zeros((num_ticks, 3), dtype=np.float32)

    for k in range(num_ticks):
        s0 = k * 10 * hop
        s1 = min(len(pcm), (k + 1) * 10 * hop)
        seg = pcm[s0:s1]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        rms_db[k] = float(20.0 * math.log10(max(rms, 1e-6)))
        flux_tick[k] = float(np.max(flux_10ms[k * 10 : (k + 1) * 10]))

        spec = mag[k * 10 : (k + 1) * 10].mean(axis=0)
        pwr = spec * spec
        tot = float(pwr.sum()) + 1e-12
        bands[k, 0] = float(pwr[low_m].sum() / tot)
        bands[k, 1] = float(pwr[mid_m].sum() / tot)
        bands[k, 2] = float(pwr[high_m].sum() / tot)
        centroid_hz[k] = float((freqs * spec).sum() / (spec.sum() + 1e-9))
        geo = float(np.exp(np.mean(np.log(spec + 1e-9))))
        flatness[k] = float(geo / (float(np.mean(spec)) + 1e-9))

    # Hysteresis silence detection
    open_db = silence_db + 6.0
    is_silent_raw = np.zeros(num_ticks, dtype=bool)
    silent = bool(rms_db[0] < silence_db)
    for k in range(num_ticks):
        if silent and rms_db[k] >= open_db:
            silent = False
        elif not silent and rms_db[k] < silence_db:
            silent = True
        is_silent_raw[k] = silent

    min_sil_ticks = max(1, round(min_silence_sec / 0.1))
    silence_segments: list[dict[str, Any]] = []
    is_silent = np.zeros(num_ticks, dtype=bool)
    k = 0
    while k < num_ticks:
        if is_silent_raw[k]:
            j = k
            while j < num_ticks and is_silent_raw[j]:
                j += 1
            if (j - k) >= min_sil_ticks:
                is_silent[k:j] = True
                silence_segments.append(
                    {
                        "start_sec": round(k * 0.1, 3),
                        "end_sec": round(j * 0.1, 3),
                        "duration_sec": round((j - k) * 0.1, 3),
                        "mean_dbfs": round(float(rms_db[k:j].mean()), 2),
                    }
                )
            k = j
        else:
            k += 1

    # Onset / beat detection on 10 ms flux curve
    med_f = float(np.median(flux_10ms))
    mad_f = float(np.median(np.abs(flux_10ms - med_f)))
    onset_thr = max(15.0, med_f + 4.5 * 1.4826 * mad_f, 0.25 * float(np.max(flux_10ms)))
    onsets_sec: list[float] = []
    last_on = -20  # >= 200 ms refractory period
    for i in range(1, num_frames - 1):
        if (
            flux_10ms[i] >= onset_thr
            and flux_10ms[i] >= flux_10ms[i - 1]
            and flux_10ms[i] > flux_10ms[i + 1]
            and (i - last_on) >= 20
        ):
            onsets_sec.append(round(i * 0.01, 3))
            last_on = i

    # Estimate BPM from inter-onset intervals (60..180 BPM range)
    estimated_bpm = None
    if len(onsets_sec) >= 3:
        iois = np.diff(onsets_sec)
        valid = iois[(iois >= 0.30) & (iois <= 1.20)]
        if len(valid) >= 2:
            estimated_bpm = round(60.0 / float(np.median(valid)), 2)

    coral_model_stats: list[dict[str, Any]] = []
    coral_dense_metrics: list[dict[str, float]] | None = None
    voice_windows: list[dict[str, Any]] = []

    # Optional Coral Audio Pass 3A: Dense 2688x2688 quantized spectral filterbank
    if audio_coral_mode in ("dense-proj", "both"):
        w_i8 = _build_coral_audio_filterbank()
        w_wire = (w_i8.astype(np.int16) + 128).astype(np.uint8).tobytes()
        load_hdr = coral.load_dense_weights("coral_audio_proj", w_wire)

        patches = np.zeros((num_ticks, 2688), dtype=np.int8)
        for k in range(num_ticks):
            flat = log_mag[k * 10 : (k + 1) * 10].reshape(-1)  # 2570 floats
            # Scale gently to [-16, 16] so dot products stay well inside int8 dynamic range
            scaled = np.clip(np.rint((flat - flat.mean()) * 4.0), -16, 16).astype(
                np.int8
            )
            patches[k, :2570] = scaled

        x_wire = (patches.astype(np.int16) + 128).astype(np.uint8).tobytes()
        y_wire, tpu_us, hashes, recs = _run_batched(
            coral, "coral_audio_proj", x_wire, 2688, min(batch_size, 64)
        )
        y_u8 = np.frombuffer(y_wire, dtype=np.uint8).reshape(num_ticks, 2688)
        y_i8 = (y_u8.astype(np.int16) - 128).astype(np.int8)

        # Bit-exact CPU int32 parity check on spot-checked rows!
        check_n = min(verify_parity_rows, num_ticks)
        mismatch_bytes = 0
        checked_bytes = 0
        if check_n > 0:
            step = max(1, num_ticks // check_n)
            sel_idx = list(range(0, num_ticks, step))[:check_n]
            acc = patches[sel_idx].astype(np.int32) @ w_i8.astype(np.int32).T
            expected_u8 = (
                np.rint(acc / 127.0).clip(-128, 127).astype(np.int16) + 128
            ).astype(np.uint8)
            mismatch_bytes = int(np.sum(y_u8[sel_idx] != expected_u8))
            checked_bytes = int(expected_u8.size)

        # Extract acoustic features from Coral Dense output
        ac_emb = y_i8[:, 512:2688].astype(np.float32)
        ac_norm = ac_emb / (np.linalg.norm(ac_emb, axis=1, keepdims=True) + 1e-9)
        coral_dense_metrics = []
        for k in range(num_ticks):
            onset_e = float(np.mean(np.abs(y_i8[k, 128:256])) / 127.0)
            formant_e = float(np.mean(np.abs(y_i8[k, 256:512])) / 127.0)
            novelty = float(1.0 - (ac_norm[k] @ ac_norm[k - 1])) if k > 0 else 0.0
            coral_dense_metrics.append(
                {
                    "onset_energy": round(onset_e, 4),
                    "formant_energy": round(formant_e, 4),
                    "acoustic_novelty": round(max(0.0, novelty), 4),
                }
            )

        coral_model_stats.append(
            {
                "role": "audio_dense_filterbank",
                "model": "coral_audio_proj (dense_2688)",
                "rows": num_ticks,
                "load_ms": round(load_hdr["elapsed_us"] / 1000.0, 2),
                "tpu_ms_total": round(tpu_us / 1000.0, 2),
                "tpu_ms_per_row": round(tpu_us / (1000.0 * num_ticks), 3),
                "parity_checked_bytes": checked_bytes,
                "parity_mismatch_bytes": mismatch_bytes,
                "recoveries": recs,
                "batch_hashes": hashes[:2],
            }
        )

    # Optional Coral Audio Pass 3B: voice_commands_v0.8 EdgeTPU log-mel spectrogram model
    if audio_coral_mode in ("voice-commands", "both"):
        # Compute 32-bin HTK log-mel spectrogram matching project-keyword-spotter
        win_len = round(0.025 * AUDIO_SR)  # 400 samples
        hop_len = round(0.010 * AUDIO_SR)  # 160 samples
        fft_len = 512
        mel32 = _htk_mel_matrix(32, fft_len // 2 + 1, AUDIO_SR, 60.0, 3800.0)
        n_spec = max(198, 1 + max(0, len(pcm) - win_len) // hop_len)
        padded_pcm = pcm
        needed = win_len + (n_spec - 1) * hop_len
        if len(padded_pcm) < needed:
            padded_pcm = np.pad(padded_pcm, (0, needed - len(padded_pcm)))
        s_idx = np.arange(win_len)[None, :] + np.arange(n_spec)[:, None] * hop_len
        s_hann = 0.5 - 0.5 * np.cos(
            2.0 * np.pi * np.arange(win_len, dtype=np.float32) / win_len
        )
        s_mag = np.abs(np.fft.rfft(padded_pcm[s_idx] * s_hann, n=fft_len, axis=1))
        log_mel = 30.0 * (np.log(s_mag @ mel32 + 1e-3) - math.log(1e-3))
        log_mel_u8 = np.clip(np.rint(log_mel), 0, 255).astype(np.uint8)

        # Slide 198-frame (~2.0 s) windows with 100-frame (1.0 s) hop
        win_starts = list(range(0, max(1, n_spec - 198 + 1), 100))
        vc_payload = b"".join(log_mel_u8[s : s + 198].tobytes() for s in win_starts)
        sel_vc = coral.select("voice_commands")
        vc_out, vc_us, vc_hashes, vc_recs = _run_batched(
            coral, "voice_commands", vc_payload, 6336, 16
        )
        vc_arr = np.frombuffer(vc_out, dtype=np.uint8).reshape(len(win_starts), 149)
        for i, s in enumerate(win_starts):
            row = vc_arr[i]
            top_idx = int(np.argmax(row))
            if top_idx == 0:
                lbl = "_background_/_negative_"
            elif voice_labels and (top_idx - 1) < len(voice_labels):
                lbl = voice_labels[top_idx - 1]
            else:
                lbl = f"class_{top_idx}"
            voice_windows.append(
                {
                    "start_sec": round(s * 0.01, 2),
                    "end_sec": round((s + 198) * 0.01, 2),
                    "top_class_id": top_idx,
                    "top_label": lbl,
                    "confidence": round(int(row[top_idx]) / 255.0, 4),
                }
            )
        coral_model_stats.append(
            {
                "role": "audio_voice_commands",
                "model": "voice_commands (v0.8)",
                "rows": len(win_starts),
                "select_ms": round(sel_vc["elapsed_us"] / 1000.0, 2),
                "tpu_ms_total": round(vc_us / 1000.0, 2),
                "tpu_ms_per_window": round(vc_us / (1000.0 * len(win_starts)), 3),
                "recoveries": vc_recs,
                "batch_hashes": vc_hashes[:2],
            }
        )

    onset_set = {round(t / 0.1) for t in onsets_sec}
    ticks = []
    for k in range(num_ticks):
        entry: dict[str, Any] = {
            "t_sec": round(k * 0.1, 2),
            "rms_dbfs": round(float(rms_db[k]), 2),
            "is_silent": bool(is_silent[k]),
            "spectral_flux": round(float(flux_tick[k]), 3),
            "is_onset": k in onset_set,
            "centroid_hz": round(float(centroid_hz[k]), 1),
            "flatness": round(float(flatness[k]), 4),
            "bands": {
                "low": round(float(bands[k, 0]), 3),
                "mid": round(float(bands[k, 1]), 3),
                "high": round(float(bands[k, 2]), 3),
            },
        }
        if coral_dense_metrics is not None:
            entry["coral_audio"] = coral_dense_metrics[k]
        ticks.append(entry)

    return (
        {
            "estimated_bpm": estimated_bpm,
            "onsets_sec": onsets_sec,
            "silence_segments": silence_segments,
            "voice_command_windows": voice_windows,
            "ticks_100ms": ticks,
        },
        coral_model_stats,
    )


def _build_edit_plan(
    duration_sec: float,
    video: dict[str, Any],
    audio: dict[str, Any] | None,
    edit_mode: str,
    keep_ratio: float,
    target_duration: float | None,
    min_clip_sec: float,
    xfade_sec: float,
) -> dict[str, Any]:
    silences = audio["silence_segments"] if audio else []
    shots = video["shots"]

    # Step 1: start with active intervals by subtracting silent spans
    active: list[tuple[float, float]] = [(0.0, duration_sec)]
    for sil in silences:
        s0, s1 = float(sil["start_sec"]), float(sil["end_sec"])
        updated = []
        for a, b in active:
            if s1 <= a or s0 >= b:
                updated.append((a, b))
            else:
                if s0 > a + 0.15:
                    updated.append((a, s0))
                if s1 < b - 0.15:
                    updated.append((s1, b))
        active = updated

    # Compute shot importance scores from visual novelty + semantic confidence + audio energy
    ticks = audio["ticks_100ms"] if audio else []
    for sh in shots:
        s0, s1 = sh["start_sec"], sh["end_sec"]
        shot_ticks = [t for t in ticks if s0 <= t["t_sec"] < s1]
        mean_db = (
            float(np.mean([t["rms_dbfs"] for t in shot_ticks])) if shot_ticks else -20.0
        )
        onset_rate = (
            float(np.mean([1.0 if t["is_onset"] else 0.0 for t in shot_ticks]))
            if shot_ticks
            else 0.0
        )
        norm_db = max(0.0, min(1.0, (mean_db + 50.0) / 40.0))
        score = (
            0.35 * min(1.0, sh["cut_distance"] * 2.0)
            + 0.25 * sh["primary_prob"]
            + 0.25 * norm_db
            + 0.15 * min(1.0, onset_rate * 4.0)
            - (0.30 if sh["redundant_of_shot"] is not None else 0.0)
        )
        sh["importance_score"] = round(max(0.0, min(1.0, score)), 4)

    kept: list[dict[str, Any]] = []
    if edit_mode == "trim-silence":
        raw_spans = [(a, b, "active_audio") for a, b in active if (b - a) >= 0.35]
    else:
        # Highlight mode: trim each non-silent shot to a tight high-energy sub-clip
        goal = (
            target_duration
            if target_duration is not None
            else max(3.0, duration_sec * keep_ratio)
        )
        per_shot_budget = max(min_clip_sec, goal / max(1, len(shots)))
        raw_spans = []
        for sh in shots:
            # Find active audio pieces inside this shot
            pieces = []
            for a, b in active:
                lo, hi = max(a, sh["start_sec"]), min(b, sh["end_sec"])
                if hi - lo >= 0.45:
                    pieces.append((lo, hi))
            if not pieces:
                continue
            # Pick longest active piece and trim around best window
            lo, hi = max(pieces, key=lambda p: p[1] - p[0])
            if hi - lo > per_shot_budget:
                hi = lo + per_shot_budget
            raw_spans.append((lo, hi, f"highlight:{sh['primary_label']}"))

    if not raw_spans:
        raw_spans = [(0.0, duration_sec, "fallback_full")]

    # Map output timeline accounting for crossfades
    out_cursor = 0.0
    for idx, (s0, s1, reason) in enumerate(raw_spans):
        dur = s1 - s0
        eff_xfade = xfade_sec if idx > 0 and dur > xfade_sec * 2.5 else 0.0
        out_start = out_cursor - eff_xfade if idx > 0 else 0.0
        out_end = out_start + dur
        overlapping_shots = [
            sh["shot_id"] for sh in shots if sh["end_sec"] > s0 and sh["start_sec"] < s1
        ]
        primary_label = (
            shots[overlapping_shots[0]]["primary_label"]
            if overlapping_shots
            else "unknown"
        )
        kept.append(
            {
                "out_idx": idx,
                "src_start_sec": round(s0, 3),
                "src_end_sec": round(s1, 3),
                "duration_sec": round(dur, 3),
                "out_start_sec": round(out_start, 3),
                "out_end_sec": round(out_end, 3),
                "shot_ids": overlapping_shots,
                "primary_label": primary_label,
                "reason": reason,
            }
        )
        out_cursor = out_end

    dropped = [
        {
            "src_start_sec": sil["start_sec"],
            "src_end_sec": sil["end_sec"],
            "reason": "silent_gap",
        }
        for sil in silences
    ]

    actual_dur = kept[-1]["out_end_sec"] if kept else 0.0
    return {
        "edit_mode": edit_mode,
        "xfade_sec": xfade_sec,
        "source_duration_sec": round(duration_sec, 3),
        "actual_duration_sec": round(actual_dur, 3),
        "compression_ratio": round(actual_dur / max(duration_sec, 1e-6), 4),
        "kept_segments": kept,
        "dropped_segments": dropped,
    }


def _ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60.0
    return f"{h}:{m:02d}:{s:05.2f}"


def _write_hud_ass(
    path: Path,
    edit_plan: dict[str, Any],
    video: dict[str, Any],
    audio: dict[str, Any] | None,
    width: int,
    height: int,
) -> None:
    bpm = audio["estimated_bpm"] if audio and audio.get("estimated_bpm") else None
    bpm_str = f"{bpm:.0f} BPM" if bpm else "-- BPM"
    shots_by_id = {s["shot_id"]: s for s in video["shots"]}

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: HUD,DejaVu Sans Mono,22,&H00FFFFFF,&H0000FFFF,&H00101010,&H80000000,1,0,0,0,100,100,0,0,1,2,0,7,28,28,22,1",
        "Style: Sub,DejaVu Sans Mono,18,&H0066FFCC,&H0000FFFF,&H00101010,&H80000000,0,0,0,0,100,100,0,0,1,1.5,0,1,28,28,22,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for seg in edit_plan["kept_segments"]:
        s0, s1 = seg["src_start_sec"], seg["src_end_sec"]
        o0, o1 = seg["out_start_sec"], seg["out_end_sec"]
        # Split HUD events by shots overlapping this kept segment
        sub_shots = [shots_by_id[sid] for sid in seg["shot_ids"] if sid in shots_by_id]
        if not sub_shots:
            lines.append(
                f"Dialogue: 0,{_ass_time(o0)},{_ass_time(o1)},HUD,,0,0,0,,CORAL-TPU | SEG #{seg['out_idx']} | {seg['primary_label']}"
            )
            continue
        for sh in sub_shots:
            lo = max(s0, sh["start_sec"])
            hi = min(s1, sh["end_sec"])
            if hi <= lo:
                continue
            ev_s = o0 + (lo - s0)
            ev_e = o0 + (hi - s0)
            label = sh["primary_label"].split(",")[0]
            top_txt = (
                f"CORAL-TPU | SHOT #{sh['shot_id']:02d} [{lo:04.1f}s-{hi:04.1f}s] | "
                f"SCENE: {label} ({sh['primary_prob'] * 100:.0f}%) | {bpm_str}"
            )
            bot_txt = (
                f"EDIT: {edit_plan['edit_mode']} | CUT_DIST={sh['cut_distance']:.2f} | "
                f"SCORE={sh.get('importance_score', 0):.2f}"
            )
            lines.append(
                f"Dialogue: 0,{_ass_time(ev_s)},{_ass_time(ev_e)},HUD,,0,0,0,,{top_txt}"
            )
            lines.append(
                f"Dialogue: 0,{_ass_time(ev_s)},{_ass_time(ev_e)},Sub,,0,0,0,,{bot_txt}"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_edl(path: Path, edit_plan: dict[str, Any], title: str) -> None:
    def tc(sec: float) -> str:
        frames = round(sec * 30)
        ff = frames % 30
        ss = (frames // 30) % 60
        mm = (frames // 1800) % 60
        hh = frames // 108000
        return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"

    lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    for i, seg in enumerate(edit_plan["kept_segments"], start=1):
        lines.append(
            f"{i:03d}  AX       AA/V  C        "
            f"{tc(seg['src_start_sec'])} {tc(seg['src_end_sec'])} "
            f"{tc(seg['out_start_sec'])} {tc(seg['out_end_sec'])}"
        )
        lines.append(f"* CORAL_SCENE: {seg['primary_label']} ({seg['reason']})")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render_edit(
    src_path: Path,
    out_video: Path,
    hud_ass: Path | None,
    edit_plan: dict[str, Any],
    source_info: dict[str, Any],
    loudnorm_i: float,
    crf: int,
) -> dict[str, Any]:
    segs = edit_plan["kept_segments"]
    xfade = float(edit_plan["xfade_sec"])
    has_audio = bool(source_info["has_audio"])

    def build_audio_chain() -> tuple[list[str], str]:
        parts = []
        for i, seg in enumerate(segs):
            parts.append(
                f"[0:a]atrim=start={seg['src_start_sec']}:end={seg['src_end_sec']},"
                f"asetpts=PTS-STARTPTS[a{i}]"
            )
        if len(segs) == 1:
            return parts, "[a0]"
        if xfade > 0.0:
            cur = "[a0]"
            for i in range(1, len(segs)):
                nxt = f"[ax{i}]"
                parts.append(f"{cur}[a{i}]acrossfade=d={xfade}:c1=tri:c2=tri{nxt}")
                cur = nxt
            return parts, cur
        joined = "".join(f"[a{i}]" for i in range(len(segs)))
        parts.append(f"{joined}concat=n={len(segs)}:v=0:a=1[acat]")
        return parts, "[acat]"

    loudnorm_info: dict[str, Any] = {}
    audio_norm_filter = ""
    if has_audio:
        # Pass 1: measure EBU R128 loudness on edited audio
        a_parts, a_last = build_audio_chain()
        a_parts.append(
            f"{a_last}loudnorm=I={loudnorm_i}:TP=-1.5:LRA=11:print_format=json[anull]"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".ffm", delete=False) as tf:
            tf.write(";\n".join(a_parts))
            p1_script = tf.name
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-i",
                    str(src_path),
                    "-/filter_complex",
                    p1_script,
                    "-map",
                    "[anull]",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            m = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", proc.stderr)
            if m:
                meas = json.loads(m.group(0))
                loudnorm_info = {
                    "target_i": loudnorm_i,
                    "input_i": float(meas["input_i"]),
                    "input_tp": float(meas["input_tp"]),
                    "input_lra": float(meas["input_lra"]),
                    "input_thresh": float(meas["input_thresh"]),
                    "target_offset": float(meas["target_offset"]),
                }
                audio_norm_filter = (
                    f"loudnorm=I={loudnorm_i}:TP=-1.5:LRA=11:linear=true:"
                    f"measured_I={meas['input_i']}:measured_TP={meas['input_tp']}:"
                    f"measured_LRA={meas['input_lra']}:measured_thresh={meas['input_thresh']}:"
                    f"offset={meas['target_offset']}"
                )
            else:
                audio_norm_filter = f"loudnorm=I={loudnorm_i}:TP=-1.5:LRA=11"
        finally:
            Path(p1_script).unlink(missing_ok=True)

    # Pass 2: render video + HUD + audio
    v_parts = []
    for i, seg in enumerate(segs):
        v_parts.append(
            f"[0:v]trim=start={seg['src_start_sec']}:end={seg['src_end_sec']},"
            f"setpts=PTS-STARTPTS,fps=30,format=yuv420p[v{i}]"
        )
    if len(segs) == 1:
        v_last = "[v0]"
    elif xfade > 0.0:
        cur = "[v0]"
        offset = segs[0]["duration_sec"] - xfade
        for i in range(1, len(segs)):
            nxt = f"[vx{i}]"
            v_parts.append(
                f"{cur}[v{i}]xfade=transition=fade:duration={xfade}:offset={offset:.3f}{nxt}"
            )
            cur = nxt
            offset += segs[i]["duration_sec"] - xfade
        v_last = cur
    else:
        joined = "".join(f"[v{i}]" for i in range(len(segs)))
        v_parts.append(f"{joined}concat=n={len(segs)}:v=1:a=0[vcat]")
        v_last = "[vcat]"

    if hud_ass is not None:
        esc = str(hud_ass).replace("\\", "/").replace(":", "\\:")
        v_parts.append(
            f"{v_last}drawbox=x=16:y=12:w=iw-32:h=44:color=black@0.58:t=fill,"
            f"drawbox=x=16:y=ih-52:w=iw-32:h=38:color=black@0.52:t=fill,"
            f"ass='{esc}'[vout]"
        )
    else:
        v_parts.append(f"{v_last}null[vout]")

    full_parts = list(v_parts)
    if has_audio:
        a_parts, a_last = build_audio_chain()
        full_parts.extend(a_parts)
        full_parts.append(f"{a_last}{audio_norm_filter}[aout]")

    with tempfile.NamedTemporaryFile("w", suffix=".ffm", delete=False) as tf:
        tf.write(";\n".join(full_parts))
        p2_script = tf.name
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(src_path),
            "-/filter_complex",
            p2_script,
            "-map",
            "[vout]",
        ]
        if has_audio:
            cmd += ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_video),
        ]
        subprocess.run(cmd, check=True)
    finally:
        Path(p2_script).unlink(missing_ok=True)

    return loudnorm_info


def _render_storyboard(
    src_path: Path, storyboard_path: Path, shots: list[dict[str, Any]], cols: int
) -> None:
    if not shots:
        return
    cols = max(1, min(cols, len(shots)))
    rows = math.ceil(len(shots) / cols)
    font = "/usr/share/fonts/liberation/LiberationMono-Regular.ttf"
    font_opt = f"fontfile={font}:" if Path(font).is_file() else ""

    with tempfile.TemporaryDirectory(prefix="coral-sb-") as tmp:
        tmp_dir = Path(tmp)
        tile_inputs: list[Path] = []
        for idx, sh in enumerate(shots):
            kf = tmp_dir / f"kf_{idx:03d}.png"
            label = sh["primary_label"].split(",")[0].replace(":", " ").replace("'", "")
            caption = (
                f"#{sh['shot_id']} {sh['start_sec']:.1f}-{sh['end_sec']:.1f}s "
                f"{label} ({sh['primary_prob'] * 100:.0f}%)"
            )
            vf = (
                "scale=320:180:force_original_aspect_ratio=decrease,"
                "pad=320:180:(ow-iw)/2:(oh-ih)/2:black,"
                "drawbox=x=0:y=ih-30:w=iw:h=30:color=black@0.75:t=fill,"
                f"drawtext={font_opt}expansion=none:text='{caption}':x=6:y=h-22:fontsize=12:fontcolor=white"
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-nostdin",
                    "-ss",
                    f"{sh['medoid_t_sec']:.3f}",
                    "-i",
                    str(src_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    vf,
                    str(kf),
                ],
                check=True,
            )
            tile_inputs.append(kf)

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(tmp_dir / "kf_%03d.png"),
                "-vf",
                f"tile={cols}x{rows}:padding=6:margin=8:color=0x141414",
                "-frames:v",
                "1",
                str(storyboard_path),
            ],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input media file")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--pi-host", default=os.environ.get("PI_HOST", "dsh-pi"))
    parser.add_argument(
        "--tcp", help="Connect to TCP coral-worker HOST:PORT instead of SSH stdio"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sample-fps", type=float, default=2.0)
    parser.add_argument("--cut-threshold", type=float, default=0.22)
    parser.add_argument("--static-threshold", type=float, default=0.035)
    parser.add_argument("--redundancy-sim", type=float, default=0.92)
    parser.add_argument(
        "--audio-coral",
        choices=["none", "dense-proj", "voice-commands", "both"],
        default="both",
    )
    parser.add_argument("--silence-db", type=float, default=-38.0)
    parser.add_argument("--min-silence-sec", type=float, default=0.5)
    parser.add_argument("--verify-coral-parity", type=int, default=4)
    parser.add_argument(
        "--edit-mode", choices=["trim-silence", "highlight"], default="trim-silence"
    )
    parser.add_argument("--keep-ratio", type=float, default=0.65)
    parser.add_argument("--target-duration", type=float, default=None)
    parser.add_argument("--min-clip-sec", type=float, default=1.5)
    parser.add_argument("--xfade-sec", type=float, default=0.0)
    parser.add_argument("--loudnorm-i", type=float, default=-16.0)
    parser.add_argument("--no-hud", action="store_true")
    parser.add_argument("--storyboard-cols", type=int, default=5)
    parser.add_argument("--crf", type=int, default=19)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--voice-labels", type=Path, default=None)
    args = parser.parse_args()

    t_wall0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_info = _probe_media(args.input)
    imagenet_labels = _load_verified_labels(
        args.labels, IMAGENET_LABEL_URL, IMAGENET_LABEL_SHA256, "imagenet_labels.txt"
    )
    voice_labels = (
        _load_verified_labels(
            args.voice_labels, VOICE_LABEL_URL, VOICE_LABEL_SHA256, "labels_gc2.raw.txt"
        )
        if args.audio_coral in ("voice-commands", "both")
        else None
    )

    t0 = time.monotonic()
    rgb_bytes = _decode_video_frames(args.input, args.sample_fps)
    frame_count = len(rgb_bytes) // (224 * 224 * 3)
    pcm = _decode_audio_pcm(args.input) if source_info["has_audio"] else None
    t_decode = time.monotonic() - t0

    t_boot0 = time.monotonic()
    if args.tcp:
        host, _, port_s = args.tcp.partition(":")
        client_cm = CoralClient.tcp(host, int(port_s) if port_s else 8787)
        worker_mode = f"tcp:{args.tcp}"
    else:
        client_cm = CoralClient.ssh(args.pi_host)
        worker_mode = f"persistent_ssh_stdio:{args.pi_host}"

    models_used: list[dict[str, Any]] = []
    with client_cm as coral:
        coral.ping()
        t_boot = time.monotonic() - t_boot0

        # Pass 1: MobileNet 1024-D visual embeddings
        t_vid0 = time.monotonic()
        sel_emb = coral.select("mobilenet_v1_224_embed")
        emb_u8, emb_us, emb_hashes, emb_recs = _run_batched(
            coral, "mobilenet_v1_224_embed", rgb_bytes, 150528, args.batch_size
        )
        models_used.append(
            {
                "role": "video_embed",
                "model": "mobilenet_v1_224_embed",
                "rows": frame_count,
                "select_ms": round(sel_emb["elapsed_us"] / 1000.0, 2),
                "tpu_ms_total": round(emb_us / 1000.0, 2),
                "tpu_ms_per_frame": round(emb_us / (1000.0 * frame_count), 3),
                "recoveries": emb_recs,
                "batch_hashes": emb_hashes[:2],
            }
        )

        # Pass 2: MobileNet 1001-class visual classification
        sel_cls = coral.select("mobilenet_v1_224")
        cls_u8, cls_us, cls_hashes, cls_recs = _run_batched(
            coral, "mobilenet_v1_224", rgb_bytes, 150528, args.batch_size
        )
        models_used.append(
            {
                "role": "video_classify",
                "model": "mobilenet_v1_224",
                "rows": frame_count,
                "select_ms": round(sel_cls["elapsed_us"] / 1000.0, 2),
                "tpu_ms_total": round(cls_us / 1000.0, 2),
                "tpu_ms_per_frame": round(cls_us / (1000.0 * frame_count), 3),
                "recoveries": cls_recs,
                "batch_hashes": cls_hashes[:2],
            }
        )
        t_vid = time.monotonic() - t_vid0

        # Pass 3: Audio DSP + optional Coral audio passes
        t_aud0 = time.monotonic()
        audio_report = None
        if pcm is not None:
            audio_report, audio_coral_stats = _analyze_audio(
                pcm,
                coral,
                args.audio_coral,
                args.silence_db,
                args.min_silence_sec,
                args.verify_coral_parity,
                voice_labels,
                args.batch_size,
            )
            models_used.extend(audio_coral_stats)
        t_aud = time.monotonic() - t_aud0
        final_status = coral.status()

    video_report = _analyze_video(
        emb_u8,
        cls_u8,
        imagenet_labels,
        args.sample_fps,
        source_info["duration_sec"],
        args.cut_threshold,
        args.static_threshold,
        args.redundancy_sim,
    )

    edit_plan = _build_edit_plan(
        source_info["duration_sec"],
        video_report,
        audio_report,
        args.edit_mode,
        args.keep_ratio,
        args.target_duration,
        args.min_clip_sec,
        args.xfade_sec,
    )

    t_ren0 = time.monotonic()
    storyboard_path = args.out_dir / "storyboard.png"
    _render_storyboard(
        args.input, storyboard_path, video_report["shots"], args.storyboard_cols
    )

    edl_path = args.out_dir / "cutlist.edl"
    _write_edl(edl_path, edit_plan, args.input.stem)

    outputs: dict[str, Any] = {
        "storyboard": str(storyboard_path),
        "cutlist_edl": str(edl_path),
    }

    if not args.no_render:
        hud_path = None if args.no_hud else (args.out_dir / "hud.ass")
        if hud_path is not None:
            _write_hud_ass(
                hud_path,
                edit_plan,
                video_report,
                audio_report,
                source_info["width"],
                source_info["height"],
            )
            outputs["hud_ass"] = str(hud_path)
        out_video = args.out_dir / "highlight.mp4"
        loudnorm_info = _render_edit(
            args.input,
            out_video,
            hud_path,
            edit_plan,
            source_info,
            args.loudnorm_i,
            args.crf,
        )
        outputs["video"] = str(out_video)
        outputs["loudnorm"] = loudnorm_info
    t_render = time.monotonic() - t_ren0

    report = {
        "schema_version": "1.0.0",
        "engine": {
            "worker_mode": worker_mode,
            "worker_status": final_status,
            "models_used": models_used,
            "timings_sec": {
                "decode": round(t_decode, 3),
                "worker_boot": round(t_boot, 3),
                "video_tpu": round(t_vid, 3),
                "audio_dsp_and_tpu": round(t_aud, 3),
                "render": round(t_render, 3),
                "total_wall": round(time.monotonic() - t_wall0, 3),
            },
        },
        "source": source_info,
        "video_analysis": video_report,
        "audio_analysis": audio_report,
        "edit_plan": edit_plan,
        "outputs": outputs,
    }
    report_path = args.out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Report:     {report_path}")
    print(f"Storyboard: {storyboard_path}")
    if "video" in outputs:
        print(f"Edited:     {outputs['video']}")
    print(
        f"Shots: {len(video_report['shots'])} | Cuts: {video_report['detected_cuts_sec']} | "
        f"Silences: {len(audio_report['silence_segments']) if audio_report else 0} | "
        f"BPM: {audio_report['estimated_bpm'] if audio_report else None} | "
        f"Duration: {source_info['duration_sec']:.2f}s -> {edit_plan['actual_duration_sec']:.2f}s | "
        f"Wall: {report['engine']['timings_sec']['total_wall']:.2f}s"
    )


if __name__ == "__main__":
    main()
