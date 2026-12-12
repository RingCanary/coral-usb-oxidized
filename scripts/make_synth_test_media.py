#!/usr/bin/env -S uv run --no-project --with numpy python
"""Generate a deterministic 15 s multi-scene video + audio fixture for Coral media tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

PIN = "104342d2d3480b3e66203073dac24f4e2dbb4c41"
BASE_URL = f"https://raw.githubusercontent.com/google-coral/test_data/{PIN}"

# Pinned public Coral test images (name, filename, expected scene duration)
SCENES = [
    ("parrot", "parrot.jpg", 3.0),
    ("cat", "cat_720p.jpg", 3.0),
    ("hotdog", "hot_dog.jpg", 3.0),
    ("face", "face.jpg", 3.0),
    ("owl", "owl.jpg", 3.0),
]

SAMPLE_RATE = 48_000


def _ensure_asset(cache_dir: Path, filename: str) -> tuple[Path, str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / filename
    if not path.is_file():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "-o",
                str(path),
                f"{BASE_URL}/{filename}",
            ],
            check=True,
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, digest


def _tone(freqs: list[tuple[float, float]], duration: float) -> np.ndarray:
    n = round(SAMPLE_RATE * duration)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = np.zeros(n, dtype=np.float64)
    for freq, gain in freqs:
        sig += gain * np.sin(2.0 * np.pi * freq * t)
    ramp = min(n // 2, int(0.005 * SAMPLE_RATE))
    if ramp > 0:
        env = np.ones(n, dtype=np.float64)
        fade = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp) / ramp))
        env[:ramp] *= fade
        env[-ramp:] *= fade[::-1]
        sig *= env
    return sig


def _build_audio_track() -> np.ndarray:
    # S0 [0.0, 3.0): 440 Hz A4 tone
    s0 = _tone([(440.0, 0.50)], 3.0)
    # S1 [3.0, 6.0): C5 + E5 chord
    s1 = _tone([(523.25, 0.30), (659.25, 0.30)], 3.0)
    # S2 [6.0, 9.0): 659.25 Hz [6.0, 7.5), 1.0 s digital silence [7.5, 8.5), 659.25 Hz [8.5, 9.0)
    s2 = np.concatenate(
        [
            _tone([(659.25, 0.50)], 1.5),
            np.zeros(SAMPLE_RATE, dtype=np.float64),
            _tone([(659.25, 0.50)], 0.5),
        ]
    )
    # S3 [9.0, 12.0): G4 392 Hz tone
    s3 = _tone([(392.0, 0.50)], 3.0)
    # S4 [12.0, 15.0): 6 beat pulses at 120 BPM (0.5 s period: 0.15 s 880 Hz ON, 0.35 s OFF)
    beats = []
    for _ in range(6):
        beats.append(_tone([(880.0, 0.60)], 0.15))
        beats.append(np.zeros(round(0.35 * SAMPLE_RATE), dtype=np.float64))
    s4 = np.concatenate(beats)[: 3 * SAMPLE_RATE]
    mono = np.concatenate([s0, s1, s2, s3, s4])
    return np.clip(mono, -0.99, 0.99)


def generate_fixture(out_dir: Path, cache_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "synth_15s.mp4"
    gt_path = out_dir / "ground_truth.json"

    asset_paths: list[Path] = []
    asset_hashes: dict[str, str] = {}
    for _, filename, _ in SCENES:
        path, digest = _ensure_asset(cache_dir, filename)
        asset_paths.append(path)
        asset_hashes[filename] = digest

    with tempfile.TemporaryDirectory(prefix="coral-synth-") as tmp:
        tmp_dir = Path(tmp)
        wav_path = tmp_dir / "audio_48k.wav"
        mono = _build_audio_track()
        stereo = np.stack([mono, mono], axis=1)
        pcm = (stereo * 32767.0).astype("<i2")
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())

        cmd = ["ffmpeg", "-y", "-v", "error"]
        filter_parts = []
        concat_inputs = []
        for idx, (asset, (_, _, dur)) in enumerate(
            zip(asset_paths, SCENES, strict=True)
        ):
            cmd += [
                "-loop",
                "1",
                "-framerate",
                "30",
                "-t",
                f"{dur:.3f}",
                "-i",
                str(asset),
            ]
            filter_parts.append(
                f"[{idx}:v]scale=1280:720:force_original_aspect_ratio=increase,"
                f"crop=1280:720,setsar=1,format=yuv420p[s{idx}]"
            )
            concat_inputs.append(f"[s{idx}]")

        cmd += ["-i", str(wav_path)]
        filter_parts.append(
            f"{''.join(concat_inputs)}concat=n={len(SCENES)}:v=1:a=0[v]"
        )
        cmd += [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[v]",
            "-map",
            f"{len(SCENES)}:a",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-g",
            "30",
            "-r",
            "30",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-shortest",
            "-movflags",
            "+faststart",
            "-fflags",
            "+bitexact",
            "-map_metadata",
            "-1",
            str(mp4_path),
        ]
        subprocess.run(cmd, check=True)

    ground_truth = {
        "duration_sec": 15.0,
        "cuts_sec": [3.0, 6.0, 9.0, 12.0],
        "silence_sec": [{"start": 7.5, "end": 8.5}],
        "beats_sec": [12.0, 12.5, 13.0, 13.5, 14.0, 14.5],
        "expected_bpm": 120.0,
        "scenes": [
            {
                "id": 0,
                "name": "parrot",
                "start": 0.0,
                "end": 3.0,
                "expected_label_substr": "macaw",
            },
            {
                "id": 1,
                "name": "cat",
                "start": 3.0,
                "end": 6.0,
                "expected_label_substr": "cat",
            },
            {
                "id": 2,
                "name": "hotdog",
                "start": 6.0,
                "end": 9.0,
                "expected_label_substr": "hotdog",
            },
            {
                "id": 3,
                "name": "face",
                "start": 9.0,
                "end": 12.0,
                "expected_label_substr": None,
            },
            {
                "id": 4,
                "name": "owl",
                "start": 12.0,
                "end": 15.0,
                "expected_label_substr": "owl",
            },
        ],
        "asset_sha256": asset_hashes,
    }
    gt_path.write_text(json.dumps(ground_truth, indent=2) + "\n", encoding="utf-8")
    return mp4_path, gt_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("/tmp/opencode/coral-synth")
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("/tmp/opencode/coral-assets")
    )
    args = parser.parse_args()
    mp4, gt = generate_fixture(args.out_dir, args.cache_dir)
    print(f"Generated fixture: {mp4} ({mp4.stat().st_size} bytes)")
    print(f"Ground truth:      {gt}")


if __name__ == "__main__":
    main()
