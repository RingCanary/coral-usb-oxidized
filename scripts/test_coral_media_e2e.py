#!/usr/bin/env -S uv run --no-project --with numpy python
"""End-to-end hardware test for persistent Pi 5 coral_worker + Coral Media Studio."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_synth_test_media import generate_fixture


def _ffprobe_durations(path: Path) -> tuple[float, float]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            str(path),
        ]
    )
    streams = json.loads(out)["streams"]
    v = next(s for s in streams if s["codec_type"] == "video")
    a = next(s for s in streams if s["codec_type"] == "audio")
    return float(v["duration"]), float(a["duration"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir", type=Path, default=Path("/tmp/opencode/coral-e2e")
    )
    parser.add_argument("--pi-host", default=os.environ.get("PI_HOST", "dsh-pi"))
    parser.add_argument("--tcp", help="Test against running TCP coral-worker HOST:PORT")
    args = parser.parse_args()

    fixture_dir = args.work_dir / "fixture"
    cache_dir = Path("/tmp/opencode/coral-assets")
    out_trim = args.work_dir / "out_trim"
    out_hl = args.work_dir / "out_highlight"

    mp4, gt_path = generate_fixture(fixture_dir, cache_dir)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))

    engine_script = Path(__file__).resolve().with_name("coral_media_engine.py")
    common = ["--pi-host", args.pi_host]
    if args.tcp:
        common = ["--tcp", args.tcp]

    # Run 1: trim-silence + all 4 Coral passes + 0.20s crossfade
    subprocess.run(
        [
            sys.executable,
            str(engine_script),
            str(mp4),
            "--out-dir",
            str(out_trim),
            "--audio-coral",
            "both",
            "--edit-mode",
            "trim-silence",
            "--xfade-sec",
            "0.20",
            *common,
        ],
        check=True,
    )

    rep = json.loads((out_trim / "report.json").read_text(encoding="utf-8"))
    st = rep["engine"]["worker_status"]
    assert st["online"] is True
    assert st["recoveries"] == 0, f"expected 0 recoveries, got {st}"
    assert st["model_switches"] == 3, f"expected 3 reset-free switches, got {st}"

    # Verify all 4 Coral passes ran and Dense audio filterbank was bit-exact
    models = {m["role"]: m for m in rep["engine"]["models_used"]}
    assert set(models) == {
        "video_embed",
        "video_classify",
        "audio_dense_filterbank",
        "audio_voice_commands",
    }
    assert models["audio_dense_filterbank"]["parity_checked_bytes"] >= 10_000
    assert models["audio_dense_filterbank"]["parity_mismatch_bytes"] == 0

    # Verify exact scene cuts [3.0, 6.0, 9.0, 12.0] within +-0.5s
    cuts = rep["video_analysis"]["detected_cuts_sec"]
    assert len(cuts) == len(gt["cuts_sec"]), f"cuts mismatch: {cuts}"
    for got, exp in zip(cuts, gt["cuts_sec"], strict=True):
        assert abs(got - exp) <= 0.5, f"cut {got} too far from {exp}"

    # Verify golden classifications on first 3 scenes
    shots = rep["video_analysis"]["shots"]
    assert "macaw" in shots[0]["primary_label"].lower(), shots[0]
    assert "cat" in shots[1]["primary_label"].lower(), shots[1]
    assert (
        "hotdog" in shots[2]["primary_label"].lower()
        or "hot dog" in shots[2]["primary_label"].lower()
    ), shots[2]

    # Verify silence detection [7.5, 8.5] and 120 BPM beats
    silences = rep["audio_analysis"]["silence_segments"]
    assert len(silences) == 1, silences
    assert abs(silences[0]["start_sec"] - 7.5) <= 0.2
    assert abs(silences[0]["end_sec"] - 8.5) <= 0.2
    assert abs(rep["audio_analysis"]["estimated_bpm"] - 120.0) <= 5.0

    # Verify rendered highlight.mp4 duration, A/V sync, and storyboard
    v_dur, a_dur = _ffprobe_durations(out_trim / "highlight.mp4")
    assert abs(v_dur - 13.8) <= 0.15, f"unexpected trimmed duration {v_dur}"
    assert abs(v_dur - a_dur) <= 0.05, f"A/V drift {v_dur} vs {a_dur}"
    assert (out_trim / "storyboard.png").stat().st_size > 20_000
    assert (out_trim / "cutlist.edl").stat().st_size > 50

    # Run 2: highlight mode (target 7.5 s across 5 shots, hard cuts)
    subprocess.run(
        [
            sys.executable,
            str(engine_script),
            str(mp4),
            "--out-dir",
            str(out_hl),
            "--audio-coral",
            "dense-proj",
            "--edit-mode",
            "highlight",
            "--target-duration",
            "7.5",
            "--xfade-sec",
            "0.0",
            *common,
        ],
        check=True,
    )
    hl_v, hl_a = _ffprobe_durations(out_hl / "highlight.mp4")
    assert 6.5 <= hl_v <= 8.5, f"unexpected highlight duration {hl_v}"
    assert abs(hl_v - hl_a) <= 0.05

    print("ALL CORAL MEDIA E2E ASSERTIONS PASSED!")
    print(
        f"  trim-silence: 15.00s -> {v_dur:.2f}s (av_drift={abs(v_dur - a_dur):.3f}s) | "
        f"highlight: 15.00s -> {hl_v:.2f}s | "
        f"dense_audio_parity=0/{models['audio_dense_filterbank']['parity_checked_bytes']} mismatches"
    )


if __name__ == "__main__":
    main()
