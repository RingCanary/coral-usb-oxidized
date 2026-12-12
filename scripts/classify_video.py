"""Sample a video locally and classify the frames in one remote Coral job."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

LABEL_URL = (
    "https://raw.githubusercontent.com/google-coral/test_data/"
    "104342d2d3480b3e66203073dac24f4e2dbb4c41/imagenet_labels.txt"
)
LABEL_HASH = "b8aaeb5630c62626a7d124a05c0e14230a7ffdd2136a31d0190a4fb71c1d82f1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--frames", type=int, default=8, help="maximum samples (1-999)")
    parser.add_argument("--fps", type=int, default=1, help="samples per second")
    parser.add_argument(
        "--labels", type=Path, help="local copy of Coral imagenet_labels.txt"
    )
    args = parser.parse_args()
    if not 1 <= args.frames <= 999 or args.fps < 1:
        parser.error("expected 1-999 frames and a positive sample rate")
    labels = (
        args.labels.read_bytes()
        if args.labels
        else subprocess.check_output(["curl", "-fsSL", LABEL_URL])
    )
    if hashlib.sha256(labels).hexdigest() != LABEL_HASH:
        parser.error("unexpected ImageNet labels file")
    names = labels.decode().splitlines()
    rgb = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            args.video,
            "-vf",
            f"fps={args.fps},scale=224:224",
            "-frames:v",
            str(args.frames),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    count, remainder = divmod(len(rgb), 224 * 224 * 3)
    if not count or remainder:
        parser.error("no complete samples; check the video or increase --fps")
    bridge = Path(__file__).resolve().with_name("pi_bridge.sh")
    job = subprocess.run(
        [bridge, "frames", str(count)], input=rgb, capture_output=True, check=False
    )
    if job.returncode:
        sys.stderr.buffer.write(job.stderr)
        sys.exit(job.returncode)
    if len(job.stdout) != count * len(names):
        sys.exit("unexpected number of class scores from Coral")
    for i in range(count):
        scores = job.stdout[i * len(names) : (i + 1) * len(names)]
        top = scores.index(max(scores))
        print(f"{i / args.fps:.3f}s\t{names[top]}\tscore={scores[top]}/256")


if __name__ == "__main__":
    main()
