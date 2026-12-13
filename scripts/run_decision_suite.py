#!/usr/bin/env -S uv run --no-project --with numpy --with tokenizers python
"""Run the Coral decision benchmarks sequentially and compare their reports.

All three runners drive the same Pi 5 Coral USB device, so they must never run
at the same time. This suite executes them one after another, forwards the
shared connection and layer-offload flags, streams their progress, and merges
the JSON reports into a Markdown table plus ``summary.json``.

Example::

    scripts/run_decision_suite.py --sim-coral --only minilm,gemma3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = Path("/tmp/opencode/coral-decision-suite")


@dataclass(frozen=True)
class Benchmark:
    """One decision benchmark runner."""

    name: str
    script: str
    model: str
    layer_flag: str | None = None


BENCHMARKS: tuple[Benchmark, ...] = (
    Benchmark(
        "minilm",
        "scripts/coral_decision_minilm.py",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ),
    Benchmark(
        "colbert",
        "scripts/coral_decision_lfm25_colbert.py",
        "LiquidAI/LFM2.5-ColBERT-350M",
        "--lfm-coral-layers",
    ),
    Benchmark(
        "gemma3",
        "scripts/coral_decision_gemma3.py",
        "unsloth/gemma-3-270m-it",
        "--gemma-coral-layers",
    ),
)


@dataclass(frozen=True)
class SuiteConfig:
    """Resolved suite options shared by every runner."""

    out_dir: Path
    pi_host: str
    tcp: str | None
    sim_coral: bool
    lfm_coral_layers: int
    gemma_coral_layers: int

    def report_path(self, bench: Benchmark) -> Path:
        """Return the JSON report path for one benchmark."""
        return self.out_dir / f"{bench.name}.json"

    def layer_count(self, bench: Benchmark) -> int | None:
        """Return the requested Coral layer count for one benchmark."""
        if bench.name == "colbert":
            return self.lfm_coral_layers
        if bench.name == "gemma3":
            return self.gemma_coral_layers
        return None


@dataclass
class BenchmarkResult:
    """Outcome and extracted summary for one benchmark."""

    benchmark: Benchmark
    status: str
    returncode: int | None
    duration_s: float
    report_path: Path
    summary: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class FieldSpec:
    """A summary field to extract, with leaf-name aliases in priority order."""

    name: str
    aliases: tuple[str, ...]
    allow_bool: bool = False
    aggregate_only: bool = False


FIELD_SPECS: tuple[FieldSpec, ...] = (
    FieldSpec(
        "accuracy",
        (
            "decisionaccuracy",
            "choiceaccuracy",
            "predicateaccuracy",
            "scoredirectionaccuracy",
            "accuracy",
            "acc",
            "exactmatch",
            "exactmatchrate",
            "matchrate",
            "top1accuracy",
            "correctrate",
            "passrate",
            "score",
        ),
    ),
    FieldSpec(
        "agreement",
        (
            "decisionagreement",
            "agreement",
            "agreementrate",
            "parityrate",
            "coralagreement",
            "top1matchrate",
            "consistency",
        ),
    ),
    FieldSpec(
        "latency_ms",
        (
            "warmmsperdecision",
            "msperdecision",
            "msperexample",
            "msperpair",
            "msperquery",
            "mspertoken",
            "latencyms",
            "meanlatencyms",
            "avglatencyms",
            "medianlatencyms",
            "coldms",
            "wallms",
            "totaltimems",
            "elapsedms",
            "durationms",
            "prefillms",
            "decodemspertok",
        ),
    ),
    FieldSpec(
        "examples",
        (
            "decisions",
            "npairs",
            "numexamples",
            "nexamples",
            "examples",
            "numcases",
            "ncases",
            "numprompts",
            "nprompts",
            "numsamples",
            "nsamples",
            "totalexamples",
        ),
    ),
    FieldSpec(
        "coral_layers",
        (
            "corallayers",
            "layersoncoral",
            "numcorallayers",
            "offloadedlayers",
        ),
    ),
    FieldSpec(
        "cosine",
        (
            "minlayercosine",
            "layercosinesim",
            "mincosine",
            "finalcosine",
            "cosinesim",
            "cosinesimilarity",
            "cosine",
        ),
    ),
    FieldSpec(
        "logit_corr",
        (
            "meanlogitcorr",
            "logitcorr",
            "logitcorrelation",
            "pearsoncorr",
            "correlation",
        ),
    ),
    FieldSpec(
        "top1_match",
        ("top1matchall", "top1match", "top1matches", "top1agreement"),
        allow_bool=True,
    ),
    FieldSpec(
        "ndcg",
        ("ndcgat3coral", "ndcgat3cpu", "meanndcg", "ndcgatk", "ndcg"),
        aggregate_only=True,
    ),
    FieldSpec("spearman", ("spearmancorr", "spearman")),
)

FAILURE_STATUSES = frozenset({"failed", "no-report", "missing-script", "interrupted"})


def _normalize_key(text: str) -> str:
    """Lowercase a key and drop everything that is not alphanumeric."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _leaf_name(path: str) -> str:
    """Return the normalized final key of a dotted path."""
    leaf = re.sub(r"\[\d+\]", "", path.rsplit(".", 1)[-1])
    return _normalize_key(leaf)


def _flatten(value: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yield ``(dotted_path, scalar)`` pairs for nested dicts and lists."""
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield from _flatten(child, path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _flatten(child, f"{prefix}[{index}]")
    else:
        yield prefix, value


def _find_field(
    flat: Sequence[tuple[str, Any]], spec: FieldSpec
) -> tuple[str, Any] | None:
    """Find the best matching scalar for a field spec.

    Exact leaf matches beat suffix matches, then shallow paths beat deep ones
    so aggregate summary values win over per-example entries.
    """
    best: tuple[tuple[Any, ...], str, Any] | None = None
    for path, value in flat:
        if spec.aggregate_only and "[" in path:
            continue
        if isinstance(value, bool):
            if not spec.allow_bool:
                continue
        elif not isinstance(value, (int, float)):
            continue
        leaf = _leaf_name(path)
        for rank, alias in enumerate(spec.aliases):
            if leaf == alias:
                quality = (0, rank)
            elif len(alias) >= 6 and leaf.endswith(alias):
                quality = (1, rank)
            else:
                continue
            score = (quality, path.count("["), path.count("."), path)
            if best is None or score < best[0]:
                best = (score, path, value)
            break
    if best is None:
        return None
    return best[1], best[2]


def _extract_summary(
    report: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Extract comparable metrics from a runner report, with their source paths."""
    flat = list(_flatten(report))
    summary: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for spec in FIELD_SPECS:
        found = _find_field(flat, spec)
        if found is None:
            continue
        path, value = found
        summary[spec.name] = value
        sources[spec.name] = path
    return summary, sources


def _load_report(path: Path) -> dict[str, Any] | None:
    """Load a JSON report, tolerating a top-level list or scalar."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, dict):
        return data
    if isinstance(data, list):
        return {"items": data}
    return {"value": data}


def _format_metric(name: str, value: Any) -> str:
    """Format one extracted metric for the Markdown table."""
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        if name in ("accuracy", "agreement"):
            if 0.0 <= value <= 1.0:
                return f"{value * 100:.1f}%"
            if 1.0 < value <= 100.0:
                return f"{value:.1f}%"
        if name == "latency_ms":
            return f"{value:.1f} ms"
        if name in ("examples", "coral_layers") and float(value).is_integer():
            return str(int(value))
        if isinstance(value, float):
            if abs(value) >= 100.0:
                return f"{value:.1f}"
            if abs(value) >= 1.0:
                return f"{value:.3f}"
            return f"{value:.4f}"
        return str(value)
    return str(value)


def _escape_cell(value: str) -> str:
    """Escape a Markdown table cell."""
    return value.replace("|", "\\|")


def _markdown_table(results: Sequence[BenchmarkResult]) -> str:
    """Render a compact comparison table for all benchmark results."""
    headers = (
        "Benchmark",
        "Model",
        "Accuracy",
        "Agreement",
        "Latency",
        "Examples",
        "Coral layers",
        "Status",
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for result in results:
        summary = result.summary
        cells = (
            result.benchmark.name,
            result.benchmark.model,
            _format_metric("accuracy", summary.get("accuracy")),
            _format_metric("agreement", summary.get("agreement")),
            _format_metric("latency_ms", summary.get("latency_ms")),
            _format_metric("examples", summary.get("examples")),
            _format_metric("coral_layers", summary.get("coral_layers")),
            result.status,
        )
        lines.append("| " + " | ".join(_escape_cell(cell) for cell in cells) + " |")
    return "\n".join(lines)


def _extra_metrics(result: BenchmarkResult) -> str:
    """Render parity metrics that do not fit the main comparison table."""
    parts = []
    for name in ("cosine", "logit_corr", "spearman", "ndcg", "top1_match"):
        value = result.summary.get(name)
        if value is not None:
            parts.append(f"{name}={_format_metric(name, value)}")
    return ", ".join(parts)


def _supports_flag(source: str, flag: str) -> bool:
    """Check whether a runner's argparse source declares a flag."""
    return f'"{flag}"' in source or f"'{flag}'" in source


def _runner_command(script: Path, source: str) -> list[str]:
    """Build the command that runs a benchmark script with its own shebang."""
    if os.access(script, os.X_OK):
        return [str(script)]
    first_line = source.splitlines()[0].strip() if source else ""
    if first_line.startswith("#!"):
        return [*shlex.split(first_line[2:].strip()), str(script)]
    return [sys.executable, str(script)]


def _build_command(
    bench: Benchmark, cfg: SuiteConfig, source: str
) -> tuple[list[str], list[str]]:
    """Build one runner command, forwarding only flags the runner declares."""
    cmd = _runner_command(REPO_ROOT / bench.script, source)
    warnings: list[str] = []
    cmd.extend(["--out-json", str(cfg.report_path(bench))])

    def forward(flag: str, value: str | None = None) -> None:
        if not _supports_flag(source, flag):
            warnings.append(f"{bench.name}: runner does not accept {flag}, skipping")
            return
        cmd.append(flag)
        if value is not None:
            cmd.append(value)

    forward("--pi-host", cfg.pi_host)
    if cfg.tcp:
        forward("--tcp", cfg.tcp)
    if cfg.sim_coral:
        forward("--sim-coral")

    layers = cfg.layer_count(bench)
    if layers is not None and bench.layer_flag:
        for candidate in (bench.layer_flag, "--coral-layers"):
            if _supports_flag(source, candidate):
                cmd.extend([candidate, str(layers)])
                break
        else:
            warnings.append(
                f"{bench.name}: runner has no layer-offload flag, skipping layers"
            )
    return cmd, warnings


def _child_env(cfg: SuiteConfig) -> dict[str, str]:
    """Environment for runners: forward the Pi host and keep output unbuffered."""
    env = os.environ.copy()
    env["PI_HOST"] = cfg.pi_host
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _run_streaming(name: str, cmd: Sequence[str], env: dict[str, str]) -> int:
    """Run a child process, prefixing and flushing each output line."""
    proc = subprocess.Popen(
        list(cmd),
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            print(f"  [{name}] {line.rstrip()}", flush=True)
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise


def _select_benchmarks(
    parser: argparse.ArgumentParser, only: str | None
) -> tuple[Benchmark, ...]:
    """Filter benchmarks by the optional comma-separated ``--only`` list."""
    if not only:
        return BENCHMARKS
    names = [part.strip().lower() for part in only.split(",") if part.strip()]
    known = {bench.name for bench in BENCHMARKS}
    unknown = sorted(set(names) - known)
    if unknown:
        parser.error(
            f"unknown --only benchmark(s): {', '.join(unknown)}; "
            f"choose from {', '.join(sorted(known))}"
        )
    wanted = set(names)
    return tuple(bench for bench in BENCHMARKS if bench.name in wanted)


def _write_summary(
    cfg: SuiteConfig, results: Sequence[BenchmarkResult], total_s: float
) -> Path:
    """Write the machine-readable suite summary next to the runner reports."""
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "out_dir": str(cfg.out_dir),
        "target": {
            "pi_host": cfg.pi_host,
            "tcp": cfg.tcp,
            "sim_coral": cfg.sim_coral,
        },
        "duration_s": round(total_s, 3),
        "benchmarks": [
            {
                "name": result.benchmark.name,
                "model": result.benchmark.model,
                "script": result.benchmark.script,
                "status": result.status,
                "returncode": result.returncode,
                "duration_s": round(result.duration_s, 3),
                "report": str(result.report_path),
                "summary": result.summary,
                "sources": result.sources,
                "error": result.error,
            }
            for result in results
        ],
    }
    path = cfg.out_dir / "summary.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected benchmarks sequentially and write the suite summary."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"report directory (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--pi-host",
        default=os.environ.get("PI_HOST", "dsh-pi"),
        help="Pi 5 host for SSH transport (default: $PI_HOST or dsh-pi)",
    )
    parser.add_argument(
        "--tcp",
        nargs="?",
        const="127.0.0.1:8787",
        default=None,
        metavar="HOST[:PORT]",
        help="use a TCP coral_worker instead of SSH (bare flag: 127.0.0.1:8787)",
    )
    parser.add_argument(
        "--sim-coral",
        action="store_true",
        help="simulate Coral integer math locally (no USB lock needed)",
    )
    parser.add_argument(
        "--only",
        default=None,
        metavar="LIST",
        help="comma-separated subset of: minilm,colbert,gemma3",
    )
    parser.add_argument(
        "--lfm-coral-layers",
        type=int,
        default=16,
        help="Coral-offloaded layers for LFM2.5-ColBERT (default: 16)",
    )
    parser.add_argument(
        "--gemma-coral-layers",
        type=int,
        default=18,
        help="Coral-offloaded layers for Gemma-3-270M (default: 18)",
    )
    args = parser.parse_args(argv)

    selected = _select_benchmarks(parser, args.only)
    cfg = SuiteConfig(
        out_dir=args.out_dir.expanduser().resolve(),
        pi_host=args.pi_host,
        tcp=args.tcp,
        sim_coral=args.sim_coral,
        lfm_coral_layers=args.lfm_coral_layers,
        gemma_coral_layers=args.gemma_coral_layers,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    if cfg.sim_coral:
        target = "simulated Coral (no USB)"
    elif cfg.tcp:
        target = f"tcp {cfg.tcp}"
    else:
        target = f"pi-host {cfg.pi_host}"
    print("Coral decision suite")
    print(f"  target : {target}")
    print(f"  out dir: {cfg.out_dir}")
    print(f"  order  : {' -> '.join(bench.name for bench in selected)}")

    results: list[BenchmarkResult] = []
    interrupted = False
    started = time.monotonic()

    for index, bench in enumerate(selected, start=1):
        report_path = cfg.report_path(bench)
        if interrupted:
            results.append(BenchmarkResult(bench, "skipped", None, 0.0, report_path))
            continue

        script_path = REPO_ROOT / bench.script
        if not script_path.is_file():
            print(f"\n=== [{index}/{len(selected)}] {bench.name}: missing runner ===")
            print(f"  not found: {script_path}")
            results.append(
                BenchmarkResult(
                    bench,
                    "missing-script",
                    None,
                    0.0,
                    report_path,
                    error=f"runner not found: {script_path}",
                )
            )
            continue

        source = script_path.read_text(encoding="utf-8", errors="replace")
        cmd, warnings = _build_command(bench, cfg, source)
        print(f"\n=== [{index}/{len(selected)}] {bench.name} :: {bench.model} ===")
        print(f"  $ {shlex.join(cmd)}")
        for warning in warnings:
            print(f"  ! {warning}")

        t0 = time.monotonic()
        try:
            returncode = _run_streaming(bench.name, cmd, _child_env(cfg))
        except KeyboardInterrupt:
            duration = time.monotonic() - t0
            results.append(
                BenchmarkResult(bench, "interrupted", None, duration, report_path)
            )
            interrupted = True
            continue
        duration = time.monotonic() - t0

        report = _load_report(report_path) if report_path.is_file() else None
        if report is None:
            summary: dict[str, Any] = {}
            sources: dict[str, str] = {}
        else:
            summary, sources = _extract_summary(report)

        if returncode == 0 and report is not None:
            status = "ok"
        elif returncode == 0:
            status = "no-report"
        else:
            status = "failed"
        results.append(
            BenchmarkResult(
                bench,
                status,
                returncode,
                duration,
                report_path,
                summary,
                sources,
            )
        )
        print(f"  --- {bench.name}: {status} in {duration:.1f}s")

    total_s = time.monotonic() - started
    print("\n=== Comparison ===")
    print(_markdown_table(results))

    extras = [result for result in results if _extra_metrics(result)]
    if extras:
        print("\nParity details:")
        for result in extras:
            print(f"- {result.benchmark.name}: {_extra_metrics(result)}")

    summary_path = _write_summary(cfg, results, total_s)
    print(f"\nsummary: {summary_path}")

    failures = [result for result in results if result.status in FAILURE_STATUSES]
    if failures:
        print(
            "failed: "
            + ", ".join(
                f"{result.benchmark.name} ({result.status})" for result in failures
            )
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
