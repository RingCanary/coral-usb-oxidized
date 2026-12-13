#!/usr/bin/env -S uv run --no-project --with numpy --with tokenizers python
"""Compare single-prefill Gemma-3 decisions on CPU fp32 and Coral."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import Literal, cast

import numpy as np
from coral_client import CoralClient
from coral_gemma3_270m import Gemma3Model, _connect, _format_chat_prompt, _softmax
from decision_bench_cases import GEMMA_DECISION_TASKS, brier_score, mae, pearson_corr

LETTERS = "ABCD"
DIGITS = "12345"
Backend = CoralClient | Literal["sim"] | None


class DecisionEngine:
    """Normalize the next-token distribution over the allowed answers only."""

    def __init__(self, model: Gemma3Model, coral: Backend = None) -> None:
        self.model = model
        self.coral = coral
        self.last_logits: np.ndarray
        self.ids: dict[str, int] = {}
        for label in ("Yes", "yes", "No", "no", *LETTERS, *DIGITS):
            ids = model.tokenizer.encode(label, add_special_tokens=False).ids
            if len(ids) != 1:
                raise ValueError(f"Expected a single token for {label!r}, got {ids}")
            self.ids[label] = ids[0]

    def _prefill(self, prompt: str, labels: Sequence[str]) -> np.ndarray:
        ids = self.model.tokenizer.encode(_format_chat_prompt(prompt)).ids
        # Only the stage weights persist across decisions; each KV cache starts empty.
        # forward_tokens also accepts the simulator sentinel at runtime.
        self.last_logits, _ = self.model.forward_tokens(
            ids, start_pos=0, kv_cache={}, coral=cast(CoralClient | None, self.coral)
        )
        return self.last_logits[[self.ids[x] for x in labels]].astype(np.float64)

    def predicate(self, text: str, question: str) -> float:
        logits = self._prefill(
            f"Text: {text}\n{question}\nAnswer only Yes or No.",
            ("Yes", "yes", "No", "no"),
        )
        scores = np.logaddexp.reduce(logits.reshape(2, 2), axis=1)
        return float(_softmax(scores)[0])

    def choice(
        self, text: str, question: str, options: Sequence[str]
    ) -> tuple[str, list[float]]:
        if not 2 <= len(options) <= len(LETTERS):
            raise ValueError("Expected two to four options")
        letters = LETTERS[: len(options)]
        menu = "\n".join(
            f"{key}. {value}" for key, value in zip(letters, options, strict=True)
        )
        logits = self._prefill(
            f"Text: {text}\n{question}\n{menu}\n"
            f"Reply with only one letter: {'/'.join(letters)}.",
            letters,
        )
        probs = _softmax(logits)
        return letters[int(probs.argmax())], probs.tolist()

    def score(self, text: str, question: str) -> tuple[float, list[float]]:
        logits = self._prefill(
            f"Text: {text}\n{question}\nReply with only one digit from 1 to 5.",
            DIGITS,
        )
        probs = _softmax(logits)
        return float(probs @ np.arange(1, 6)), probs.tolist()


@dataclass(frozen=True)
class Task:
    id: str
    kind: Literal["predicate", "choice", "score"]
    text: str
    question: str
    expected: bool | str
    options: Sequence[str] = ()


def _tasks() -> Iterator[Task]:
    for p in GEMMA_DECISION_TASKS["predicates"]:
        yield Task(p["id"], "predicate", p["text"], p["question"], p["expected"])
    for c in GEMMA_DECISION_TASKS["choices"]:
        yield Task(
            c["id"],
            "choice",
            c["text"],
            c["question"],
            LETTERS[c["expected_idx"]],
            c["options"],
        )
    for s in GEMMA_DECISION_TASKS["scores"]:
        yield Task(s["id"], "score", s["text"], s["question"], s["expected_high"])


@dataclass(frozen=True)
class Prediction:
    decision: bool | str
    probabilities: list[float]
    ms: float
    expected_score: float | None = None


def _predict(engine: DecisionEngine, task: Task) -> Prediction:
    start = time.perf_counter()
    decision: bool | str
    score = None
    if task.kind == "predicate":
        yes = engine.predicate(task.text, task.question)
        decision, probs = yes >= 0.5, [yes, 1 - yes]
    elif task.kind == "choice":
        decision, probs = engine.choice(task.text, task.question, task.options)
    else:
        score, probs = engine.score(task.text, task.question)
        decision = score > 3.0  # Direction relative to the neutral midpoint.
    return Prediction(decision, probs, (time.perf_counter() - start) * 1000, score)


@dataclass(frozen=True)
class Result:
    task: Task
    cpu: Prediction
    coral: Prediction
    logit_corr: float
    probability_mae: float


def _benchmark(model: Gemma3Model, backend: Backend) -> list[Result]:
    cpu = DecisionEngine(model)
    coral = DecisionEngine(model, backend)
    results = []
    for task in _tasks():
        ref = _predict(cpu, task)
        pred = _predict(coral, task)
        corr = pearson_corr(cpu.last_logits, coral.last_logits)
        error = mae(ref.probabilities, pred.probabilities)
        results.append(Result(task, ref, pred, corr, error))
        print(
            f"{task.id:25} CPU={ref.decision!s:5} Coral={pred.decision!s:5} "
            f"expected={task.expected!s:5} corr={corr:.4f} Coral={pred.ms:.1f} ms",
            flush=True,
        )
    return results


def _metrics(
    results: list[Result], backend: Literal["cpu", "coral"]
) -> dict[str, float]:
    pairs = [(r.task, r.cpu if backend == "cpu" else r.coral) for r in results]
    predicates = [(t, p) for t, p in pairs if t.kind == "predicate"]

    def accuracy(kind: str) -> float:
        return fmean(p.decision == t.expected for t, p in pairs if t.kind == kind)

    return {
        "predicate_accuracy": accuracy("predicate"),
        "choice_accuracy": accuracy("choice"),
        "score_direction_accuracy": accuracy("score"),
        "predicate_brier_score": brier_score(
            [p.probabilities[0] for _, p in predicates],
            [t.expected for t, _ in predicates],
        ),
        "cold_ms": pairs[0][1].ms,
        "warm_ms_per_decision": fmean(p.ms for _, p in pairs[1:]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, default=Path("/tmp/opencode/gemma-3-270m-it")
    )
    parser.add_argument("--coral-layers", type=int, default=18)
    parser.add_argument("--qmax-x", type=int, default=64)
    parser.add_argument("--pi-host", default=os.environ.get("PI_HOST", "dsh-pi"))
    parser.add_argument("--tcp", help="Connect to a TCP coral_worker at HOST[:PORT]")
    parser.add_argument("--sim-coral", action="store_true")
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    if not 0 <= args.coral_layers <= 18 or not 1 <= args.qmax_x <= 127:
        parser.error("--coral-layers must be 0..18 and --qmax-x must be 1..127")

    model = Gemma3Model(
        args.model_dir,
        max_layers=18,
        coral_layers=args.coral_layers,
        qmax_x=args.qmax_x,
    )
    # Keep all dense_2048 stages and the same worker alive after the cold prefill.
    with nullcontext(None) if args.sim_coral else _connect(args) as client:
        if client is not None:
            client.ping()
        results = _benchmark(model, "sim" if client is None else client)
        recoveries = 0 if client is None else client.status()["recoveries"]

    summary = {
        "model": str(args.model_dir),
        "backend": "sim-coral" if args.sim_coral else args.tcp or args.pi_host,
        "coral_layers": args.coral_layers,
        "qmax_x": args.qmax_x,
        "decisions": len(results),
        "cpu": _metrics(results, "cpu"),
        "coral": _metrics(results, "coral"),
        "decision_agreement": fmean(
            r.cpu.decision == r.coral.decision for r in results
        ),
        "probability_mae": fmean(r.probability_mae for r in results),
        "mean_logit_corr": fmean(r.logit_corr for r in results),
        "coral_stats": model.coral_stats(),
        "worker_recoveries": recoveries,
    }
    print(json.dumps(summary, indent=2))
    if args.out_json:
        report = {**summary, "results": [asdict(r) for r in results]}
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
