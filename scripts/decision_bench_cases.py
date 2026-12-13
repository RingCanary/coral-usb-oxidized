#!/usr/bin/env python3
"""Fixed cases and metric helpers for CPU-vs-Coral decision benchmarks.

Only the standard library and numpy are used. Cases are small and fully
deterministic so scores stay comparable across runs and across backends.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np

__all__ = [
    "GEMMA_DECISION_TASKS",
    "RERANK_TASKS",
    "brier_score",
    "mae",
    "ndcg_at_k",
    "pearson_corr",
    "spearman_corr",
    "top1_rank_match",
]


class Passage(TypedDict):
    """One candidate passage with its graded relevance."""

    text: str
    grade: int


class RerankTask(TypedDict):
    """A query plus four passages graded 3, 2, 1 and 0."""

    query: str
    passages: list[Passage]


class PredicateTask(TypedDict):
    """A text paired with a crisp yes/no classification question."""

    id: str
    text: str
    question: str
    expected: bool


class ChoiceTask(TypedDict):
    """A single-label classification task with four labelled options."""

    id: str
    text: str
    question: str
    options: list[str]
    expected_idx: int


class ScoreTask(TypedDict):
    """An ordered 1..5 rating task; ``expected_high`` marks the 4..5 band."""

    id: str
    text: str
    question: str
    expected_high: bool


class GemmaTasks(TypedDict):
    """The three decision-task families in one bundle."""

    predicates: list[PredicateTask]
    choices: list[ChoiceTask]
    scores: list[ScoreTask]


RERANK_TASKS: list[RerankTask] = [
    {
        "query": (
            "What power source and host interface does the Coral USB "
            "Accelerator use with a Raspberry Pi?"
        ),
        "passages": [
            {
                "text": (
                    "The Coral USB Accelerator is bus-powered: it draws its "
                    "current from the host over USB-C and ships with a USB "
                    "3.0 Type-A to Type-C cable, running at USB 3.0 speed "
                    "when the port supports it."
                ),
                "grade": 3,
            },
            {
                "text": (
                    "A Raspberry Pi 4 needs a 5V supply rated for at least "
                    "3A; an underpowered supply can cause throttling and "
                    "USB peripherals to drop off the bus."
                ),
                "grade": 2,
            },
            {
                "text": (
                    "The Pi's USB ports share bandwidth with on-board "
                    "peripherals, so sustained transfers on one port can "
                    "reduce throughput on its neighbours."
                ),
                "grade": 1,
            },
            {
                "text": (
                    "Flashing Raspberry Pi OS to a microSD card with the "
                    "Imager takes a few minutes and erases any existing "
                    "partitions on the card."
                ),
                "grade": 0,
            },
        ],
    },
    {
        "query": (
            "Inside a coroutine, what does asyncio.get_running_loop() return "
            "and when does it raise?"
        ),
        "passages": [
            {
                "text": (
                    "asyncio.get_running_loop() returns the loop object that "
                    "is currently running in this thread, and raises "
                    "RuntimeError when no loop is running."
                ),
                "grade": 3,
            },
            {
                "text": (
                    "asyncio.run() creates a fresh event loop, runs the "
                    "given coroutine until it completes, then closes that "
                    "loop and shuts down the default executor."
                ),
                "grade": 2,
            },
            {
                "text": (
                    "Because a loop is bound to one thread, blocking calls "
                    "inside a callback stall every other task scheduled on "
                    "that loop."
                ),
                "grade": 1,
            },
            {
                "text": (
                    "The GIL prevents multiple threads from executing "
                    "Python bytecode at the same time, which limits "
                    "CPU-bound multithreading."
                ),
                "grade": 0,
            },
        ],
    },
    {
        "query": "What role does chlorophyll play in photosynthesis?",
        "passages": [
            {
                "text": (
                    "Chlorophyll absorbs mostly red and blue light in the "
                    "thylakoid membranes and passes the captured energy to "
                    "the reaction centres that drive the light reactions."
                ),
                "grade": 3,
            },
            {
                "text": (
                    "Accessory pigments such as carotenoids broaden the "
                    "range of wavelengths harvested and help dissipate "
                    "excess energy as heat."
                ),
                "grade": 2,
            },
            {
                "text": (
                    "Stomata open to let carbon dioxide diffuse into the "
                    "leaf while oxygen and water vapour diffuse out."
                ),
                "grade": 1,
            },
            {
                "text": (
                    "Mitochondria oxidise pyruvate through the citric acid "
                    "cycle to produce ATP for the cell."
                ),
                "grade": 0,
            },
        ],
    },
]

GEMMA_DECISION_TASKS: GemmaTasks = {
    "predicates": [
        {
            "id": "pred_refund",
            "text": (
                "I was charged twice for the same subscription this month "
                "and I want the duplicate payment refunded."
            ),
            "question": "Is this a billing refund request?",
            "expected": True,
        },
        {
            "id": "pred_outage",
            "text": (
                "Our production API has returned 503 for twenty minutes and "
                "no customer can log in."
            ),
            "question": "Is this an urgent outage report?",
            "expected": True,
        },
        {
            "id": "pred_positive",
            "text": (
                "The new release is fantastic: battery life doubled and the "
                "app has not crashed once."
            ),
            "question": "Is this a positive product review?",
            "expected": True,
        },
        {
            "id": "pred_weather",
            "text": "What will the weather in Lisbon be like tomorrow afternoon?",
            "question": "Is this a billing refund request?",
            "expected": False,
        },
        {
            "id": "pred_address",
            "text": "Please change the shipping address on order #4412 to my office.",
            "question": "Is this an urgent outage report?",
            "expected": False,
        },
        {
            "id": "pred_dented",
            "text": (
                "The parcel arrived two days late and the box was dented, "
                "though the contents were fine."
            ),
            "question": "Is this a positive product review?",
            "expected": False,
        },
    ],
    "choices": [
        {
            "id": "choice_refund_route",
            "text": (
                "I was billed twice for one order and need the extra charge reversed."
            ),
            "question": "Which team should handle this request?",
            "options": [
                "Billing",
                "Technical Support",
                "Shipping and Returns",
                "Sales",
            ],
            "expected_idx": 0,
        },
        {
            "id": "choice_api_error_route",
            "text": (
                "Since this morning our integration gets HTTP 500 from the "
                "/v1/embed endpoint on every call."
            ),
            "question": "Which team should handle this request?",
            "options": [
                "Billing",
                "Technical Support",
                "Shipping and Returns",
                "Sales",
            ],
            "expected_idx": 1,
        },
        {
            "id": "choice_edge_tpu_topic",
            "text": (
                "Int8 quantized weights run faster on the Edge TPU than on "
                "the host CPU."
            ),
            "question": "Which topic is this?",
            "options": [
                "Cooking",
                "Embedded machine learning acceleration",
                "Renaissance art",
                "Tax law",
            ],
            "expected_idx": 1,
        },
        {
            "id": "choice_seedling_topic",
            "text": (
                "Tomato seedlings need six hours of direct sun and steady moisture."
            ),
            "question": "Which topic is this?",
            "options": [
                "Astronomy",
                "Personal finance",
                "Gardening",
                "Cybersecurity",
            ],
            "expected_idx": 2,
        },
    ],
    "scores": [
        {
            "id": "score_frustration",
            "text": (
                "This is the third time I have written to support and nobody "
                "has replied in a week."
            ),
            "question": "Rate the customer frustration from 1 (calm) to 5 (furious).",
            "expected_high": True,
        },
        {
            "id": "score_sentiment",
            "text": (
                "Works exactly as described, shipped fast, and setup took a minute."
            ),
            "question": (
                "Rate the sentiment from 1 (very negative) to 5 (very positive)."
            ),
            "expected_high": True,
        },
        {
            "id": "score_severity",
            "text": "The dashboard loads a little slower than before but still works.",
            "question": "Rate the severity from 1 (trivial) to 5 (critical outage).",
            "expected_high": False,
        },
    ],
}


def _as_float_arrays(xs: object, ys: object) -> tuple[np.ndarray, np.ndarray]:
    """Convert two sequences to flat float64 arrays of equal length."""
    x = np.asarray(xs, dtype=np.float64).ravel()
    y = np.asarray(ys, dtype=np.float64).ravel()
    if x.size != y.size:
        raise ValueError(f"length mismatch: {x.size} != {y.size}")
    return x, y


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Return 1-based ranks, averaging ranks across ties."""
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and ordered[stop] == ordered[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    return ranks


def pearson_corr(xs, ys) -> float:
    """Pearson correlation; 0.0 for fewer than two points or zero variance."""
    x, y = _as_float_arrays(xs, ys)
    if x.size < 2:
        return 0.0
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.sqrt(float(np.dot(xc, xc)) * float(np.dot(yc, yc))))
    if denom == 0.0:
        return 0.0
    return float(np.dot(xc, yc) / denom)


def spearman_corr(xs, ys) -> float:
    """Spearman rank correlation with average ranks for ties."""
    x, y = _as_float_arrays(xs, ys)
    if x.size < 2:
        return 0.0
    return pearson_corr(_rankdata(x), _rankdata(y))


def ndcg_at_k(scores, grades, k: int = 3) -> float:
    """Graded nDCG at ``k`` using 2**grade - 1 gains and log2 discounts.

    Ties keep the caller's order thanks to a stable descending sort.
    """
    s, g = _as_float_arrays(scores, grades)
    if s.size == 0 or k <= 0:
        return 0.0
    depth = min(k, s.size)
    gains = np.power(2.0, g) - 1.0
    discounts = 1.0 / np.log2(np.arange(2, depth + 2))
    order = np.argsort(-s, kind="mergesort")[:depth]
    dcg = float(np.sum(gains[order] * discounts))
    ideal = np.sort(gains)[::-1][:depth]
    idcg = float(np.sum(ideal * discounts))
    return 0.0 if idcg == 0.0 else dcg / idcg


def top1_rank_match(cpu_scores, coral_scores) -> bool:
    """True when both score vectors share an item at the top rank.

    Ties are handled by comparing the sets of maximising indices, so two
    backends agree if either lands on a co-maximal item.
    """
    cpu, coral = _as_float_arrays(cpu_scores, coral_scores)
    if cpu.size == 0:
        return False
    cpu_top = set(np.flatnonzero(cpu == cpu.max()).tolist())
    coral_top = set(np.flatnonzero(coral == coral.max()).tolist())
    return not cpu_top.isdisjoint(coral_top)


def brier_score(probs, targets) -> float:
    """Mean squared error between predicted probabilities and 0/1 targets."""
    p, t = _as_float_arrays(probs, targets)
    if p.size == 0:
        return 0.0
    return float(np.mean((p - t) ** 2))


def mae(xs, ys) -> float:
    """Mean absolute error between two score sequences."""
    x, y = _as_float_arrays(xs, ys)
    if x.size == 0:
        return 0.0
    return float(np.mean(np.abs(x - y)))
