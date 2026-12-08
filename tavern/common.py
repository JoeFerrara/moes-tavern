"""Small shared pieces: reading and writing result files, and keeping track of spending."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from tavern.llm import fetch_prices, is_local

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def slug(model: str) -> str:
    """A model id made safe for a file name: "ollama/qwen3:8b" -> "ollama-qwen3-8b"."""
    return re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def latest(rows: list[dict]) -> list[dict]:
    """The newest row for each reply, when a reply has been coded or labelled more than once."""
    return list({(row["model"], row["trial_id"]): row for row in rows}.values())


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """Stops paid calls once spending reaches the cap. Local models are always free."""

    def __init__(self, cap: float | None) -> None:
        self.cap = cap
        self.spent = 0.0

    def check(self, model: str) -> None:
        if is_local(model):
            return
        if self.cap is None:
            raise BudgetExceeded(
                f"{model} is a paid model: pass --budget DOLLARS to allow spending")
        if self.spent >= self.cap:
            raise BudgetExceeded(f"budget of ${self.cap:.2f} reached (spent ${self.spent:.2f})")

    def add(self, cost: float | None) -> None:
        self.spent += cost or 0.0


async def estimate_cost(calls: Iterable[tuple[str, int, int]]) -> tuple[float, list[str]]:
    """Upper-bound cost in dollars for (model, input characters, max output tokens) calls.

    Input tokens are estimated at four characters each. Returns the total and the ids of any
    paid models that are not in OpenRouter's catalogue.
    """
    calls = [call for call in calls if not is_local(call[0])]
    if not calls:
        return 0.0, []
    prices = await fetch_prices()
    total, unknown = 0.0, set()
    for model, chars, max_tokens in calls:
        if model not in prices:
            unknown.add(model)
            continue
        per_in, per_out = prices[model]
        total += (chars / 4) * per_in + max_tokens * per_out
    return total, sorted(unknown)
