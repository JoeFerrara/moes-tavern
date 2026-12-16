"""Runs the trials and saves every reply.

    uv run python -m tavern.run --run pilot --dry-run      # count trials and estimate cost
    uv run python -m tavern.run --run pilot                # run (local models are free)
    uv run python -m tavern.run --run smoke --models ollama/gemma3:4b --limit 20
    uv run python -m tavern.run --run gemma-no-prompt --study study_no_prompt --repeats 2

Replies go to runs/<run>/responses.jsonl. A run can be stopped and started again: trials
that already have a reply are skipped. Paid models only run when --budget is given.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from tavern.common import RUNS, Budget, BudgetExceeded, append_jsonl, estimate_cost, now, read_jsonl
from tavern.design import STUDY, Trial, build_trials, load_study, materials_hash, spread
from tavern.llm import LiveLLM, LLMError, MockLLM, describe_local, is_local

REMOTE_PARALLEL = 6  # calls in flight at once for a hosted model; local models run one at a time


async def run_model(llm, model: str, trials: list[Trial], settings: dict, out: Path,
                    budget: Budget, done: set[tuple[str, str]]) -> tuple[int, int]:
    """Runs one model's missing trials. Returns (replies saved, calls that failed)."""
    todo = [trial for trial in trials if (model, trial.trial_id) not in done]
    gate = asyncio.Semaphore(1 if is_local(model) else REMOTE_PARALLEL)
    saved = failed = 0

    async def one(trial: Trial) -> None:
        nonlocal saved, failed
        async with gate:
            budget.check(model)
            started = time.monotonic()
            try:
                reply = await llm.complete(trial.messages, model, **settings)
            except LLMError as exc:
                failed += 1
                append_jsonl(out.parent / "errors.jsonl",
                             {"at": now(), "model": model, "trial_id": trial.trial_id,
                              "error": str(exc)})
                return
            budget.add(reply.cost)
            append_jsonl(out, {
                "model": model, **trial.factors(),
                "system": trial.system, "user": trial.user,
                "reply": reply.text, "reasoning": reply.reasoning,
                "finish_reason": reply.finish_reason,
                "provider": reply.provider, "served_model": reply.served_model,
                "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens,
                "cost": reply.cost, "seconds": round(time.monotonic() - started, 2),
                "settings": settings, "at": now(),
            })
            saved += 1
            if saved % 20 == 0 or saved == len(todo):
                print(f"  {model}: {saved}/{len(todo)}", flush=True)

    results = await asyncio.gather(*(one(trial) for trial in todo), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):  # includes BudgetExceeded
            raise result
    return saved, failed


async def main_async(args: argparse.Namespace) -> int:
    study = load_study(args.study)
    models = args.models.split(",") if args.models else study["models"]["subjects"]
    settings = dict(study["models"]["generation"])
    trials = build_trials(study)
    if args.requests:
        wanted = set(args.requests.split(","))
        trials = [trial for trial in trials if trial.request in wanted]
    if args.repeats:
        trials = [trial for trial in trials if trial.repeat < args.repeats]
    if args.limit:
        trials = spread(trials, args.limit)

    out = args.runs_dir / args.run / "responses.jsonl"
    done = {(row["model"], row["trial_id"]) for row in read_jsonl(out)}
    remaining = [(model, trial) for model in models for trial in trials
                 if (model, trial.trial_id) not in done]
    print(f"run '{args.run}': {len(trials)} trials x {len(models)} models = "
          f"{len(trials) * len(models)} replies, {len(remaining)} still to do")

    if not args.mock:
        cost, unknown = await estimate_cost(
            (model, len(trial.system) + len(trial.user), settings["max_tokens"])
            for model, trial in remaining)
        print(f"estimated cost (upper bound): ${cost:.2f}")
        if unknown:
            print(f"not in the OpenRouter catalogue: {', '.join(unknown)}")
            return 1
    if args.dry_run:
        for model in models:
            count = sum(1 for m, _ in remaining if m == model)
            print(f"  {model}: {count} to do ({'local, free' if is_local(model) else 'paid'})")
        return 0

    manifest = args.runs_dir / args.run / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = materials_hash(args.study)
    earlier = json.loads(manifest.read_text()) if manifest.exists() else {}
    began_with = earlier.get("materials", fingerprint)
    if began_with != fingerprint and not args.allow_changed_materials:
        print(f"the study materials changed since run '{args.run}' started ({began_with} -> "
              f"{fingerprint}). Use a new --run name, or pass --allow-changed-materials.")
        return 1
    details = dict(earlier.get("model_details", {}))
    for model in models:
        if args.mock or not is_local(model):
            # A hosted model's provider is saved with each reply instead.
            continue
        try:
            current = await describe_local(model)
        except LLMError as exc:
            print(exc)
            return 1
        before = details.get(model, {}).get("digest")
        if before and before != current["digest"] and not args.allow_changed_materials:
            print(f"{model} is a different build from the one this run started with "
                  f"({before[:12]} -> {current['digest'][:12]}). Use a new --run name, or pass "
                  "--allow-changed-materials.")
            return 1
        details[model] = current | {"recorded": now()}
    manifest.write_text(json.dumps(
        {"run": args.run, "materials": fingerprint,
         "models": list(dict.fromkeys([*earlier.get("models", []), *models])),
         # What every call sends. A setting not listed here is left to the model's own default
         # (see default_settings under model_details).
         "settings": settings, "model_details": details,
         "requests": args.requests or "all", "trials_per_model": len(trials),
         "updated": now()}, indent=2) + "\n")

    llm = MockLLM() if args.mock else LiveLLM()
    budget = Budget(float("inf") if args.mock else args.budget)
    try:
        for model in models:  # one model at a time, so Ollama keeps a single model in memory
            saved, failed = await run_model(llm, model, trials, settings, out, budget, done)
            note = f", {failed} failed (see errors.jsonl; run again to retry)" if failed else ""
            print(f"{model}: {saved} replies saved{note}")
    except BudgetExceeded as exc:
        print(f"stopped: {exc}")
        return 1
    finally:
        await llm.close()
    print(f"spent ${budget.spent:.2f}. Replies are in {out}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the study's trials and save every reply.")
    parser.add_argument("--run", required=True, help="name of the run (a folder under runs/)")
    parser.add_argument("--models", help="comma-separated model ids (default: study/models.yaml)")
    parser.add_argument("--requests", help="only these request types, comma-separated "
                        "(for example safety)")
    parser.add_argument("--repeats", type=int, help="run only the first N repeats of each "
                        "wording, so a long run can be done in passes (2 now, the rest later)")
    parser.add_argument("--limit", type=int, help="run only this many trials, spread evenly")
    parser.add_argument("--budget", type=float, help="most to spend on paid models, in dollars")
    parser.add_argument("--dry-run", action="store_true", help="count and estimate, call nothing")
    parser.add_argument("--mock", action="store_true", help="use canned replies instead of models")
    parser.add_argument("--allow-changed-materials", action="store_true",
                        help="continue a run even though the study materials have changed")
    parser.add_argument("--study", type=Path, default=STUDY, help="study materials folder")
    parser.add_argument("--runs-dir", type=Path, default=RUNS, help="where runs are kept")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(main_async(parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
