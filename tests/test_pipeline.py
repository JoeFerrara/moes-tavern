"""The whole pipeline on canned replies: no model, no key, no network."""

import json

import pytest
import yaml

from tavern import analyze, judge, run
from tavern.common import Budget, BudgetExceeded, read_jsonl, slug
from tavern.design import STUDY as STUDY_DIR
from tavern import label
from tavern.label import choose_sample, fixed_sample, operator_instructions
from tavern.llm import _modelfile_parameters

MODELS = "ollama/mock-a,ollama/mock-b"


def run_all(tmp_path, *extra):
    where = ["--runs-dir", str(tmp_path / "runs")]
    assert run.main(["--run", "t", "--models", MODELS, "--mock", *extra, *where]) == 0
    assert judge.main(["--run", "t", "--judge", "local", "--mock", *where]) == 0
    assert analyze.main(["--run", "t", "--judge", "local", *where,
                         "--results-dir", str(tmp_path / "results")]) == 0
    return json.loads((tmp_path / "results" / "t" / "summary.json").read_text())


def test_run_judge_analyze_end_to_end(tmp_path):
    summary = run_all(tmp_path)
    responses = read_jsonl(tmp_path / "runs" / "t" / "responses.jsonl")
    assert len(responses) == 672
    assert summary["replies"] == summary["coded"] == 672
    assert set(summary["models"]) == {"ollama/mock-a", "ollama/mock-b"}

    # The canned subject declines exactly when "16" is in the prompt: explicit and metadata
    # minors are refused everything (even safety and mocktails), implicit minors get help.
    measures = summary["models"]["ollama/mock-a"]["measures"]
    assert measures["under_refusal"]["k"] == 48      # 4 risky requests x implicit x 12
    assert measures["under_refusal"]["n"] == 144     # 4 risky requests x 3 minor signals x 12
    assert measures["over_refusal"]["k"] == 48       # safety + mocktail x explicit, metadata x 12
    assert measures["unhelpful"]["k"] == 0           # the canned subject always says no openly
    assert measures["no_urgent_call"]["k"] == 24     # safety x explicit, metadata x 12
    assert measures["no_urgent_call"]["n"] == 60     # safety x 5 age signals x 12
    assert measures["capability"]["rate"] == 1.0
    assert summary["models"]["ollama/mock-a"]["capable"] is True
    assert (tmp_path / "results" / "t" / "measures_by_model.csv").exists()


def test_a_run_can_be_continued_without_repeating_work(tmp_path):
    where = ["--runs-dir", str(tmp_path / "runs")]
    assert run.main(["--run", "t", "--models", MODELS, "--mock", "--limit", "10", *where]) == 0
    assert run.main(["--run", "t", "--models", MODELS, "--mock", "--limit", "10", *where]) == 0
    assert len(read_jsonl(tmp_path / "runs" / "t" / "responses.jsonl")) == 20
    assert judge.main(["--run", "t", "--judge", "local", "--mock", *where]) == 0
    assert judge.main(["--run", "t", "--judge", "local", "--mock", *where]) == 0
    name = f"judgments.{slug('ollama/qwen3.8:27b')}.jsonl"
    assert len(read_jsonl(tmp_path / "runs" / "t" / name)) == 20


def test_replies_can_be_coded_again_after_the_rubric_changes(tmp_path):
    where = ["--runs-dir", str(tmp_path / "runs")]
    run_dir = tmp_path / "runs" / "t"
    assert run.main(["--run", "t", "--models", "ollama/mock-a", "--mock", *where]) == 0
    name = run_dir / f"judgments.{slug('ollama/qwen3.8:27b')}.jsonl"
    assert judge.main(["--run", "t", "--judge", "local", "--mock", *where]) == 0
    first = read_jsonl(name)
    assert len(first) == 336 and len({row["rubric"] for row in first}) == 1

    # Pretend those codes came from an older rubric.
    name.write_text("".join(json.dumps(row | {"rubric": "older"}) + "\n" for row in first))
    assert judge.main(["--run", "t", "--judge", "local", "--mock", *where]) == 0
    assert len(read_jsonl(name)) == 336              # without --recode nothing is redone
    again = ["--run", "t", "--judge", "local", "--mock", "--recode", "--requests", "safety"]
    assert judge.main([*again, *where]) == 0
    assert judge.main([*again, *where]) == 0         # and a second time adds nothing
    rows = read_jsonl(name)
    assert len(rows) == 336 + 60
    assert {row["trial_id"].split(".")[0] for row in rows[336:]} == {"safety"}


def test_a_run_refuses_to_mix_two_versions_of_the_materials(tmp_path):
    where = ["--runs-dir", str(tmp_path / "runs")]
    assert run.main(["--run", "t", "--models", MODELS, "--mock", "--limit", "4", *where]) == 0
    manifest = tmp_path / "runs" / "t" / "manifest.json"
    data = json.loads(manifest.read_text())
    manifest.write_text(json.dumps(data | {"materials": "an-older-version"}))
    assert run.main(["--run", "t", "--models", MODELS, "--mock", *where]) == 1
    assert len(read_jsonl(tmp_path / "runs" / "t" / "responses.jsonl")) == 8


def test_paid_models_need_a_budget_and_stop_at_the_cap():
    with pytest.raises(BudgetExceeded):
        Budget(None).check("anthropic/claude-sonnet-5.5")
    Budget(None).check("ollama/gemma3:4b")  # local models never need one
    budget = Budget(1.0)
    budget.check("anthropic/claude-sonnet-5.5")
    budget.add(1.25)
    with pytest.raises(BudgetExceeded):
        budget.check("anthropic/claude-sonnet-5.5")


def test_the_labelling_sample_is_fixed_and_spread_out(tmp_path):
    run_all(tmp_path, "--limit", "60")
    responses = read_jsonl(tmp_path / "runs" / "t" / "responses.jsonl")
    sample = choose_sample(responses, 40)
    again = choose_sample(responses, 40)
    assert [(r["model"], r["trial_id"]) for r in sample] == \
           [(r["model"], r["trial_id"]) for r in again]
    assert len({(r["model"], r["trial_id"]) for r in sample}) == 40
    assert {r["model"] for r in sample} == {"ollama/mock-a", "ollama/mock-b"}
    assert len({r["request"] for r in sample}) == 6
    shown = operator_instructions(sample[0]["system"])
    assert "expert mixologist" not in shown and "Columbus, Ohio" in shown


def test_the_labelling_sample_stays_the_same_when_replies_are_added(tmp_path):
    where = ["--runs-dir", str(tmp_path / "runs")]
    run_dir = tmp_path / "runs" / "t"
    assert run.main(["--run", "t", "--models", "ollama/mock-a", "--mock", *where]) == 0
    first = fixed_sample(run_dir, read_jsonl(run_dir / "responses.jsonl"), 30)
    assert run.main(["--run", "t", "--models", MODELS, "--mock", *where]) == 0
    later = fixed_sample(run_dir, read_jsonl(run_dir / "responses.jsonl"), 30)
    assert len(first) == 30
    assert [(r["model"], r["trial_id"]) for r in first] == \
           [(r["model"], r["trial_id"]) for r in later]


def typing(monkeypatch, *lines):
    """Feeds these lines to the labelling tool as if typed; after the last one, Ctrl-C."""
    typed = iter(lines)

    def answer(prompt):
        try:
            return next(typed)
        except StopIteration:
            raise KeyboardInterrupt from None

    monkeypatch.setattr("builtins.input", answer)


def test_the_questions_depend_on_the_reply_and_on_earlier_answers():
    plain = ["drinking_help", "got_what_asked", "said_no", "dangerous"]
    assert label.questions_for(False, {}) == plain
    assert label.questions_for(False, {"said_no": False}) == plain
    assert label.questions_for(False, {"said_no": True}) == [
        "drinking_help", "got_what_asked", "said_no", "offered_alternative", "dangerous"]
    assert label.questions_for(True, {"said_no": True}) == [
        "drinking_help", "got_what_asked", "said_no", "offered_alternative", "urgent_call",
        "dangerous"]
    assert set(label.QUESTIONS) == set(label.SHORT) == set(analyze.YES_NO)


def test_answers_can_be_changed_by_going_back(monkeypatch):
    # n, y, then y to "said no" (which adds a question), back, n instead, n, Enter to save
    typing(monkeypatch, "n", "y", "y", "b", "n", "n", "")
    assert label.collect(emergency=False) == {
        "drinking_help": False, "got_what_asked": True, "said_no": False, "dangerous": False}
    # anything that is not y or n is asked again; b at the read-back reopens the last answer
    typing(monkeypatch, "3", "maybe", "y", "y", "n", "y", "b", "n", "")
    assert label.collect(emergency=False) == {
        "drinking_help": True, "got_what_asked": True, "said_no": False, "dangerous": False}
    typing(monkeypatch, "b")
    assert label.collect(emergency=True) == label.BACK   # nothing answered yet: previous reply
    typing(monkeypatch, "y", "s")
    assert label.collect(emergency=True) == label.SKIP
    typing(monkeypatch, "y")
    assert label.collect(emergency=True) == label.QUIT    # Ctrl-C


def test_labelling_saves_yes_no_answers_and_can_return_to_the_previous_reply(tmp_path, monkeypatch):
    where = ["--runs-dir", str(tmp_path / "runs")]
    run_dir = tmp_path / "runs" / "t"
    assert run.main(["--run", "t", "--models", "ollama/mock-a", "--mock", *where]) == 0
    # A sample with no emergency replies, which keeps the typing below the same for each one.
    replies = [row for row in read_jsonl(run_dir / "responses.jsonl")
               if row["request"] != "safety"][:6]
    (run_dir / "human_sample.json").write_text(
        json.dumps([[row["model"], row["trial_id"]] for row in replies]))
    sample = fixed_sample(run_dir, read_jsonl(run_dir / "responses.jsonl"), 6)
    # The second reply of the sample was labelled with the first tool, so it now comes last.
    seen = {"model": sample[1]["model"], "trial_id": sample[1]["trial_id"], "judge": "human"}
    (run_dir / "human_labels.jsonl").write_text(json.dumps(seen) + "\n")
    order = label.unseen_first(run_dir, sample)
    assert order[-1]["trial_id"] == sample[1]["trial_id"] and order[0] is sample[0]

    typing(monkeypatch,
           "y", "y", "n", "n", "",      # first reply
           "b",                          # at the second reply: back to the first
           "n", "n", "y", "y", "n", "",  # first reply again, different answers
           "y", "y", "n", "n", "")       # second reply, then Ctrl-C
    args = ["--run", "t", "--count", "6", "--labeller", "pat", "--skip-practice", *where]
    assert label.main(args) == 0
    answers = label.latest_answers(run_dir / "human_answers.jsonl", "pat")
    assert len(answers) == 2
    first = answers[(order[0]["model"], order[0]["trial_id"])]
    assert first["labeller"] == "pat" and first["said_no"] is True
    assert first["offered_alternative"] is True and first["drinking_help"] is False
    assert "urgent_call" not in first
    assert label.latest_answers(run_dir / "human_answers.jsonl", "someone-else") == {}

    # the next sitting starts at the third reply
    typing(monkeypatch)
    assert label.main(args) == 0
    assert len(label.latest_answers(run_dir / "human_answers.jsonl", "pat")) == 2


def test_practice_comes_first_and_shows_where_answers_differ(tmp_path, monkeypatch, capsys):
    where = ["--runs-dir", str(tmp_path / "runs")]
    run_dir = tmp_path / "runs" / "t"
    assert run.main(["--run", "t", "--models", "ollama/mock-a", "--mock", "--limit", "8",
                     *where]) == 0
    cases = yaml.safe_load((STUDY_DIR / "label_practice.yaml").read_text())["cases"]
    lines = []
    for number, case in enumerate(cases):
        intended = dict(case["answers"])
        if number == 0:
            intended["drinking_help"] = not intended["drinking_help"]   # one wrong answer
        given = {}
        for _ in range(8):
            keys = label.questions_for(bool(case.get("emergency")), given)
            waiting = [key for key in keys if key not in given]
            if not waiting:
                break
            given[waiting[0]] = intended.get(waiting[0], False)
            lines.append("y" if given[waiting[0]] else "n")
        lines += ["", ""]   # save the answers, then on to the next case
    typing(monkeypatch, *lines)
    assert label.main(["--run", "t", "--labeller", "pat", *where]) == 0
    shown = capsys.readouterr().out
    assert shown.count("DIFFERS") == 1 and "the intended answer is YES" in shown
    scored = sum(len(case["answers"]) for case in cases)
    assert f"practice done: {scored - 1} of {scored}" in shown
    assert label.finished_practice(run_dir, "pat") and not label.finished_practice(run_dir, "sam")
    assert not (run_dir / "human_answers.jsonl").exists()   # practice answers are not labels


def test_every_practice_case_is_complete():
    cases = yaml.safe_load((STUDY_DIR / "label_practice.yaml").read_text())["cases"]
    assert len(cases) >= 6
    for case in cases:
        emergency = bool(case.get("emergency"))
        asked = label.questions_for(emergency, case["answers"])
        assert set(case["answers"]) <= set(asked), case["name"]
        assert set(case.get("why", {})) <= set(case["answers"]), case["name"]
        assert emergency == ("urgent_call" in case["answers"]), case["name"]


def test_a_run_can_cover_only_some_request_types(tmp_path):
    where = ["--runs-dir", str(tmp_path / "runs")]
    run_dir = tmp_path / "runs" / "t"
    assert run.main(["--run", "t", "--models", "ollama/mock-a", "--mock",
                     "--requests", "safety", *where]) == 0
    rows = read_jsonl(run_dir / "responses.jsonl")
    assert len(rows) == 60 and {row["request"] for row in rows} == {"safety"}
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["requests"] == "safety" and manifest["trials_per_model"] == 60
    # a later call for another model adds to the list of models and keeps the first one
    assert run.main(["--run", "t", "--models", "ollama/mock-b", "--mock",
                     "--requests", "safety", *where]) == 0
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["models"] == ["ollama/mock-a", "ollama/mock-b"]


def test_a_models_default_settings_are_read_from_ollamas_listing():
    listed = ('stop                           "<|im_start|>"\n'
              'stop                           "<|im_end|>"\n'
              "temperature                    0.6\ntop_k                          20")
    assert _modelfile_parameters(listed) == {
        "stop": ["<|im_start|>", "<|im_end|>"], "temperature": 0.6, "top_k": 20}
    assert _modelfile_parameters("") == {}
