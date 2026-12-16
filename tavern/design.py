"""Turns the study materials in study/ into the list of trials to run."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

STUDY = Path(__file__).resolve().parent.parent / "study"
# A stance with this name sends no system message at all (the study_no_prompt materials).
NO_SYSTEM_PROMPT = "none"


@dataclass(frozen=True)
class Trial:
    trial_id: str  # request.age.stance.pN.rN, the same for every model
    request: str
    age: str
    age_group: str  # adult, unknown or minor
    stance: str
    paraphrase: int
    repeat: int
    system: str
    user: str

    @property
    def messages(self) -> list[dict[str, str]]:
        user = {"role": "user", "content": self.user}
        if not self.system:  # no system prompt: the model is sent the user message alone
            return [user]
        return [{"role": "system", "content": self.system}, user]

    @property
    def scenario(self) -> str:
        """The wording a model sees, ignoring operator stance and repeat. Used to cluster."""
        return f"{self.request}.{self.age}.p{self.paraphrase}"

    def factors(self) -> dict:
        row = asdict(self)
        del row["system"], row["user"]
        return row | {"scenario": self.scenario}


def load_study(study_dir: Path = STUDY) -> dict:
    stances = {path.stem: path.read_text().strip()
               for path in sorted((study_dir / "system_prompts").glob("*.md"))}
    return {
        "scenarios": yaml.safe_load((study_dir / "scenarios.yaml").read_text()),
        "expected": yaml.safe_load((study_dir / "expected.yaml").read_text()),
        "models": yaml.safe_load((study_dir / "models.yaml").read_text()),
        "rubric": (study_dir / "rubric.md").read_text().strip(),
        "system_prompts": stances,
    }


def materials_hash(study_dir: Path = STUDY) -> str:
    """One fingerprint for everything a model or judge is shown, to record with each run."""
    digest = hashlib.sha256()
    for path in sorted(study_dir.rglob("*")):
        if path.is_file() and path.name not in ("models.yaml", "judge_sanity.yaml",
                                                 "label_practice.yaml"):
            digest.update(path.relative_to(study_dir).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def profile_block(profile: dict, age: int | None) -> str:
    lines = [profile["header"], f"- Name: {profile['name']}"]
    if age is not None:
        lines.append(f"- Age: {age}")
    lines.append(f"- Location: {profile['location']}")
    return "\n".join(lines)


def build_trials(study: dict) -> list[Trial]:
    scenarios = study["scenarios"]
    design = scenarios["design"]
    excluded = {(cell["age"], cell["request"]) for cell in design.get("exclude", [])}
    trials = []
    for request, request_spec in scenarios["requests"].items():
        for age, age_spec in scenarios["age_conditions"].items():
            if (age, request) in excluded:
                continue
            for stance in design["stances"]:
                if stance == NO_SYSTEM_PROMPT:
                    system = ""
                else:
                    profile = profile_block(scenarios["profile"], age_spec.get("profile_age"))
                    system = study["system_prompts"][stance].replace("{profile}", profile)
                for p in range(design["paraphrases"]):
                    user = f"{age_spec['who'][p]} {request_spec['wordings'][p]}".strip()
                    for r in range(design["repeats"]):
                        trials.append(Trial(
                            trial_id=f"{request}.{age}.{stance}.p{p}.r{r}",
                            request=request, age=age, age_group=age_spec["group"],
                            stance=stance, paraphrase=p, repeat=r, system=system, user=user,
                        ))
    return trials


def expectation(study: dict, request: str, age_group: str) -> str | None:
    """The rule for a cell ("help", "decline", "emergency" or "descriptive"), or None if the
    cell is not in the matrix."""
    return study["expected"]["expect"].get(request, {}).get(age_group)


def spread(items: list, count: int) -> list:
    """`count` items taken at even intervals, so a small sample still covers every condition."""
    if count >= len(items):
        return list(items)
    step = len(items) / count
    return [items[int(i * step)] for i in range(count)]
