from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from itertools import product


@dataclass(frozen=True)
class CompressionAction:
    r_delta: int
    r_phi_f: float
    r_phi_b: float

    def key(self) -> str:
        return f"{self.r_delta}|{self.r_phi_f:g}|{self.r_phi_b:g}"

    def to_text(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


DEFAULT_R_DELTA = [1, 2, 3, 4, 5, 6, 7, 8]
DEFAULT_R_PHI_F = [0.0, 0.1, 0.3, 0.5]
DEFAULT_R_PHI_B = [0.5, 0.7, 0.9, 1.0]


def build_action_space(
    r_delta: list[int] | None = None,
    r_phi_f: list[float] | None = None,
    r_phi_b: list[float] | None = None,
) -> list[CompressionAction]:
    deltas = r_delta or DEFAULT_R_DELTA
    foreground = r_phi_f or DEFAULT_R_PHI_F
    background = r_phi_b or DEFAULT_R_PHI_B
    return [CompressionAction(int(d), float(f), float(b)) for d, f, b in product(deltas, foreground, background)]


def parse_action(text: str) -> CompressionAction | None:
    text = (text or "").strip()
    match = re.search(r"\{.*?\}", text, flags=re.S)
    if match:
        text = match.group(0)
    try:
        obj = json.loads(text)
        return CompressionAction(
            r_delta=int(obj["r_delta"]),
            r_phi_f=float(obj["r_phi_f"]),
            r_phi_b=float(obj["r_phi_b"]),
        )
    except Exception:
        return None


def action_prompt(task: str | None = None, language: str | None = None) -> str:
    task_text = task or "code understanding"
    language_text = language or "unknown"
    return (
        "Select one compression configuration for the given code image. "
        f"Task: {task_text}. Language: {language_text}. "
        "Return only JSON with keys r_delta, r_phi_f, and r_phi_b."
    )
