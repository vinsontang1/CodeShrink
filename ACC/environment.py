from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .action_space import CompressionAction, action_prompt


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def action_from_row(row: dict) -> CompressionAction:
    action = row.get("action") or row
    return CompressionAction(
        r_delta=int(action["r_delta"]),
        r_phi_f=float(action["r_phi_f"]),
        r_phi_b=float(action["r_phi_b"]),
    )


def reward_from_row(row: dict, max_compression: float) -> float:
    if not bool(row.get("correct", row.get("y", False))):
        return 0.0
    compression = float(row.get("compression", row.get("C", 0.0)))
    if max_compression <= 0:
        return 0.0
    return compression / max_compression


def group_environment(rows: Iterable[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        sample_id = str(row.get("sample_id") or row.get("id") or row.get("sample_uid"))
        if not sample_id or sample_id == "None":
            raise ValueError("each environment row must contain sample_id")
        grouped[sample_id].append(row)
    return dict(grouped)


def sample_base_row(rows: list[dict]) -> dict:
    return rows[0]


def build_reward_table(rows: list[dict]) -> dict[str, float]:
    max_compression = max(float(row.get("compression", row.get("C", 0.0))) for row in rows)
    table = {}
    for row in rows:
        action = action_from_row(row)
        table[action.key()] = reward_from_row(row, max_compression)
    return table


def best_correct_action(rows: list[dict]) -> CompressionAction | None:
    correct_rows = [row for row in rows if bool(row.get("correct", row.get("y", False)))]
    if not correct_rows:
        return None
    best = max(correct_rows, key=lambda row: float(row.get("compression", row.get("C", 0.0))))
    return action_from_row(best)


def make_message_row(base: dict, assistant_text: str | None = None, reward_table: dict[str, float] | None = None) -> dict:
    prompt = action_prompt(base.get("task"), base.get("language"))
    row = {
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "sample_id": base.get("sample_id") or base.get("id") or base.get("sample_uid"),
        "task": base.get("task"),
        "language": base.get("language"),
    }
    image = base.get("image") or base.get("image_path") or base.get("first_page_image")
    if image:
        row["images"] = [image]
    if assistant_text is not None:
        row["messages"].append({"role": "assistant", "content": assistant_text})
    if reward_table is not None:
        row["reward_table"] = json.dumps(reward_table, sort_keys=True, separators=(",", ":"))
    return row


def split_sample_ids(sample_ids: list[str], seed: int, sft_ratio: float) -> tuple[set[str], set[str]]:
    rng = random.Random(seed)
    ids = list(sample_ids)
    rng.shuffle(ids)
    cut = int(round(len(ids) * sft_ratio))
    return set(ids[:cut]), set(ids[cut:])


def build_datasets(
    environment_path: Path,
    output_dir: Path,
    seed: int = 42,
    sft_ratio: float = 0.5,
) -> dict[str, int]:
    grouped = group_environment(read_jsonl(environment_path))
    sft_ids, rl_ids = split_sample_ids(sorted(grouped), seed, sft_ratio)
    sft_rows = []
    rl_rows = []
    skipped = 0
    for sample_id, rows in grouped.items():
        base = sample_base_row(rows)
        if sample_id in sft_ids:
            action = best_correct_action(rows)
            if action is None:
                skipped += 1
                continue
            sft_rows.append(make_message_row(base, action.to_text()))
        elif sample_id in rl_ids:
            rl_rows.append(make_message_row(base, reward_table=build_reward_table(rows)))
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        "sft": write_jsonl(output_dir / "acc_sft.jsonl", sft_rows),
        "grpo": write_jsonl(output_dir / "acc_grpo.jsonl", rl_rows),
        "skipped": skipped,
    }
    (output_dir / "acc_dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-ratio", type=float, default=0.5)
    args = parser.parse_args()
    stats = build_datasets(args.environment, args.output_dir, args.seed, args.sft_ratio)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
