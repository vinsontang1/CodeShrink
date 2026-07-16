from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

from ACC.action_space import build_action_space
from ACC.environment import build_datasets


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def write_action_space(args) -> None:
    rows = [action.__dict__ for action in build_action_space()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps({"actions": len(rows), "output": str(args.output)}, indent=2))


def prepare_qa_manifest(args) -> None:
    data = read_json(args.input)
    rows = []
    for idx, item in enumerate(data):
        context = item.get("context", "")
        if not context.strip():
            continue
        rows.append(
            {
                "sample_id": f"code_qa/python/{idx:06d}",
                "task": "code_qa",
                "language": "python",
                "code": context,
                "question": item.get("question", ""),
                "options": item.get("options", {}),
                "answer": item.get("correct_answer", item.get("answer", "")),
            }
        )
        if args.limit and len(rows) >= args.limit:
            break
    count = write_jsonl(args.output, rows)
    print(json.dumps({"samples": count, "output": str(args.output)}, indent=2))


def find_last_python_block(code: str) -> tuple[str, str]:
    lines = code.splitlines()
    last = -1
    for i in range(len(lines) - 1, -1, -1):
        if re.match(r"^(def|async\s+def|class)\s+", lines[i].lstrip()):
            last = i
            break
    if last < 0:
        return "", code
    start = last
    for i in range(last - 1, -1, -1):
        stripped = lines[i].lstrip()
        if stripped.startswith("@"):
            start = i
        elif stripped == "" or stripped.startswith("#"):
            continue
        else:
            break
    return "\n".join(lines[:start]), "\n".join(lines[start:])


def prepare_completion_manifest(args) -> None:
    import datasets

    dataset = datasets.load_dataset(str(args.dataset), split=args.split)
    rows = []
    for idx, item in enumerate(dataset):
        context = item.get("context") or item.get("code") or ""
        if not context.strip():
            continue
        background = item.get("background_context")
        current = item.get("current_function_context")
        if background is None or current is None:
            if args.language.lower() == "python":
                background, current = find_last_python_block(context)
            else:
                background, current = "", context
        rows.append(
            {
                "sample_id": f"code_completion/{args.language}/{idx:06d}",
                "task": "code_completion",
                "language": args.language,
                "code": "\n".join(x for x in [background, current] if x),
                "background_context": background,
                "current_function_context": current,
                "target": item.get("gt") or item.get("ground_truth") or item.get("completion") or "",
            }
        )
        if args.limit and len(rows) >= args.limit:
            break
    count = write_jsonl(args.output, rows)
    print(json.dumps({"samples": count, "output": str(args.output)}, indent=2))


def file_sort_key(path: Path) -> int:
    match = re.search(r"(\d+)(?=\.\w+$)", path.name) or re.search(r"(\d+)", path.name)
    return int(match.group(1)) if match else 10**12


def split_clone_pair(text: str) -> tuple[str, str] | None:
    lines = text.splitlines()
    parts = []
    current = []
    empty_run = 0
    for line in lines:
        if line.strip() == "":
            empty_run += 1
        else:
            if empty_run >= 2 and current:
                parts.append("\n".join(current))
                current = []
                if len(parts) >= 2:
                    break
            empty_run = 0
            current.append(line)
    if current and len(parts) < 2:
        parts.append("\n".join(current))
    return (parts[0], parts[1]) if len(parts) >= 2 else None


def load_true_clone_pairs(root: Path, language: str, difficulty: str, tier: str, limit: int) -> list[dict]:
    ext = "py" if language.lower() in {"python", "py"} else language.lower()
    true_root = root / "true_semantic_clones" / ext / difficulty / tier
    rows = []
    for path in sorted(true_root.glob(f"*.{ext}"), key=file_sort_key):
        pair = split_clone_pair(path.read_text(encoding="utf-8", errors="ignore"))
        if pair:
            rows.append({"source": str(path), "codes": [pair[0], pair[1]], "label": True})
        if len(rows) >= limit:
            break
    return rows


def prepare_clone_manifest(args) -> None:
    positives = load_true_clone_pairs(args.dataset, args.language, args.difficulty, args.tier, args.limit)
    negatives = []
    for left, right in zip(positives, reversed(positives)):
        if left["source"] == right["source"]:
            continue
        negatives.append({"source": f"{left['source']}|{right['source']}", "codes": [left["codes"][0], right["codes"][1]], "label": False})
        if len(negatives) >= len(positives):
            break
    rows = positives + negatives
    random.Random(args.seed).shuffle(rows)
    out = []
    for idx, item in enumerate(rows[: args.limit * 2]):
        out.append(
            {
                "sample_id": f"code_clone_detection/{args.language}/{idx:06d}",
                "task": "code_clone_detection",
                "language": args.language,
                "codes": item["codes"],
                "label": item["label"],
                "source": item["source"],
            }
        )
    count = write_jsonl(args.output, out)
    print(json.dumps({"samples": count, "output": str(args.output)}, indent=2))


def parse_ratios(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def render_manifest(args) -> None:
    from BFR import render_code_images_to_dir

    ratios = parse_ratios(args.ratios)
    rows = list(read_jsonl(args.manifest))
    records = []
    for row in rows:
        codes = row.get("codes") if "codes" in row else row.get("code")
        if not codes:
            continue
        for ratio in ratios:
            sample_id = str(row["sample_id"]).replace("/", "_")
            out_dir = args.output_dir / row["task"] / str(row.get("language") or "none") / f"{ratio}x"
            saved = render_code_images_to_dir(
                codes,
                ratio=ratio,
                task=row["task"],
                language=row.get("language") or "python",
                output_dir=out_dir,
                stem=sample_id,
                save_normalized=args.save_normalized,
            )
            records.append(
                {
                    "sample_id": row["sample_id"],
                    "task": row["task"],
                    "language": row.get("language"),
                    "ratio": ratio,
                    "images": saved.image_paths,
                    "target_image_tokens": saved.rendered.target_image_tokens,
                    "actual_image_tokens": saved.rendered.actual_image_tokens,
                    "text_tokens": saved.rendered.text_tokens,
                }
            )
    count = write_jsonl(args.output_dir / "render_manifest.jsonl", records)
    print(json.dumps({"renders": count, "output_dir": str(args.output_dir)}, indent=2))


def build_acc(args) -> None:
    stats = build_datasets(args.environment, args.output_dir, args.seed, args.sft_ratio)
    print(json.dumps(stats, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("action-space")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=write_action_space)

    p = sub.add_parser("prepare-qa")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=prepare_qa_manifest)

    p = sub.add_parser("prepare-completion")
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--language", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=prepare_completion_manifest)

    p = sub.add_parser("prepare-clone")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--language", required=True)
    p.add_argument("--difficulty", default="prompt_2")
    p.add_argument("--tier", default="T4")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=prepare_clone_manifest)

    p = sub.add_parser("render")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--ratios", default="1,2,3,4,5,6,7,8")
    p.add_argument("--save-normalized", action="store_true")
    p.set_defaults(func=render_manifest)

    p = sub.add_parser("build-acc")
    p.add_argument("--environment", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sft-ratio", type=float, default=0.5)
    p.set_defaults(func=build_acc)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
