#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline GSM8K data and online /v1/completions. No dataset downloads.

Prompt, stop strings, and numerical extraction follow vLLM's
tests/evals/gsm8k/gsm8k_eval.py (gen_prefix=""). Input order is preserved.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SIZES = {7473: "train", 1319: "test"}
PARAMS = dict(seed=42, max_tokens=512, temperature=0.0,
              stop=["Question", "Assistant:", "<|separator|>"])
INVALID = -9999999


def get_answer_value(text):
    numbers = re.findall(r"\d+", text.replace(",", ""))
    if not numbers:
        return INVALID
    try:
        return ast.literal_eval(numbers[-1])
    except SyntaxError:
        return INVALID


def normalize(row):
    if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("question", "answer")):
        raise ValueError("Expected question and answer strings")
    return {"question": row["question"], "answer": row["answer"]}


def serialized(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_arrow(directory):
    """Recognize both save_to_disk directories and plain Arrow IPC files."""
    errors = []
    if (directory / "state.json").exists():
        try:
            from datasets import load_from_disk
            ds = load_from_disk(str(directory))
            if len(ds) not in SIZES:
                return []
            return [normalize(row) for row in ds]
        except Exception as exc:
            errors.append(f"datasets: {exc}")
    try:
        import pyarrow as pa
        rows = []
        for path in sorted(directory.glob("*.arrow")):
            with pa.memory_map(str(path), "r") as source:
                try:
                    reader = pa.ipc.open_stream(source)
                except (pa.ArrowInvalid, OSError):
                    source.seek(0)
                    reader = pa.ipc.open_file(source)
                table = reader.read_all().select(["question", "answer"])
                rows.extend(normalize(r) for r in table.to_pylist())
        return rows
    except Exception as exc:
        errors.append(f"pyarrow: {exc}")
        raise ValueError(f"{directory}: " + " | ".join(errors)) from exc


def load_data(root):
    if not root.is_dir():
        raise ValueError(f"Missing data directory {root}")
    if all((root / f"{k}.jsonl").is_file() for k in SIZES.values()):
        result = {}
        for k in SIZES.values():
            with (root / f"{k}.jsonl").open(encoding="utf-8") as f:
                result[k] = [normalize(json.loads(line)) for line in f
                             if line.strip() and not line.startswith("#")]
        return result
    paths = sorted({p.parent for p in root.rglob("*.arrow")})
    result, sources, issues = {}, {}, []
    for path in paths:
        info = path / "dataset_info.json"
        if info.is_file():
            try:
                if str(json.loads(info.read_text(encoding="utf-8")).get("config_name", "")).lower() == "socratic":
                    continue
            except (ValueError, OSError):
                pass
        try:
            rows = load_arrow(path)
        except ValueError as exc:
            issues.append(str(exc))
            continue
        split = SIZES.get(len(rows))
        if not split:
            issues.append(f"{path}: unexpected split length or unrelated data")
            continue
        if split in result and result[split] != rows:
            raise ValueError(f"Conflicting {split} splits, specify the main GSM8K directory: "
                             f"{sources[split]} vs {path}")
        result[split], sources[split] = rows, path
    if set(result) != set(SIZES.values()):
        raise ValueError("Need train.jsonl and test.jsonl or 7473 train and 1319 test Arrow rows. "
                         "Use --prepare DIR on a host with datasets or pyarrow. "
                         + " | ".join(issues[:4]))
    return result


def build_prompts(data, limit):
    train, test = data["train"], data["test"]
    if len(train) < 5 or not 1 <= limit <= len(test):
        raise ValueError(f"Need 5 training examples and 1..{len(test)} test examples")
    examples = "".join(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in train[:5])
    prompts = [examples + f"Question: {r['question']}\nAnswer:" for r in test[:limit]]
    labels = [get_answer_value(r["answer"]) for r in test[:limit]]
    if INVALID in labels:
        raise ValueError(f"Missing numeric reference answer at test index {labels.index(INVALID)}")
    return prompts, labels


def ask(args, i, prompt, gold):
    row = dict(test_index=i, prompt_sha256=digest(prompt), gold=gold, text="", prediction=None,
               correct=False, error=None, finish_reason=None, truncated=False, completion_tokens=0)
    try:
        body = json.dumps(dict(prompt=prompt, model=args.model, **PARAMS)).encode()
        req = Request(args.base_url.rstrip("/") + "/v1/completions", body,
                      {"Content-Type": "application/json"})
        with urlopen(req, timeout=args.timeout) as response:
            result = json.load(response)
        choice = result["choices"][0]
        finish = choice["finish_reason"]
        if finish not in ("stop", "length"):
            raise ValueError(f"Unexpected finish_reason {finish!r}")
        pred = get_answer_value(choice["text"])
        row.update(text=choice["text"], finish_reason=finish, truncated=finish == "length",
                   prediction=None if pred == INVALID else pred, correct=pred == gold,
                   completion_tokens=result.get("usage", {}).get("completion_tokens", 0))
    except HTTPError as exc:
        row["error"] = f"HTTP {exc.code}: {exc.read(1024).decode(errors='replace')}"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def evaluate(args, data):
    prompts, labels = build_prompts(data, args.limit)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(ask, args, i, prompt, labels[i]) for i, prompt in enumerate(prompts)]
        rows = [f.result() for f in futures]
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    invalid = sum(r["prediction"] is None for r in rows)
    errors = sum(r["error"] is not None for r in rows)
    return dict(status="incomplete" if errors else "completed", num_questions=n, num_shots=5,
                latency=time.monotonic()-start, base_url=args.base_url, concurrency=args.concurrency,
                request_params=dict(model=args.model, **PARAMS),
                data={k: dict(rows=len(v), sha256=digest(serialized(v))) for k, v in data.items()},
                correct=correct, accuracy=correct/n, invalid_rate=invalid/n, invalid=invalid,
                errors=errors, truncated=sum(r["truncated"] for r in rows),
                total_output_tokens=sum(r["completion_tokens"] or 0 for r in rows), records=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--prepare", nargs="?", const="", metavar="DIR",
                   help="Export train.jsonl and test.jsonl locally without HTTP")
    p.add_argument("--output", type=Path, help="Results JSON, or export directory with --prepare")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="auto")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--timeout", type=float, default=600)
    args = p.parse_args()
    if args.concurrency < 1 or args.timeout <= 0:
        p.error("concurrency and timeout must be positive")
    if not args.output and not args.prepare:
        p.error("--output FILE or --prepare DIR required")
    if args.output and args.prepare:
        p.error("Specify only one output path for --prepare")
    try:
        data = load_data(args.data)
        if args.prepare is not None:
            dest = Path(args.prepare) if args.prepare else args.output
            build_prompts(data, len(data["test"]))
            dest.mkdir(parents=True, exist_ok=True)
            if any((dest / f"{k}.jsonl").exists() for k in data):
                raise ValueError(f"Refusing to overwrite train/test JSONL in {dest}")
            for k, rows in data.items():
                (dest / f"{k}.jsonl").write_text(serialized(rows), encoding="utf-8")
                print(k, len(rows), digest(serialized(rows)))
            return 0
        if any(args.output.resolve() == (args.data / f"{k}.jsonl").resolve() for k in data):
            raise ValueError("Output path must differ from input JSONL")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = evaluate(args, data)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "records"}))
        return int(bool(report["errors"]))
    except (OSError, ValueError) as exc:
        print(f"GSM8K: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
