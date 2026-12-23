#!/usr/bin/env python3
"""Collect fixed-token scores on one server or compare two saved runs offline."""
import argparse
import json
import math
import sys
from pathlib import Path
from urllib.request import Request, urlopen

SUITE = "ling-pr1-fixed-v1"
QUESTIONS = [
    ("17 + 25", 42, 41, "A"), ("56 - 19", 38, 37, "B"),
    ("12 * 9", 118, 108, "B"), ("144 / 12", 12, 11, "A"),
    ("7 * 8 + 2", 58, 56, "A"), ("81 / 9 + 5", 13, 14, "B"),
    ("102 - 33", 68, 69, "B"), ("(25 + 15) / 5", 8, 7, "A"),
]
LENGTHS = (127, 128, 129, 257)
CASES = [f"text-{n}" for n in LENGTHS] + [f"math-{i+1}" for i in range(len(QUESTIONS))]
SOURCE = "".join(
    f"第{i}天，车站收到{i+17}件包裹，送出{i+2}件。The train arrived at platform {i%7+1}.\n"
    for i in range(1, 50)
)


def require(test, message):
    if not test:
        raise ValueError(message)


def collect(args):
    run = {"suite": SUITE, "model": args.model, "label": args.label,
           "base_url": args.base_url, "records": {}, "errors": {}}

    def post(path, **params):
        data = json.dumps(dict(model=args.model, **params)).encode()
        req = Request(args.base_url.rstrip("/") + path, data, {"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=args.timeout) as response:
                return json.load(response)
        except Exception as exc:
            body = exc.read(1024).decode(errors="replace") if hasattr(exc, "read") else ""
            raise RuntimeError(f"{path} {exc} {body}") from exc

    def tokenize(text):
        ids = post("/tokenize", prompt=text, add_special_tokens=False)["tokens"]
        require(ids and all(isinstance(i, int) for i in ids), "invalid tokenizer output")
        return ids

    def score(ids):
        obj = post("/v1/completions", prompt=ids, max_tokens=1, temperature=0,
                   seed=42, stream=False, add_special_tokens=False,
                   prompt_logprobs=5, return_token_ids=True)
        c = obj["choices"][0]
        require(c["prompt_token_ids"] == ids, "server changed prompt IDs")
        rows = c["prompt_logprobs"]
        require(len(rows) == len(ids) and rows[0] is None, "invalid prompt_logprobs length or first row")
        require(len(c["token_ids"]) == 1, "missing generated ID")
        lp, top = [], []
        for i, row in enumerate(rows[1:], 1):
            values = {int(k): float(v["logprob"]) for k, v in row.items()}
            require(all(math.isfinite(x) for x in values.values()), f"nonfinite score at {i}")
            require(ids[i] in values, f"missing score at {i}")
            lp.append(values[ids[i]])
            top.append(next((int(k) for k, v in row.items() if v.get("rank") == 1),
                            max(values, key=values.get)))
        return {"ids": ids, "forced_logprobs": lp, "top1_ids": top, "next_id": c["token_ids"][0]}

    try:
        source = tokenize(SOURCE)
        require(len(source) >= max(LENGTHS), "source too short")
    except Exception as exc:
        run["errors"]["text-tokenize"] = str(exc)
    else:
        for n in LENGTHS:
            key = f"text-{n}"
            try:
                run["records"][key] = {"scores": {"text": score(source[:n])}}
            except Exception as exc:
                run["errors"][key] = str(exc)

    try:
        suffix = {k: tokenize(k) for k in "AB"}
        require(all(len(s) == 1 for s in suffix.values()) and suffix["A"] != suffix["B"],
                "A and B must be distinct single tokens")
    except Exception as exc:
        run["errors"]["math-tokenize"] = str(exc)
    else:
        for i, (expr, a, b, gold) in enumerate(QUESTIONS, 1):
            key = f"math-{i}"
            try:
                prompt = f"选择正确的计算结果，只回答 A 或 B。\n{expr} = ?\nA. {a}\nB. {b}\n答案："
                prefix = tokenize(prompt)
                scores = {k: score(prefix + suffix[k]) for k in "AB"}
                x, y = (scores[k]["forced_logprobs"][-1] for k in "AB")
                choice = "A" if x > y else "B" if x < y else "tie"
                run["records"][key] = {"prompt": prompt, "scores": scores, "gold": gold,
                                       "choice": choice, "margin_A_minus_B": x-y}
            except Exception as exc:
                run["errors"][key] = str(exc)
    math_rows = [v for v in run["records"].values() if "gold" in v]
    run["math"] = {"correct": sum(r["choice"] == r["gold"] for r in math_rows),
                   "answered": len(math_rows), "total": len(QUESTIONS)}
    return run


def compare(ref, cur):
    require(ref["suite"] == cur["suite"] == SUITE, "different suites")
    require(ref["model"] == cur["model"], "different served model names")
    for run in [ref, cur]:
        require(not run["errors"] and set(run["records"]) == set(CASES),
                f"incomplete run {run['label']}: {run['errors']}")
    result = {"reference": ref["label"], "candidate": cur["label"],
              "reference_math": ref["math"], "candidate_math": cur["math"],
              "changed_answers": [], "first_top1_difference": None,
              "first_logprob_difference": None, "differences": {}}
    for key in CASES:
        a, b = (run["records"][key] for run in [ref, cur])
        if a.get("choice") != b.get("choice"):
            result["changed_answers"].append([key, a["choice"], b["choice"]])
        keys = ("text",) if key.startswith("text-") else ("A", "B")
        for label in keys:
            path = key + "/" + label
            x, y = a["scores"][label], b["scores"][label]
            if x["ids"] != y["ids"]:
                j = next((i for i, (u, v) in enumerate(zip(x["ids"], y["ids"])) if u != v),
                         min(len(x["ids"]), len(y["ids"])))
                raise ValueError(f"{path} input ID mismatch at {j}: {x['ids'][j:j+1]} vs {y['ids'][j:j+1]}")
            n = len(x["ids"])
            require(n > 1 and all(len(z[k]) == n-1 for z in [x, y]
                                  for k in ["forced_logprobs", "top1_ids"]), f"{path} invalid rows")
            dx = [abs(u-v) for u, v in zip(x["forced_logprobs"], y["forced_logprobs"])]
            require(all(math.isfinite(d) for d in dx), f"{path} invalid score")
            flips = [i for i, (u, v) in enumerate(zip(x["top1_ids"], y["top1_ids"]), 1) if u != v]
            if flips and result["first_top1_difference"] is None:
                i = flips[0]
                result["first_top1_difference"] = [path, i, x["top1_ids"][i-1], y["top1_ids"][i-1]]
            if any(dx) and result["first_logprob_difference"] is None:
                j = next(i for i, d in enumerate(dx) if d)
                result["first_logprob_difference"] = [path, j+1, x["forced_logprobs"][j], y["forced_logprobs"][j]]
            result["differences"][path] = {
                "positions": n-1, "top1_changes": len(flips), "first_top1_position": flips[0] if flips else None,
                "mean_abs_logprob_delta": sum(dx)/len(dx), "max_abs_logprob_delta": max(dx),
                "max_delta_position": dx.index(max(dx))+1 if any(dx) else None,
                "last_abs_logprob_delta": dx[-1], "next_ids": [x["next_id"], y["next_id"]],
                "next_id_changed": x["next_id"] != y["next_id"],
            }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="auto")
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--label", default="")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--reference", type=Path, help="saved reference run")
    p.add_argument("--candidate", type=Path, help="saved candidate run for offline comparison")
    args = p.parse_args()
    if args.candidate and not args.reference:
        p.error("--candidate requires --reference")
    if any(f and f.resolve() == args.output.resolve() for f in [args.reference, args.candidate]):
        p.error("output must differ from inputs")
    report = {"errors": {}}
    try:
        if args.candidate:
            current = json.loads(args.candidate.read_text(encoding="utf-8"))
        else:
            current = report = collect(args)
        if args.reference:
            report["comparison"] = compare(json.loads(args.reference.read_text(encoding="utf-8")), current)
            report["status"] = "compared_no_acceptance_threshold"
        else:
            report["status"] = "collected_without_reference"
    except Exception as exc:
        report["errors"]["comparison"] = str(exc)
    if report["errors"]:
        report["status"] = "incomplete"
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(report["status"], report.get("math", ""), report["errors"])
    return int(bool(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())
