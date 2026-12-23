"""Run with the raw A2/ and A3/ parent directory, then a separate output directory."""

import hashlib
import json
import re
import sys
from pathlib import Path

import accuracy

base = Path(sys.argv[1]).resolve()
dest = Path(sys.argv[2]).resolve()
dest.mkdir(exist_ok=True)



def read(p):
    return json.loads(p.read_text())


def save(name, data):
    (dest / (name + ".json")).write_text(
        json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    )


def compare(a, b, kind="scores"):
    if kind == "scores":
        d = accuracy.compare(a, b)
    else:
        assert (
            a["suite"] == b["suite"]
            and set(a["records"]) == set(b["records"])
            and not (a["errors"] or b["errors"])
        )
        orig = accuracy.CASES
        accuracy.CASES = list(a["records"])
        d = accuracy.compare(
            dict(a, suite=accuracy.SUITE), dict(b, suite=accuracy.SUITE)
        )
        accuracy.CASES = orig
    detail = d["differences"]
    n = sum(r["positions"] for r in detail.values())
    d["total"] = {
        "positions": n,
        "top1_changes": sum(r["top1_changes"] for r in detail.values()),
        "mean_abs_logprob_delta": sum(
            r["mean_abs_logprob_delta"] * r["positions"] for r in detail.values()
        )
        / n,
        "max_abs_logprob_delta": max(
            r["max_abs_logprob_delta"] for r in detail.values()
        ),
        "changed_next_ids": sum(r["next_id_changed"] for r in detail.values()),
    }
    return d


def analyze(p, label):
    print(label, flush=True)
    log = (p / "server.log").read_text(errors="replace")
    flags = [
        "import vllm",
        "config.json ",
        "tokenizer.json ",
        "chat_template.jinja ",
        "quant_model_description.json ",
        "model.safetensors.index.json ",
        "quant_model_weights.safetensors.index.json ",
    ]
    lines = [
        l
        for l in log.splitlines()
        if any(l.startswith(x) for x in flags) or re.match(r"^\d+ shards", l)
    ]
    for s in [
        "Initializing a V1 LLM engine",
        "Setting attention block size",
        "Model loading took",
        "NPU KV cache size",
        "init engine (",
        "Application startup complete",
    ]:
        lines += [l[:185] for l in log.splitlines() if s in l][:1]
    lines += [l for l in log.splitlines() if "GATE_COUNTS" in l][:8]
    lines += [l for l in log.splitlines() if "LOADED_NAMES" in l][:8]
    header = (p / "init-npu.txt").read_text()
    lines += [
        l
        for l in header.splitlines()
        if "Version:" in l or "Ascend910" in l or "910B2C" in l
    ][:2]
    lines += [
        f"workers={log.count('Model loading took')} traceback={log.count('Traceback')} error_lines={log.count('ERROR')}"
    ]
    print(
        "loaded",
        log.count("Model loading took"),
        log.count("LOADED_NAMES"),
        re.findall(r"Setting attention block size to (\d+)", log)[:1],
    )
    (dest / (label + "-启动.txt")).write_text("\n".join(lines) + "\n")
    if (p / "headers.json").exists():
        h = read(p / "headers.json")
        save(label + "-文件头", h)
        print(h["gate"])
    if not (p / "smoke.json").exists():
        print("no smoke")
        return
    smoke = read(p / "smoke.json")
    print(smoke["counts"])
    save(label + "-功能", smoke)
    if not (p / "gsm8k.json").exists():
        return
    g = read(p / "gsm8k.json")
    all_rows = g["records"]
    for r in all_rows:
        t = r.pop("text")
        match = re.search(r"####\s*([0-9][0-9,]*)", t)
        r["first_marked_number"] = int(match[1].replace(",", "")) if match else None
        if r["test_index"] in (13, 70) and len(all_rows) == 100:
            r["number_after_marker"] = (
                re.search(r"####\s*([0-9.,]+)", t)[1]
                if re.search(r"####\s*([0-9.,]+)", t)
                else None
            )
            r["last_numeric_group"] = (
                re.findall(r"\d+", t.replace(",", ""))[-1]
                if re.findall(r"\d+", t.replace(",", ""))
                else None
            )
        r["output_sha256"] = hashlib.sha256(t.encode()).hexdigest()
    g["stopped_correct"] = sum(r["correct"] and not r["truncated"] for r in all_rows)
    g["miss_with_correct_first_mark"] = [
        r["test_index"]
        for r in all_rows
        if not r["correct"] and r["first_marked_number"] == r["gold"]
    ]
    g["correct_without_final_marker_match"] = [
        r["test_index"]
        for r in all_rows
        if r["correct"] and r["first_marked_number"] != r["gold"]
    ]
    assert g["correct"] == sum(r["correct"] for r in all_rows) and all(
        r["correct"] == (r["prediction"] == r["gold"]) for r in all_rows
    )
    print(
        "gsm",
        g["correct"],
        g["truncated"],
        g["invalid"],
        g["errors"],
        len(g["miss_with_correct_first_mark"]),
        g["stopped_correct"],
    )
    save(label + "-GSM8K", g)
    a = read(p / "accuracy.json")
    b = read(p / "repeat.json")
    c = read(p / "pages.json")
    print("math", a["math"], b["math"], list(a["errors"]), list(c["errors"]))
    for name, data in [("首轮", a), ("复测", b), ("跨页", c)]:
        save(label + "-" + name, data)
    if not a["errors"] and not b["errors"]:
        d = compare(a, b)
        print("same", d["total"], d["changed_answers"])
        save(label + "-重复比较", d)
    if (p / "extra.json").exists():
        e = read(p / "extra.json")
        print(
            "chat",
            [r["answer"][:30] for r in e["serial"]],
            e["same_chat_ids"],
            e.get("same_long_ids"),
        )
        save(label + "-并发", e)
    return a, c, g


for v in (32, 30, 31):
    rows = {}
    for i in (2, 3):
        p = base / f"A{i}"
        if v != 32:
            p = p / str(v)
        if not (p / "server.log").exists():
            continue
        rows[i] = analyze(p, f"3.{v - 30}-A{i}")
    if all(rows.get(i) for i in [2, 3]):
        for k in (0, 1):
            if rows[2][k]["errors"] or rows[3][k]["errors"]:
                continue
            d = compare(rows[3][k], rows[2][k], "pages" if k else "scores")
            save(f"3.{v - 30}-" + ("跨页比较" if k else "首轮比较"), d)
            print("cross", k, d["total"], d["changed_answers"])
        assert rows[2][2]["request_params"] == rows[3][2]["request_params"]
        assert rows[2][2]["data"] == rows[3][2]["data"]
        a, b = rows[2][2]["records"], rows[3][2]["records"]
        assert len(a) == len(b) and all(
            x["test_index"] == y["test_index"]
            and x["prompt_sha256"] == y["prompt_sha256"]
            and x["gold"] == y["gold"]
            for x, y in zip(a, b)
        )
        print(
            "GSM diffs",
            sum(x["correct"] != y["correct"] for x, y in zip(a, b)),
            sum(x["prediction"] != y["prediction"] for x, y in zip(a, b)),
        )
