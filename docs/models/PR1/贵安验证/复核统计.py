import json
import math
from collections import Counter
from pathlib import Path

out = Path(__file__).resolve().parent / "结果"


def read(k):
    return json.loads((out / (k + ".json")).read_text())


def totals(x):
    d = x["differences"]
    n = sum(r["positions"] for r in d.values())
    top = sum(r["top1_changes"] for r in d.values())
    largest = max(r["max_abs_logprob_delta"] for r in d.values())
    changed = sum(r["next_id_changed"] for r in d.values())
    assert n == x["total"]["positions"] and top == x["total"]["top1_changes"]
    assert math.isfinite(largest)
    return f"{top}/{n}  {changed}/{len(d)}  {largest:.5f}"


for version in ("3.0", "3.1", "3.2"):
    gs = []
    for device in ("A2", "A3"):
        key = f"{version}-{device}"
        status = read(key + "-功能")["counts"]
        a = read(key + "-首轮")
        b = read(key + "-复测")
        c = read(key + "-跨页")
        ext = read(key + "-并发")
        assert not (a["errors"] or b["errors"] or c["errors"])
        for name, record in a["records"].items():
            for letter, score in record["scores"].items():
                assert b["records"][name]["scores"][letter]["ids"] == score["ids"]
        g = read(key + "-GSM8K")
        assert g["correct"] == sum(r["prediction"] == r["gold"] for r in g["records"])
        assert g["truncated"] == sum(r["truncated"] for r in g["records"])
        assert g["errors"] == sum(r["error"] is not None for r in g["records"])
        assert g["invalid"] == sum(r["prediction"] is None for r in g["records"])
        assert g["miss_with_correct_first_mark"] == [
            r["test_index"]
            for r in g["records"]
            if r["first_marked_number"] == r["gold"] and not r["correct"]
        ]
        print(
            key,
            "功能",
            status,
            "选择题",
            a["math"]["correct"],
            b["math"]["correct"],
            "长输入、聊天编号一致",
            ext["same_long_ids"],
            ext["same_chat_ids"],
        )
        print(
            "  GSM8K 答对、截断、无数字、请求失败、标记处对但判错",
            g["correct"],
            g["truncated"],
            g["invalid"],
            g["errors"],
            len(g["miss_with_correct_first_mark"]),
        )
        print(
            "  重发时首选变化、下一词变化、最大绝对差", totals(read(key + "-重复比较"))
        )
        gs.append(g)
    assert (
        gs[0]["data"] == gs[1]["data"]
        and gs[0]["request_params"] == gs[1]["request_params"]
    )
    left, right = gs[0]["records"], gs[1]["records"]
    assert len(left) == len(right)
    pairs = list(zip(left, right))
    assert all(
        (a["prompt_sha256"], a["gold"]) == (b["prompt_sha256"], b["gold"])
        for a, b in pairs
    )
    print("  A2 与 A3 首轮比较", totals(read(version + "-首轮比较")))
    print("  A2 与 A3 实际页大小附近的比较", totals(read(version + "-跨页比较")))
    print(
        "  A2 与 A3 答题对错组合",
        dict(Counter((a["correct"], b["correct"]) for a, b in pairs)),
    )

# The last token is A or B. Each preceding position is conditioned on identical IDs.
for path in sorted(out.glob("3.*-A?-首轮.json")):
    records = json.loads(path.read_text())["records"]
    changed = changes = count = 0
    largest = 0.0
    for i in range(1, 9):
        pair = records[f"math-{i}"]["scores"]
        a, b = pair["A"], pair["B"]
        assert a["ids"][:-1] == b["ids"][:-1]
        assert a["ids"][-1] != b["ids"][-1]
        delta = [
            abs(x - y)
            for x, y in zip(a["forced_logprobs"][:-1], b["forced_logprobs"][:-1])
        ]
        changed += any(delta)
        count += len(delta)
        changes += sum(x != y for x, y in zip(a["top1_ids"][:-1], b["top1_ids"][:-1]))
        largest = max(largest, max(delta))
    print(
        path.stem,
        "共同题干分数变化题数",
        changed,
        "首选变化",
        changes,
        "位置数",
        count,
        "最大绝对差",
        round(largest, 6),
    )
