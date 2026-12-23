"""Compare fixed prompts across a cache page, plus serial and concurrent generation."""
import argparse
import concurrent.futures
import hashlib
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen

import accuracy
from smoke import square, chat_content

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", default="http://127.0.0.1:8000")
parser.add_argument("--label", required=True)
parser.add_argument("--page", type=int, default=512)
parser.add_argument("--text-only", action="store_true")
args = parser.parse_args()
args.timeout = 240
args.model = "auto"
page = args.page
accuracy.LENGTHS = (page-1, page, page+1, page*2+1)
accuracy.SOURCE *= 3
accuracy.QUESTIONS = []
report = accuracy.collect(args)
report["suite"] = f"ling-pr1-pages-{page}"
Path("pages.json").write_text(json.dumps(report))
print("pages", list(report["records"]), report["errors"], flush=True)


def call(route, **params):
    b = json.dumps(dict(model="auto", **params)).encode() if params else None
    req = Request(args.base_url+route, b, {"Content-Type": "application/json"})
    with urlopen(req, timeout=240) as f:
        return json.load(f) if b else f.read().decode()


def chat(prompt, media=None):
    r = call("/v1/chat/completions", temperature=0, seed=17, max_tokens=64,
             chat_template_kwargs={"enable_thinking": False}, return_token_ids=True,
             messages=[dict(role="user", content=chat_content(prompt, media))])
    c = r["choices"][0]
    return {"question": prompt, "answer": c["message"]["content"], "ids": c["token_ids"],
            "finish_reason": c["finish_reason"], "usage": r["usage"]}


def metrics():
    text = call("/metrics")
    return {k: float(v) for k, v in re.findall(
        r'^(vllm:iteration_tokens_total_(?:sum|count|bucket)\{[^}]+\}) ([0-9.e+]+)', text, re.M)}


def generate(prompts):
    start = metrics()
    r = call("/v1/completions", prompt=prompts, max_tokens=16, min_tokens=16,
             return_token_ids=True, seed=42, temperature=0, add_special_tokens=False)
    end = metrics()
    choices = sorted(r["choices"], key=lambda c: c["index"])
    assert len(choices) == len(prompts)
    for prompt, choice in zip(prompts, choices):
        assert choice["prompt_token_ids"] == prompt
        assert len(choice["token_ids"]) == 16
    return dict(ids=[c["token_ids"] for c in choices],
                metrics={k: v-start[k] for k, v in end.items() if k in start and v != start[k]})


q = "81 / 9 + 5 = ? 请只写阿拉伯数字。"
prompts = [(q, None), ("选择正确的计算结果，只回答 A 或 B。\n81 / 9 + 5 = ?\nA. 13\nB. 14\n答案：", None)]
if not args.text_only:
    prompts.append(("请识别这张图的主要颜色，只回答红色或蓝色。", ("image/png", square((0,0,255)))))
out = {"serial": [chat(*p) for p in prompts]}
with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
    out["concurrent"] = list(ex.map(lambda p: chat(*p), prompts))
out["same_chat_ids"] = [a["ids"] == b["ids"] for a, b in zip(out["serial"], out["concurrent"])]
print("chat", [c["answer"] for c in out["serial"]], out["same_chat_ids"], flush=True)
Path("extra.json").write_text(json.dumps(out, ensure_ascii=False))
ids = call("/tokenize", prompt=accuracy.SOURCE, add_special_tokens=False)["tokens"]
assert len(ids) >= 2404
inputs = [ids[:2304], ids[100:2404]]
out["prompt_sha256"] = [hashlib.sha256(json.dumps(x).encode()).hexdigest() for x in inputs]
out["long"] = [generate([x]) for x in inputs]
out["pair"] = generate(inputs)
out["same_long_ids"] = [a["ids"][0] == b for a, b in zip(out["long"], out["pair"]["ids"])]
print("long", out["same_long_ids"], flush=True)
Path("extra.json").write_text(json.dumps(out, ensure_ascii=False))
