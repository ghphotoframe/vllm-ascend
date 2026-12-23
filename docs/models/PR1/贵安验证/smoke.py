#!/usr/bin/env python3
"""Run Ling PR1 service checks. Python 3.9+, standard library only."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import struct
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zlib


def square(rgb, side=224):
    """RGB PNG fixture, generated directly from unfiltered scanlines."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
    data = (b"\0" + bytes(rgb) * side) * side
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b""))


def chat_content(text, media):
    if media is None:
        return text
    mime, data = media
    key = mime.split("/")[0] + "_url"
    url = "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")
    return [{"type": key, key: {"url": url}}, {"type": "text", "text": text}]


def read_stream(response, deadline):
    text, reasoning, ids, prompts, events = [], [], [], [], []
    finish = usage = None
    for raw in response:
        if time.monotonic() > deadline:
            raise TimeoutError("stream deadline exceeded")
        line = raw.decode("utf-8").strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            raise ValueError("unexpected SSE message " + line[:200])
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        obj = json.loads(payload)
        if obj.get("error"):
            raise ValueError(str(obj["error"])[:500])
        events.append(obj)
        usage = obj.get("usage") or usage
        prompts = obj.get("prompt_token_ids") or prompts
        for item in obj.get("choices", []):
            delta = item.get("delta", {})
            text.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
            ids.extend(item.get("token_ids") or [])
            finish = item.get("finish_reason") or finish
    else:
        raise ValueError("SSE ended without [DONE]")
    return {"content": "".join(text), "reasoning": "".join(reasoning), "token_ids": ids,
            "prompt_token_ids": prompts, "finish_reason": finish, "usage": usage, "events": events}


def run(args):
    base = args.base_url.rstrip("/")
    template = {"thinking": False, "enable_thinking": False} if args.thinking == "off" else {}
    report = {"base_url": base, "model": args.model, "thinking": args.thinking,
              "text_only": args.text_only, "video_requested": bool(args.video),
              "timeout": args.timeout, "started_unix": time.time(), "cases": {}}
    results = report["cases"]

    def save(name, result):
        results[name] = result
        report["counts"] = {s: sum(r["status"] == s for r in results.values())
                            for s in ("PASS", "REVIEW", "FAIL")}
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(name, result["status"], result.get("note", ""), flush=True)

    def call(path, body=None, stream=False):
        req = Request(base + path,
                      data=None if body is None else json.dumps(body, ensure_ascii=False).encode(),
                      headers={"Content-Type": "application/json"})
        start = time.monotonic()
        try:
            with urlopen(req, timeout=args.timeout) as resp:
                if path == "/health":
                    return {"http": resp.status, "body": resp.read().decode(errors="replace")}
                if stream:
                    return read_stream(resp, start + args.timeout)
                return json.load(resp)
        except HTTPError as exc:
            raise RuntimeError("HTTP %d %s" % (exc.code, exc.read(1000).decode(errors="replace"))) from exc

    for name, path in (("health", "/health"), ("models", "/v1/models")):
        try:
            response = call(path)
            if name == "models" and args.model not in [m["id"] for m in response["data"]]:
                raise ValueError("requested model missing: " + str([m["id"] for m in response["data"]]))
            save(name, {"status": "PASS", "response": response})
        except Exception as exc:
            save(name, {"status": "FAIL", "note": str(exc)})
            return 1

    def ask(prompt, expected=None, stream=False, media=None, reference=None, decode=False):
        begin = time.monotonic()
        case = {"prompt": prompt, "expected_pattern": expected, "stream": stream}
        try:
            if media:
                case["media_sha256"] = hashlib.sha256(media[1]).hexdigest()
            params = {"model": args.model, "temperature": 0, "seed": 17,
                      "return_token_ids": True, "stream": stream, "max_tokens": args.max_tokens}
            if template:
                params["chat_template_kwargs"] = template
            if stream:
                params["stream_options"] = {"include_usage": True}
            if decode:
                params["min_tokens"] = 16
            case["params"] = params
            raw = call("/v1/chat/completions",
                       {**params, "messages": [{"role": "user", "content": chat_content(prompt, media)}]},
                       stream=stream)
            if stream:
                case.update(raw)
            else:
                choice = raw["choices"][0]
                msg = choice["message"]
                case.update(content=msg.get("content") or "",
                            reasoning=msg.get("reasoning") or msg.get("reasoning_content") or "",
                            token_ids=choice.get("token_ids") or [],
                            prompt_token_ids=raw.get("prompt_token_ids") or [],
                            finish_reason=choice.get("finish_reason"), usage=raw.get("usage"))
            clean = case["content"].rsplit("</think>", 1)[-1].strip()
            case["answer"] = clean
            if not case["finish_reason"] or case["finish_reason"] == "error":
                raise ValueError("missing or error finish_reason")
            if not clean and not case["reasoning"]:
                raise ValueError("empty completion")
            notes = []
            if case["finish_reason"] == "length":
                notes.append("token budget reached")
            if not case["token_ids"]:
                notes.append("missing output token IDs")
            if decode:
                count = len(case["token_ids"]) or (case["usage"] or {}).get("completion_tokens")
                if count is None or count < 16:
                    raise ValueError("fewer than 16 output tokens")
            if expected and not re.fullmatch(expected, clean, re.IGNORECASE):
                notes.append("answer needs inspection")
            if reference:
                case["reference"] = reference
                ref = results[reference]
                if ref["status"] == "FAIL" or not ref.get("token_ids"):
                    notes.append("reference unavailable")
                elif case["token_ids"] != ref["token_ids"]:
                    notes.append("generated token IDs differ")
                if ref.get("prompt_token_ids") and case["prompt_token_ids"] and (
                        ref["prompt_token_ids"] != case["prompt_token_ids"]):
                    notes.append("prompt token IDs differ")
                if ref.get("answer") != clean:
                    notes.append("decoded text differs")
            case.update(status="REVIEW" if notes else "PASS", note=", ".join(notes))
        except Exception as exc:
            case.update(status="FAIL", note=str(exc))
        case["seconds"] = round(time.monotonic() - begin, 4)
        return case

    prompts = {"A": ("17 加 25 等于几？请只写阿拉伯数字。", r"42[。.]?"),
               "B": ("103 减 37 等于几？请只写阿拉伯数字。", r"66[。.]?")}
    for key, pair in prompts.items():
        save(key, ask(*pair))
    save("decode", ask("请依次列出从 1 到 20 的全部整数，数字之间用逗号分隔。",
                       r"[,，、\s]+".join(map(str, range(1, 21))) + r"[。.]?", decode=True))
    save("stream_A", ask(*prompts["A"], stream=True, reference="A"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {k: pool.submit(ask, *pair, reference=k) for k, pair in prompts.items()}
        for k, future in pending.items():
            save("concurrent_" + k, future.result())
    save("repeat_A", ask(*prompts["A"], reference="A"))
    if not args.text_only:
        query = "请识别这张图的主要颜色，只回答红色或蓝色。"
        for name, rgb, pattern in (("red", (255, 0, 0), r"(红色?|red)[。.]?"),
                                   ("blue", (0, 0, 255), r"(蓝色?|blue)[。.]?")):
            save(name, ask(query, pattern, media=("image/png", square(rgb))))
        if args.video:
            save("video", ask("视频先后出现哪两种颜色？请按顺序回答。", r"[^蓝]*红[^蓝]*蓝.*",
                              media=("video/mp4", args.video.read_bytes())))
    try:
        save("health_after", {"status": "PASS", "response": call("/health")})
    except Exception as exc:
        save("health_after", {"status": "FAIL", "note": str(exc)})
    return 1 if report["counts"]["FAIL"] else 2 if report["counts"]["REVIEW"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="auto")
    parser.add_argument("--output", type=Path, default=Path("smoke.json"))
    parser.add_argument("--timeout", type=float, default=180, help="socket timeout in seconds per request")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--thinking", choices=("off", "template"), default="off")
    mm = parser.add_mutually_exclusive_group()
    mm.add_argument("--text-only", action="store_true")
    mm.add_argument("--video", type=Path, help="short MP4 fixture showing red then blue")
    args = parser.parse_args()
    if args.timeout <= 0 or args.max_tokens < 16:
        parser.error("--timeout must be positive and --max-tokens must be at least 16")
    if args.video and (not args.video.is_file() or not 0 < args.video.stat().st_size <= 16 * 1024**2):
        parser.error("--video must be a non-empty red-then-blue MP4 of at most 16 MiB")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
