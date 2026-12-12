"""Comprehensive 128K verification: unseen speed, warm code speed, ~114K NIAH, thinking, tools, and Anthropic /v1/messages.

Usage:
  python benchmarks/verify_128k.py --url http://127.0.0.1:8080
  python benchmarks/verify_128k.py --url http://127.0.0.1:8080 --full
"""
import argparse, json, time, urllib.request


def post_json(url, payload, timeout=1200):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    return data, time.perf_counter() - t0


def stream_chat(base_url, model, prompt, max_tokens=384, no_think=True, extra=None, timeout=1200):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if extra:
        payload.update(extra)
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.perf_counter()
    first = None
    content = []
    reasoning = []
    usage = timings = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            try:
                obj = json.loads(ds)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            ch = obj.get("choices") or []
            if ch:
                d = ch[0].get("delta") or {}
                c = d.get("content") or ""
                rc = d.get("reasoning_content") or d.get("reasoning") or ""
                if c or rc:
                    if first is None:
                        first = time.perf_counter()
                    if c:
                        content.append(c)
                    if rc:
                        reasoning.append(rc)
    t1 = time.perf_counter()
    ttft = (first - t0) if first else (t1 - t0)
    gen_s = (t1 - first) if first else 0.0
    tg = (usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or 0
    pp = (usage or {}).get("prompt_tokens") or (timings or {}).get("prompt_n") or 0
    ctps = ((tg - 1) / gen_s) if (gen_s > 0.01 and tg > 1) else 0.0
    stps = float(timings["predicted_per_second"]) if (timings and timings.get("predicted_per_second")) else None
    ptps = float(timings["prompt_per_second"]) if (timings and timings.get("prompt_per_second")) else (pp / ttft if ttft > 0.01 else 0.0)
    return {
        "pp": pp,
        "tg": tg,
        "ttft": round(ttft, 2),
        "ctps": round(ctps, 2),
        "stps": round(stps, 2) if stps else None,
        "ptps": round(ptps, 1),
        "text": "".join(content),
        "reasoning": "".join(reasoning),
    }


def make_haystack(n_lines, needle, uid):
    nidx = int(n_lines * 0.61)
    lines = [f"TELEMETRY ARCHIVE {uid}"]
    topics = [
        "thermal sensor bus readback nominal across rack sector",
        "network switch telemetry packet counter validated on port",
        "storage controller queue depth balanced for partition node",
        "power distribution rail voltage steady at subpanel block",
        "cooling loop pump tachometer verified in manifold zone",
    ]
    for i in range(n_lines):
        if i == nidx:
            lines.append(f"ENTRY {i:06d} [ARCHIVED-SERIAL]: The facility asset serial code recorded in this log is {needle}.")
        else:
            lines.append(f"ENTRY {i:06d} [ROUTINE]: {topics[i % len(topics)]} #{(i*37+13)%997:03d} cksum={(i*9973+17)%65521:04x} ok.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-iq3xxs-local")
    ap.add_argument("--full", action="store_true", help="Also run ~114K NIAH + thinking + tool + Anthropic /v1/messages checks")
    args = ap.parse_args()

    # 1. Cold warmup (must complete with 0 OOMs)
    w = stream_chat(args.url, args.model, "Write a short Python function to compute Fibonacci numbers iteratively and explain its complexity in 2 sentences.", max_tokens=160)
    print(f"[warmup] pp={w['pp']} | tg={w['tg']} | decode={w['ctps']} t/s (srv={w['stps']})", flush=True)

    uid = str(int(time.time()))
    prompts = [
        ("code_lru", f"[{uid}-a] Write a clean Python 3 doubly-linked-list LRU cache with get, put, delete, resize, and 5 unittest tests."),
        ("code_json", f"[{uid}-b] Write a self-contained recursive-descent JSON parser in Python 3 from scratch (strings with escapes, numbers, arrays, objects, booleans, null) plus 5 test assertions."),
        ("prose_raft", f"[{uid}-c] Explain the Raft consensus algorithm in 4 detailed paragraphs covering leader election, log replication, safety invariants, and membership changes."),
    ]
    for name, p in prompts:
        r = stream_chat(args.url, args.model, p, max_tokens=384)
        print(f"[{name}] pp={r['pp']} ({r['ptps']} t/s) | tg={r['tg']} | decode={r['ctps']} t/s (srv={r['stps']}) | ttft={r['ttft']}s", flush=True)

    # Warm code refactor pass (simulates editing existing file in a coding harness)
    r_warm = stream_chat(args.url, args.model, prompts[0][1] + "\nNow add thread safety with threading.RLock and a stats() method.", max_tokens=384)
    print(f"[code_warm] pp={r_warm['pp']} ({r_warm['ptps']} t/s) | tg={r_warm['tg']} | decode={r_warm['ctps']} t/s (srv={r_warm['stps']}) | ttft={r_warm['ttft']}s", flush=True)

    if args.full:
        # 2. ~114K-token NIAH (3350 lines ~= 113,907 tokens, safely inside 131,072)
        needle = "COBALT-128K-SIGNAL-8492"
        hay = make_haystack(3350, needle, f"{uid}-114k")
        q = f"{hay}\n\nQuestion: Look up the ARCHIVED-SERIAL entry in the telemetry archive above. On line 1, print ONLY the exact facility asset serial code. On lines 2-5, write a concise 3-sentence summary of how Raft guarantees log matching."
        r114 = stream_chat(args.url, args.model, q, max_tokens=200, timeout=1200)
        ok = needle in r114["text"]
        print(f"[niah_114k] PASS={ok} | pp={r114['pp']} ({r114['ptps']} t/s, ttft={r114['ttft']}s) | tg={r114['tg']} | decode={r114['ctps']} t/s (srv={r114['stps']}) | head={r114['text'][:120]!r}", flush=True)

        # 3. Thinking ON check (reasoning_effort: low)
        rt = stream_chat(
            args.url,
            args.model,
            "If a train travels 180 km in 2 hours and then 150 km in 1.5 hours, what is its average speed for the whole trip? Give the final number in km/h.",
            max_tokens=256,
            no_think=False,
            extra={"reasoning_effort": "low"},
        )
        print(f"[think_low] tg={rt['tg']} | decode={rt['ctps']} t/s | has_reasoning={len(rt['reasoning'])>0} ({len(rt['reasoning'])} chars) | ans={rt['text'][:100]!r}", flush=True)

        # 4. OpenAI Tool Calling check
        tool_req = {
            "model": args.model,
            "messages": [{"role": "user", "content": "What is the current weather in Toronto, Canada? Use the get_weather tool."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }],
            "temperature": 0.0,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        td, dt = post_json(f"{args.url.rstrip('/')}/v1/chat/completions", tool_req)
        tc = td["choices"][0]["message"].get("tool_calls")
        print(f"[tool_call] OK={bool(tc)} | dt={dt:.2f}s | calls={tc}", flush=True)

        # 5. Anthropic /v1/messages check (for Claude Code)
        anth_req = {
            "model": args.model,
            "max_tokens": 96,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Reply with exactly: ANTHROPIC_OK and the sum of 17 + 25."}],
        }
        ad, dt = post_json(f"{args.url.rstrip('/')}/v1/messages", anth_req)
        print(f"[anthropic_messages] OK={ad.get('type')=='message'} | dt={dt:.2f}s | content={ad.get('content')}", flush=True)


if __name__ == "__main__":
    main()
