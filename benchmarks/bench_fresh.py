"""Fresh-prompt & multi-depth benchmark (zero prompt repetition across turns) for Qwen4-35B-A3B.

Usage:
  python benchmarks/bench_fresh.py --url http://127.0.0.1:8080
  python benchmarks/bench_fresh.py --url http://127.0.0.1:8080 --depths 6000,32000
"""
import argparse, json, subprocess, time, urllib.request


def get_vram():
    ps = (
        "$d = (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum; "
        "$s = (Get-Counter '\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum; "
        "Write-Output ([math]::Round($d.Sum/1MB,1)); Write-Output ([math]::Round($s.Sum/1MB,1))"
    )
    try:
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True, timeout=10).strip().splitlines()
        return float(out[-2]), float(out[-1])
    except Exception:
        return -1.0, -1.0


def stream_chat(url, model, prompt, max_tokens=384, no_think=True, timeout=900):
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
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.perf_counter()
    first = None
    chunks = 0
    content = []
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
                c = d.get("content") or d.get("reasoning_content") or d.get("reasoning") or ""
                if c:
                    if first is None:
                        first = time.perf_counter()
                    chunks += 1
                    content.append(c)
    t1 = time.perf_counter()
    ttft = (first - t0) if first else (t1 - t0)
    gen_s = (t1 - first) if first else 0.0
    tg = (usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or chunks
    pp = (usage or {}).get("prompt_tokens") or (timings or {}).get("prompt_n") or 0
    ctps = ((tg - 1) / gen_s) if (gen_s > 0.01 and tg > 1) else 0.0
    stps = float(timings["predicted_per_second"]) if (timings and timings.get("predicted_per_second")) else None
    ptps = float(timings["prompt_per_second"]) if (timings and timings.get("prompt_per_second")) else (pp / ttft if ttft > 0.01 else 0.0)
    return {
        "pp": pp,
        "tg": tg,
        "ttft": round(ttft, 3),
        "ctps": round(ctps, 2),
        "stps": round(stps, 2) if stps else None,
        "ptps": round(ptps, 1),
        "text": "".join(content),
    }


def make_haystack(target_tokens, needle, uid):
    n_lines = max(10, int(target_tokens / 24))
    nidx = int(n_lines * 0.47)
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
    ap.add_argument("--depths", default="", help="Comma-separated target depths e.g. 6000,32000")
    args = ap.parse_args()

    # Unrelated warmup (primes expert cache with generic coding + prose, zero overlap with test prompts)
    stream_chat(
        args.url,
        args.model,
        "Write a short Python function to compute Fibonacci numbers iteratively and explain its complexity in 2 sentences.",
        max_tokens=160,
    )

    uid = str(int(time.time()))
    prompts = [
        ("code_lru", f"[{uid}-a] Write a clean Python 3 doubly-linked-list LRU cache with get, put, delete, resize, and 5 unittest tests."),
        ("code_json", f"[{uid}-b] Write a self-contained recursive-descent JSON parser in Python 3 from scratch (strings with escapes, numbers, arrays, objects, booleans, null) plus 5 test assertions."),
        ("prose_raft", f"[{uid}-c] Explain the Raft consensus algorithm in 4 detailed paragraphs covering leader election, log replication, safety invariants, and membership changes."),
    ]
    for name, p in prompts:
        r = stream_chat(args.url, args.model, p, max_tokens=384)
        print(f"[{name}] pp={r['pp']} ({r['ptps']} t/s) | tg={r['tg']} | decode={r['ctps']} t/s (srv={r['stps']}) | ttft={r['ttft']}s", flush=True)

    if args.depths:
        for d_str in args.depths.split(","):
            depth = int(d_str.strip())
            needle = f"AMBER-{depth//1000}-FALCON-7391"
            hay = make_haystack(depth, needle, f"{uid}-{depth}")
            q = f"{hay}\n\nQuestion: Look up the ARCHIVED-SERIAL entry above. On line 1, output ONLY the exact facility asset serial code. Then on lines 2-6, write a 4-sentence technical explanation of LSM-trees."
            r = stream_chat(args.url, args.model, q, max_tokens=200, timeout=900)
            ok = needle in r["text"]
            ded, sh = get_vram()
            print(f"[niah_{depth}] PASS={ok} | pp={r['pp']} ({r['ptps']} t/s, ttft={r['ttft']}s) | tg={r['tg']} | decode={r['ctps']} t/s (srv={r['stps']}) | VRAM={ded:.0f}/{sh:.0f}MiB | head={r['text'][:90]!r}", flush=True)


if __name__ == "__main__":
    main()
