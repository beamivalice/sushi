"""Requests of the loop-speed-joined gate, the same on every server so every reply can be compared byte for byte.

seq:  the plan's requests one at a time (the eval's shape, and the deployed build's references).
rows: a short wave of three first (the joined widths' kernels and the expert cache warm outside the timings), then per
      mode each prompt alone (g1..g3, s1..s3: the same requests as seq), two at once (g1-c2, g2-c2) and three at once
      (g1-c3..g3-c3). waves.json holds each wave's aggregate tok/s: completion tokens over the wall from the first
      request's start to the last one's end (prefill included).
Each reply is saved as <name>.txt (reasoning + content) and <name>.json; walls.json has each request's wall time."""
import argparse, json, threading, time, urllib.request

# LiveCodeBench-like prompts (the eval's kind of request: a contest problem, thinking at effort high).
P = {
    "1": "Solve this competitive programming problem in Python. You are given an array a of n integers (1 <= n <= 2*10^5, |a_i| <= 10^9). For each i, find the number of j < i with a[j] > a[i]. Print the n answers separated by spaces. Read the input from stdin.",
    "2": "You are given an n x m grid of '.' and '#' read from stdin (1 <= n, m <= 1000). Count the connected components of '.' cells (4-directional). Write the C++ solution and explain its complexity.",
    "3": "Given a string s of length up to 2*10^5, find the length of the longest substring that contains at most k distinct characters. Write a Python function longest(s: str, k: int) -> int and test it on two examples.",
}
TURN2 = [{"role": "user", "content": P["1"]},
         {"role": "assistant", "content": "Use a Fenwick tree over the compressed values."},
         {"role": "user", "content": "Now write the full program with the Fenwick tree and fast input."}]
GREEDY = {"temperature": 0, "reasoning_effort": "high"}
SAMPLED = {"temperature": 1.0, "top_p": 1.0, "seed": 42, "reasoning_effort": "high"}
# mode -> (name prefix, request fields, max_tokens)
MODES = {"greedy": ("g", GREEDY, 300), "sampled": ("s", SAMPLED, 200)}


def one(k, mode):
    pre, extra, n = MODES[mode]
    return (f"{pre}{k}", [{"role": "user", "content": P[k]}], n, extra)


def seq_plan(kind):
    """(name, messages, max_tokens, extra request fields). A name ending in x turns DSpark off for the request."""
    items = [one(k, "greedy") for k in P] + [one(k, "sampled") for k in P]
    if kind == "full":
        items += [(f"g{k}x", [{"role": "user", "content": P[k]}], 300, {**GREEDY, "enable_mtp": False}) for k in P]
        items += [(f"s{k}x", [{"role": "user", "content": P[k]}], 200, {**SAMPLED, "enable_mtp": False}) for k in P]
        # A second turn, and a direct request (no thinking).
        items += [("b", TURN2, 200, GREEDY), ("d2", [{"role": "user", "content": P["2"]}], 160, {"temperature": 0, "enable_thinking": False}),
                  ("s1b", [{"role": "user", "content": P["1"]}], 200, {**SAMPLED, "seed": 7})]
    return items


def ask(port, msgs, max_tokens, extra):
    req = {"model": "x", "messages": msgs, "max_tokens": max_tokens, "stream": False, **extra}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(req).encode(), headers={"content-type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=7200) as f:
        d = json.load(f)
    m = d["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + "\n----\n" + (m.get("content") or ""), d, t0, time.time()


ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--shape", choices=["seq", "rows"], required=True)
ap.add_argument("--plan", choices=["quick", "full"], required=True)
a = ap.parse_args()
walls, failed = {}, []


def run(name, msgs, mt, extra, save=True):
    try:
        text, d, t0, t1 = ask(a.port, msgs, mt, extra)
    except Exception as e:  # a failed request is a failed gate, never a skipped one
        failed.append(f"{name}: {e}")
        return
    if not text.strip("-\n"):
        failed.append(f"{name}: empty reply")
        return
    if not save:
        return
    open(f"{a.out}/{name}.txt", "w").write(text)
    json.dump(d, open(f"{a.out}/{name}.json", "w"))
    n = d["usage"]["completion_tokens"]
    walls[name] = {"t0": t0, "t1": t1, "wall_s": t1 - t0, "completion_tokens": n, "decode_tps": (d.get("timings") or {}).get("predicted_per_second")}
    print(f"  {name}: {n} tok {t1 - t0:.1f}s finish={d['choices'][0].get('finish_reason')}", flush=True)


def wave(items, save=True):
    ths = [threading.Thread(target=run, args=(*it, save)) for it in items]
    for t in ths:
        t.start()
    for t in ths:
        t.join()


if a.shape == "seq":
    for it in seq_plan(a.plan):
        run(*it)
else:
    waves = []
    wave([(f"warm{k}", one(k, "greedy")[1], 24, GREEDY) for k in P], save=False)
    for mode in MODES:
        for k in P:
            run(*one(k, mode))
        for c in (2, 3):
            items = [(f"{name}-c{c}", m, n, x) for name, m, n, x in (one(k, mode) for k in list(P)[:c])]
            wave(items)
            got = [walls[it[0]] for it in items if it[0] in walls]
            if len(got) == c:
                span = max(w["t1"] for w in got) - min(w["t0"] for w in got)
                waves.append({"mode": mode, "c": c, "tokens": sum(w["completion_tokens"] for w in got), "span_s": span,
                              "aggregate_tps": sum(w["completion_tokens"] for w in got) / span, "per_request_decode_tps": [w["decode_tps"] for w in got]})
        solo = [walls[n] for n in (one(k, mode)[0] for k in P) if n in walls]
        if solo:
            # c = 1: the three alone, back to back.
            wall = sum(w["wall_s"] for w in solo)
            waves.append({"mode": mode, "c": 1, "tokens": sum(w["completion_tokens"] for w in solo), "span_s": wall,
                          "aggregate_tps": sum(w["completion_tokens"] for w in solo) / wall, "per_request_decode_tps": [w["decode_tps"] for w in solo]})
    json.dump(waves, open(f"{a.out}/waves.json", "w"), indent=1)
json.dump(walls, open(f"{a.out}/walls.json", "w"), indent=1)
if failed:
    print("FAILED requests: " + "; ".join(failed), flush=True)
    raise SystemExit(1)
