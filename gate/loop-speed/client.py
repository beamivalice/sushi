"""Requests for the loop-speed gate: one plan, the same requests in the same order on every server, each reply saved
(reasoning + content, and the response JSON) for a byte comparison, with the client's wall time per request."""
import argparse, json, time, urllib.request

# LiveCodeBench-like prompts (the eval's kind of request: a contest problem, thinking at effort high).
P = {
    "1": "Solve this competitive programming problem in Python. You are given an array a of n integers (1 <= n <= 2*10^5, |a_i| <= 10^9). For each i, find the number of j < i with a[j] > a[i]. Print the n answers separated by spaces. Read the input from stdin.",
    "2": "You are given an n x m grid of '.' and '#' read from stdin (1 <= n, m <= 1000). Count the connected components of '.' cells (4-directional). Write the C++ solution and explain its complexity.",
    "3": "Given a string s of length up to 2*10^5, find the length of the longest substring that contains at most k distinct characters. Write a Python function longest(s: str, k: int) -> int and test it on two examples.",
}
TURN2 = [{"role": "user", "content": P["1"]},
         {"role": "assistant", "content": "Use a Fenwick tree over the compressed values."},
         {"role": "user", "content": "Now write the full program with the Fenwick tree and fast input."}]


def plan(kind):
    """(name, messages, max_tokens, extra request fields). A name ending in x turns DSpark off for the request."""
    greedy = {"temperature": 0, "reasoning_effort": "high"}
    items = [(f"g{k}", [{"role": "user", "content": P[k]}], 300, greedy) for k in P]
    if kind == "full":
        items += [(f"g{k}x", [{"role": "user", "content": P[k]}], 300, {**greedy, "enable_mtp": False}) for k in P]
        # A second turn restores the first's prefix; a direct request runs the plain loop and skips the prefix cache.
        items += [("b", TURN2, 200, greedy),
                  ("d2", [{"role": "user", "content": P["2"]}], 160, {"temperature": 0, "enable_thinking": False})]
    sampled = {"temperature": 1.0, "top_p": 1.0, "seed": 42, "reasoning_effort": "high"}
    items += [(f"s{k}", [{"role": "user", "content": P[k]}], 200, sampled) for k in (P if kind == "full" else "1")]
    if kind == "full":
        items += [(f"s{k}x", [{"role": "user", "content": P[k]}], 200, {**sampled, "enable_mtp": False}) for k in P]
        items += [("s1b", [{"role": "user", "content": P["1"]}], 200, {**sampled, "seed": 7})]
    return items


def ask(port, msgs, max_tokens, extra):
    req = {"model": "x", "messages": msgs, "max_tokens": max_tokens, "stream": False, **extra}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(req).encode(), headers={"content-type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=7200) as f:
        d = json.load(f)
    m = d["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + "\n----\n" + (m.get("content") or ""), d, time.time() - t0


ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--plan", choices=["full", "short"], required=True)
a = ap.parse_args()
walls = {}
for name, msgs, mt, extra in plan(a.plan):
    text, d, dt = ask(a.port, msgs, mt, extra)
    if not text.strip("-\n"):
        raise SystemExit(f"empty reply to {name}")
    open(f"{a.out}/{name}.txt", "w").write(text)
    json.dump(d, open(f"{a.out}/{name}.json", "w"))
    walls[name] = {"wall_s": dt, "completion_tokens": d["usage"]["completion_tokens"]}
    print(f"  {name}: {d['usage']['completion_tokens']} tok {dt:.1f}s finish={d['choices'][0].get('finish_reason')}", flush=True)
json.dump(walls, open(f"{a.out}/walls.json", "w"), indent=1)
