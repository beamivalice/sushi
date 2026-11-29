"""The gate's verdicts and the speed table. usage: compare.py <out dir> <label> <arm dir A> <arm dir B> [identity|speed]

identity: every reply in A is B's, byte for byte (text and completion tokens); exit 1 on a difference.
Both: each arm's own DSpark-on and DSpark-off replies (g1 vs g1x, s1 vs s1x) are compared as INFO, and the speed of
the greedy DSpark replies (identical tokens in both arms) is printed from the client's walls and the serve logs.
Every line is appended to <out>/RESULTS."""
import json, os, re, statistics as st, sys

out, job, a, b = sys.argv[1:5]
mode = sys.argv[5] if len(sys.argv) > 5 else "identity"
A, B = f"{out}/{a}", f"{out}/{b}"
lines, bad = [], 0


def say(s):
    lines.append(s)
    print(s)


def text(d, n):
    p = f"{d}/{n}.txt"
    return open(p).read() if os.path.exists(p) else None


def toks(d, n):
    return json.load(open(f"{d}/{n}.json"))["usage"]["completion_tokens"]


names = sorted(f[:-4] for f in os.listdir(A) if f.endswith(".txt"))
if mode == "identity":
    for n in names:
        x, y = text(A, n), text(B, n)
        if y is None:
            say(f"{job}: MISSING {b}/{n}")
            bad += 1
            continue
        same = x == y and toks(A, n) == toks(B, n)
        bad += not same
        at = "" if same else f" (first diff at char {next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))})"
        say(f"{job}: {'SAME' if same else 'DIFF'} {a} == {b} {n} ({len(x)} bytes, {toks(A, n)} tok){at}")
for d, arm in ((A, a), (B, b)):
    for n in names:
        if n.endswith("x") and text(d, n[:-1]) is not None:
            say(f"{job}: INFO {arm} DSpark on {'==' if text(d, n) == text(d, n[:-1]) else '!='} off for {n[:-1]}")


def speed(d):
    w = json.load(open(f"{d}/walls.json"))
    g = [k for k in w if re.fullmatch(r"g\d", k)]
    tok = sum(w[k]["completion_tokens"] for k in g)
    wall = sum(w[k]["wall_s"] for k in g)
    log = open(f"{d}/serve.log", errors="replace").read()
    dec = [float(x) for x in re.findall(r"decode: ([\d.]+) tok/s", log)][: len(g)]
    ver = [float(x) for x in re.findall(r"\[spec-stats\] mode=dspark attempts=.*?verify_ms=([\d.]+)", log)][: len(g)]
    rows = {}
    for line in log.splitlines():
        if "[expert-stream] forward=" in line and "wall_ms" in line:
            v = dict(re.findall(r"(\w+)=([\d.]+)", line))
            rows.setdefault(v["rows"], []).append([float(v[k]) for k in ("wall_ms", "route_ms", "fill_ms", "other_ms")])
    br = ""
    if "3" in rows:
        m = [st.mean(r[i] for r in rows["3"]) for i in range(4)]
        br = f"; 3-row forwards n={len(rows['3'])} wall {m[0]:.1f} route {m[1]:.1f} fill {m[2]:.1f} other {m[3]:.1f} ms"
    spec = re.findall(r"route-spec: (\d+) layers kept, (\d+) rebuilt", log)
    pf = re.findall(r"\[dsv41\] expert prefetch (on|off)", log)
    return tok / wall, dec, ver, br + (f"; route-spec kept/rebuilt {spec[-1][0]}/{spec[-1][1]}" if spec else "") + (f"; prefetch {pf[0]}" if pf else "")


sa, sb = speed(A), speed(B)
for arm, s in ((a, sa), (b, sb)):
    say(f"{job}: SPEED {arm} greedy DSpark {s[0]:.2f} tok/s (client wall, g1..g3); serve decode tok/s {s[1]}; verify_ms {s[2]}{s[3]}")
say(f"{job}: SPEED {b} / {a} = {sb[0] / sa[0]:.3f}x")
with open(f"{out}/RESULTS", "a") as f:
    f.write("\n".join(lines) + "\n")
sys.exit(1 if bad else 0)
