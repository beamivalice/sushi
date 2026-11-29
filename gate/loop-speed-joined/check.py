"""The loop-speed-joined gate's verdicts. Every line is printed and appended to <out>/RESULTS; exit 1 on any difference.

  check.py <out> identity <ref arm> <arm>  every reply of <ref arm> is <arm>'s, byte for byte (text and completion tokens),
                                           and the speed of both arms' greedy DSpark replies (g1..g3, the same tokens)
  check.py <out> rows <ref arm> <arm>      every reply of <arm> (alone, and beside one or two others: <name>-c2, -c3) is
                                           <ref arm>'s <name> and <arm>'s own <name>, byte for byte; the aggregate tok/s
                                           of each wave, and the joined forwards' timings from the serve log"""
import json, os, re, statistics as st, sys

out, kind, ra, rb = sys.argv[1:5]
A, B = f"{out}/{ra}", f"{out}/{rb}"
lines, bad = [], 0


def say(s):
    lines.append(s)
    print(s, flush=True)


def text(d, n):
    p = f"{d}/{n}.txt"
    return open(p).read() if os.path.exists(p) else None


def toks(d, n):
    return json.load(open(f"{d}/{n}.json"))["usage"]["completion_tokens"]


def same(da, na, db, nb, label):
    """One verdict line: reply <na> of <da> against <nb> of <db>."""
    global bad
    x, y = text(da, na), text(db, nb)
    if x is None or y is None:
        say(f"{label}: MISSING {da if x is None else db}/{na if x is None else nb}")
        bad += 1
        return
    ok = x == y and toks(da, na) == toks(db, nb)
    bad += not ok
    at = "" if ok else f" (first diff at char {next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))})"
    say(f"{label}: {'SAME' if ok else 'DIFF'} {os.path.basename(da)}/{na} == {os.path.basename(db)}/{nb} ({len(x)} bytes, {toks(da, na)} tok){at}")


def log_of(d):
    p = f"{d}/serve.log"
    return open(p, errors="replace").read() if os.path.exists(p) else ""


def forwards(d):
    """Mean wall/route/fill/other ms of the decode forwards by row count ([expert-stream] forward= lines)."""
    rows = {}
    for line in log_of(d).splitlines():
        if "[expert-stream] forward=" in line and "wall_ms" in line:
            v = dict(re.findall(r"(\w+)=([\d.]+)", line))
            rows.setdefault(int(float(v["rows"])), []).append([float(v[k]) for k in ("wall_ms", "route_ms", "fill_ms", "other_ms")])
    parts = []
    for r in sorted(rows):
        m = [st.mean(x[i] for x in rows[r]) for i in range(4)]
        parts.append(f"{r}-row n={len(rows[r])} wall {m[0]:.1f} route {m[1]:.1f} fill {m[2]:.1f} other {m[3]:.1f} ms")
    spec = re.findall(r"route-spec: (\d+) layers kept, (\d+) rebuilt", log_of(d))
    return "; ".join(parts) + (f"; route-spec kept/rebuilt {spec[-1][0]}/{spec[-1][1]}" if spec else "")


def speed(d):
    w = json.load(open(f"{d}/walls.json"))
    g = [k for k in w if re.fullmatch(r"g\d", k)]
    dec = [w[k].get("decode_tps") for k in g]
    return sum(w[k]["completion_tokens"] for k in g) / sum(w[k]["wall_s"] for k in g), dec


names = sorted(f[:-4] for f in os.listdir(A if kind == "identity" else B) if f.endswith(".txt"))
if kind == "identity":
    for n in names:
        same(A, n, B, n, f"identity {rb}")
    for d, arm in ((A, ra), (B, rb)):
        for n in names:
            if n.endswith("x") and text(d, n[:-1]) is not None:
                say(f"identity {arm}: INFO DSpark on {'==' if text(d, n) == text(d, n[:-1]) else '!='} off for {n[:-1]}")
    sa, sb = speed(A), speed(B)
    for arm, d, s in ((ra, A, sa), (rb, B, sb)):
        say(f"identity {arm}: SPEED greedy DSpark {s[0]:.2f} tok/s (client wall, g1..g3); serve decode tok/s {['%.1f' % x if x else '-' for x in s[1]]}; {forwards(d)}")
    say(f"identity: SPEED {rb} / {ra} = {sb[0] / sa[0]:.3f}x")
else:
    for n in names:
        base = n.split("-c")[0]
        same(A, base, B, n, f"rows {rb}")
        if n != base:
            same(B, base, B, n, f"rows {rb}")
    p = f"{B}/waves.json"
    for w in json.load(open(p)) if os.path.exists(p) else []:
        per = ['%.1f' % x if x else '-' for x in w["per_request_decode_tps"]]
        say(f"rows {rb}: AGG {w['mode']:7} c={w['c']}: {w['aggregate_tps']:6.2f} tok/s ({w['tokens']} tok over {w['span_s']:.1f} s, prefill included); per-request decode tok/s {per}")
    say(f"rows {rb}: FORWARDS {forwards(B)}")
    joined = re.findall(r"joined decode tick engaged[^\n]*", log_of(B))
    say(f"rows {rb}: INFO {joined[0] if joined else 'no joined tick ran'}")
with open(f"{out}/RESULTS", "a") as f:
    f.write("\n".join(lines) + "\n")
sys.exit(1 if bad else 0)
