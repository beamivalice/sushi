#!/usr/bin/env python3
# sushi-test: tier=tool
"""Write a `sushi kld compare` teacher fixture for Mistral 5 from the torch reference of the official model math
(`tests/mistral5_reference.py`), run over the raw upstream checkpoint (`params.json` + `consolidated*`).

The reference has no KV cache, so it does not generate: each prompt's continuation is teacher-forced and scored by
one forward over `prompt + continuation[:-1]`. Prompts and continuations come from either

  --capture DIR   a `sushi kld capture` fixture: its prompt ids and Sushi's greedy continuation, scored as given.
                  Each prompt's ids are checked against mistral_common's own rendering of `prompt.txt` (template at
                  reasoning effort low/high/max, or raw text for a `--no-template` capture); a mismatch is printed
                  with its first differing token. A `prompt_ids` capture (empty `prompt.txt`) is not checked.
  --prompts FILE  a .jsonl of {"id", "prompt_ids", "continuation_ids"} lines, used as given.

The fixture has the layout `sushi kld capture` writes (baseline.json, prompts/NN_<id>/{prompt,generated}_tokens.txt,
logits.f32 with one full-vocabulary f32 row per continuation token), so `sushi kld compare --fixture` reads it.
Reruns skip prompts whose logits are already complete.

    MODEL="$SUSHI_MODELS_DIR/NemoChonk-Nano-95B-A7B-Preview"
    sushi kld capture --model "$MODEL" --prompts standard4 --tokens 48 --out mistral5-sushi-self
    python3 tests/mistral5_kld_teacher.py --model "$MODEL" --capture mistral5-sushi-self --out mistral5-teacher
    sushi kld compare --model "$MODEL" --fixture mistral5-teacher --json kld.json

    # the grouped expert evaluation used here against the reference's per-token one, on a tiny random checkpoint
    python3 tests/mistral5_kld_teacher.py selftest --tiny-dir "$TMPDIR/mistral5-tiny"

The KV cache defaults to the checkpoint's FP8 mode (`dsa.fp8_kv_cache`); `--bf16-kv` scores against a BF16 cache.
"""
import argparse
import importlib.util
import json
import os
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
SCHEMA = "mlx-serve-kld-baseline-v1"


def load_reference():
    spec = importlib.util.spec_from_file_location("mistral5_reference", HERE / "mistral5_reference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ref = load_reference()
F32, BF16 = ref.F32, ref.BF16


def moe_ffn_grouped(p, raw, pre, ffn_in, shortcut, m):
    """`ref.moe_ffn` with each picked expert dequantized once per layer and run over all of its rows together.
    Routing, weights and the slot-order f32 sum are the reference's; only the matmul batching differs."""
    T = ffn_in.shape[0]
    scale = p.get("squared_relu_tanh_clamp_scale", 16.0)
    shared = ref.mm(ref.clamped_relu2(ref.mm(ffn_in, ref.linear_weight(raw, pre + "shared_experts.w1")), scale),
                    ref.linear_weight(raw, pre + "shared_experts.w2"))
    logits = shortcut.to(F32) @ raw.get(pre + "gate.weight").to(F32).T
    scores = torch.sigmoid(logits)
    bias = raw.get(pre + "router_biases").to(F32)
    keys = (logits + bias) if m.get("router_bias_space", "score") == "logit" else (scores + bias)
    k = m["num_experts_per_tok"]
    # Descending stable sort: equal keys keep the lower expert first, the reference's (-key, e) order.
    order = torch.sort(keys, dim=1, descending=True, stable=True).indices[:, :k]
    latent = ref.mm(shortcut, raw.get(pre + "routed_expert_down_proj.weight"))
    weights = torch.empty(T, k, dtype=F32)
    picks = []
    for t in range(T):
        ids = order[t].tolist()
        w = scores[t, ids]
        weights[t] = w / w.sum() * m["routed_scale"]
        picks.append(ids)
    slots = torch.zeros(T, k, latent.shape[1], dtype=F32)
    for e in torch.unique(order).tolist():
        rows, cols = (order == e).nonzero(as_tuple=True)
        ep = f"{pre}experts.{e}."
        w1 = ref.mxfp4(raw.get(ep + "w1.weight"), raw.get(ep + "w1.weight_scale"))
        w2 = ref.mxfp4(raw.get(ep + "w2.weight"), raw.get(ep + "w2.weight_scale"))
        h = ref.clamped_relu2(ref.mm(latent[rows], w1), scale)
        slots[rows, cols] = weights[rows, cols][:, None] * ref.mm(h, w2).to(F32)
    routed = torch.zeros(T, latent.shape[1], dtype=F32)
    for s in range(k):
        routed += slots[:, s]
    routed = ref.rms_norm(routed.to(BF16), raw.get(pre + "routed_expert_norm.weight"), p["norm_eps"])
    up = ref.mm(routed, raw.get(pre + "routed_expert_up_proj.weight"))
    return up, shared, picks


def read_ids(path):
    text = path.read_text().strip()
    return [int(x) for x in text.split(",") if x.strip()] if text else []


def sanitize(s):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)


class Renderer:
    """mistral_common's rendering of a prompt text: the chat template at each reasoning effort, or the raw text."""

    def __init__(self, model_dir):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        self.tok = MistralTokenizer.from_file(str(pathlib.Path(model_dir) / "tekken.json"))

    def candidates(self, text):
        from mistral_common.protocol.instruct.messages import UserMessage
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        for effort in ("high", "low", "max"):
            r = self.tok.encode_chat_completion(ChatCompletionRequest(messages=[UserMessage(content=text)], reasoning_effort=effort))
            yield f"template:{effort}", r.tokens
        yield "raw", self.tok.instruct_tokenizer.tokenizer.encode(text, bos=False, eos=False)

    def match(self, text, ids):
        """The matching rendering's name, else a note naming the rendering sharing the longest prefix with `ids` and
        the first token where they part."""
        best = None
        for name, cand in self.candidates(text):
            if cand == ids:
                return name, None
            n = next((i for i, (a, b) in enumerate(zip(cand, ids)) if a != b), min(len(cand), len(ids)))
            if best is None or n > best[1]:
                best = (name, n, cand)
        name, n, cand = best
        piece = lambda seq: repr(self.tok.decode(seq[n:n + 1])) if n < len(seq) else "end"
        return "ids", f"differ from mistral_common's {name} at token {n}: {piece(ids)} for {piece(cand)}"


def prompts_from_capture(cap, model_dir):
    base = json.loads((cap / "baseline.json").read_text())
    renderer = None
    out = []
    for entry in base["prompts"]:
        d = cap / entry["dir"]
        text = (d / "prompt.txt").read_text()
        ids = read_ids(d / "prompt_tokens.txt")
        how, note = "ids", None
        if text:
            renderer = renderer or Renderer(model_dir)
            how, note = renderer.match(text, ids)
        if note:
            print(f"[teacher] {entry['id']}: the capture's prompt ids {note}; scoring them as given", flush=True)
        out.append({"id": entry["id"], "prompt": text, "rendered": (d / "rendered_prompt.txt").read_text(),
                    "prompt_ids": ids, "continuation_ids": read_ids(d / "generated_tokens.txt"), "rendering": how})
    return out, base.get("rope")


def prompts_from_jsonl(path):
    out = []
    for n, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        o = json.loads(line)
        if "prompt_ids" not in o or "continuation_ids" not in o:
            sys.exit(f"{path}:{n + 1}: a line needs prompt_ids and continuation_ids")
        out.append({"id": str(o.get("id", n)), "prompt": o.get("prompt", ""), "rendered": "", "prompt_ids": o["prompt_ids"],
                    "continuation_ids": o["continuation_ids"], "rendering": "ids"})
    return out


def row_stats(logits, chosen):
    """Mean NLL of the chosen tokens and mean entropy, in nats, over `[G, vocab]` f32 rows."""
    lp = torch.log_softmax(logits.to(torch.float64), -1)
    nll = -lp.gather(1, torch.tensor(chosen)[:, None])[:, 0]
    ent = -(lp.exp() * lp).sum(-1)
    return nll.mean().item(), ent.mean().item()


def write_text(path, s):
    path.write_text(s)


def teacher(args):
    model = pathlib.Path(args.model)
    params = json.loads((model / "params.json").read_text())
    vocab = params["vocab_size"]
    if args.capture:
        prompts, rope = prompts_from_capture(pathlib.Path(args.capture), model)
    else:
        prompts, rope = prompts_from_jsonl(pathlib.Path(args.prompts)), None
    if args.limit:
        prompts = prompts[: args.limit]
    fp8_kv = not args.bf16_kv and bool((params.get("dsa") or {}).get("fp8_kv_cache", False))
    ref.moe_ffn = moe_ffn_grouped
    raw = ref.Raw(model)
    out = pathlib.Path(args.out)
    records = []
    started = time.time()
    for i, pr in enumerate(prompts):
        cont = pr["continuation_ids"][: args.tokens] if args.tokens else pr["continuation_ids"]
        ids = pr["prompt_ids"]
        if not ids or not cont:
            sys.exit(f"{pr['id']}: empty prompt or continuation")
        rel = f"prompts/{i:02d}_{sanitize(pr['id'])}"
        d = out / rel
        d.mkdir(parents=True, exist_ok=True)
        logits_path = d / "logits.f32"
        want_bytes = len(cont) * vocab * 4
        done = (logits_path.exists() and logits_path.stat().st_size == want_bytes
                and (d / "prompt_tokens.txt").exists() and read_ids(d / "prompt_tokens.txt") == ids
                and read_ids(d / "generated_tokens.txt") == cont)
        if done:
            rows = torch.from_file(str(logits_path), size=len(cont) * vocab, dtype=F32).reshape(len(cont), vocab)
            print(f"[teacher] {pr['id']}: already complete", flush=True)
        else:
            t0 = time.time()
            full = ref.forward(raw, params, ids + cont[:-1], fp8_kv=fp8_kv)
            rows = full[len(ids) - 1:].contiguous()
            assert rows.shape == (len(cont), vocab), rows.shape
            tmp = d / "logits.f32.tmp"
            rows.numpy().astype("<f4").tofile(tmp)
            os.replace(tmp, logits_path)
            agree = (rows.argmax(-1) == torch.tensor(cont)).float().mean().item()
            print(f"[teacher] {pr['id']}: {len(ids)} prompt + {len(cont)} scored tokens in {time.time() - t0:.0f}s, "
                  f"teacher argmax = continuation at {agree:.1%} of positions ({pr['rendering']})", flush=True)
        nll, ent = row_stats(rows, cont)
        write_text(d / "id.txt", pr["id"])
        write_text(d / "prompt.txt", pr["prompt"])
        write_text(d / "rendered_prompt.txt", pr["rendered"])
        write_text(d / "prompt_tokens.txt", ",".join(map(str, ids)))
        write_text(d / "generated_tokens.txt", ",".join(map(str, cont)))
        records.append({"id": pr["id"], "dir": rel, "prompt_tokens": len(ids), "generated_tokens": len(cont),
                        "strict_nll_mean": nll, "strict_perplexity": float(torch.tensor(nll).exp()), "entropy_mean": ent})
    base = {
        "schema": SCHEMA, "tool": "mistral5_kld_teacher.py", "label": args.label, "model": model.name, "run": args.label,
        "kv_cache_format": "fp8" if fp8_kv else "bf16", "inference_profile": "teacher-forced", "ssd_budget_gb": 0,
        "prompt_set": args.capture and pathlib.Path(args.capture).name or pathlib.Path(args.prompts).name,
        "tokens_per_prompt": max(r["generated_tokens"] for r in records), "top_k": 10,
        "elapsed_secs": round(time.time() - started, 3),
    }
    if rope is not None:
        base["rope"] = rope
    base["prompts"] = records
    (out / "baseline.json").write_text(json.dumps(base, indent=2) + "\n")
    print(f"[teacher] wrote {out} ({len(records)} prompts)")


def selftest(args):
    """The grouped expert evaluation against the reference's per-token loop on the tiny random checkpoint."""
    root = ref.write_tiny(args.tiny_dir)
    raw = ref.Raw(root)
    p = json.loads((root / "params.json").read_text())
    ids = [1] + [(i * 37) % 1000 + 20 for i in range(23)]
    plain = ref.forward(raw, p, ids)
    original = ref.moe_ffn
    ref.moe_ffn = moe_ffn_grouped
    try:
        grouped = ref.forward(raw, p, ids)
    finally:
        ref.moe_ffn = original
    diff = (plain - grouped).abs().max().item()
    scale = plain.abs().max().item()
    same = bool((plain.argmax(-1) == grouped.argmax(-1)).all())
    print(f"[selftest] max |logit diff| {diff:.3g} (max |logit| {scale:.3g}), argmax identical: {same}")
    if diff > 1e-2 * scale or not same:
        sys.exit("[selftest] grouped experts diverge from the reference")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    st = sub.add_parser("selftest", help="check the grouped expert path against the reference on a tiny checkpoint")
    st.add_argument("--tiny-dir", required=True, help="where the tiny random checkpoint is written")
    ap.add_argument("--model", help="raw Mistral 5 checkpoint dir (params.json, tekken.json, consolidated*.safetensors)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--capture", help="a `sushi kld capture` fixture: prompt ids and the continuation to teacher-force")
    src.add_argument("--prompts", help=".jsonl of {id, prompt_ids, continuation_ids}")
    ap.add_argument("--out", help="teacher fixture directory to write")
    ap.add_argument("--tokens", type=int, default=0, help="score at most n continuation tokens per prompt (0 = all)")
    ap.add_argument("--limit", type=int, default=0, help="only the first n prompts (0 = all)")
    ap.add_argument("--bf16-kv", action="store_true", help="BF16 DSA KV cache instead of the checkpoint's FP8 cache")
    ap.add_argument("--label", default="mistral5-torch-reference", help="label recorded in baseline.json")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    if args.cmd == "selftest":
        selftest(args)
        return
    if not args.model or not args.out or not (args.capture or args.prompts):
        ap.error("--model, --out and one of --capture / --prompts are required")
    teacher(args)


if __name__ == "__main__":
    main()
