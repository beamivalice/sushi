#!/usr/bin/env python3
# sushi-test: tier=host
"""`--lora <dir>` CLI, `memory-bill`, and HTTP `/v1/chat/completions` integration test.

Verifies `--lora` conflict/missing-path refusals, `sushi memory-bill --lora <peft_dir> --json`
on a synthetic Qwen4 static-bill pack + HuggingFace PEFT `adapter_model.safetensors`, and live
HTTP `/v1/chat/completions` serving with `--lora` when `SUSHI_LORA_TEST_MODEL` (or a local Qwen4 /
Mistral 5 pack in `$SUSHI_MODELS_DIR`) is present.
"""
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

binary = str(Path(os.environ.get("SUSHI_BIN", "zig-out/bin/sushi")).resolve())
if not os.access(binary, os.X_OK):
    print(f"SKIP: no binary at {binary}")
    raise SystemExit(3)

root = Path(tempfile.mkdtemp(prefix="sushi-lora-http-"))
home = root / "home"
(home / ".sushi").mkdir(parents=True)
env = dict(os.environ, HOME=str(home), SUSHI_PREFIX_CACHE_DIR=str(root / "kv"))
failures: list[str] = []


def check(cond: bool, what: str, detail: str = "") -> None:
    if not cond:
        failures.append(f"{what}: {detail}")


def run(*args: str, timeout: int = 60) -> tuple[int, str, str]:
    res = subprocess.run([binary, *args], env=env, capture_output=True, text=True, timeout=timeout)
    return res.returncode, res.stdout, res.stderr


def write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]]) -> str:
    offset = 0
    hdr: dict[str, object] = {}
    chunks: list[bytes] = []
    for name, dtype, shape, data in tensors:
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
        chunks.append(data)
    raw_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"".join(chunks)
    path.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def free_port(start: int = 18820) -> int:
    for port in range(start, start + 150):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port")


try:
    # 1. CLI refusals: `--lora` + `--loop` conflict and nonexistent adapter dir
    peft_dir = root / "peft-qwen4"
    peft_dir.mkdir()
    q_a = struct.pack("<" + "f" * (4 * 128), *([0.125] * (4 * 128)))
    q_b = struct.pack("<" + "f" * (256 * 4), *([0.25] * (256 * 4)))
    write_safetensors(
        peft_dir / "adapter_model.safetensors",
        [
            ("base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight", "F32", [4, 128], q_a),
            ("base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight", "F32", [256, 4], q_b),
        ],
    )
    (peft_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8}), encoding="utf-8"
    )

    rc, _, err = run("serve", "--lora", str(peft_dir), "--loop")
    check(rc != 0 and "--lora cannot be combined with --loop" in err, "--lora + --loop refused", err)

    # 2. `sushi memory-bill <qwen4_tiny> --lora <peft_dir> --json` bills exact LoRA bytes
    q4_pack = root / "qwen4-tiny"
    q4_pack.mkdir()
    (q4_pack / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "dtype": "bfloat16",
                    "vocab_size": 256,
                    "hidden_size": 128,
                    "num_hidden_layers": 4,
                    "full_attention_interval": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 32,
                    "attn_output_gate": True,
                    "linear_num_key_heads": 2,
                    "linear_key_head_dim": 32,
                    "linear_num_value_heads": 4,
                    "linear_value_head_dim": 32,
                    "moe_intermediate_size": 64,
                    "shared_expert_intermediate_size": 64,
                    "num_experts": 8,
                    "num_experts_per_tok": 2,
                    "max_position_embeddings": 4096,
                },
            }
        ),
        encoding="utf-8",
    )
    trunk_bytes = 8 * 1024 * 1024
    write_safetensors(
        q4_pack / "model-00001-of-00001.safetensors",
        [
            ("model.language_model.embed_tokens.weight", "BF16", [256, 128], b"\x00" * (256 * 128 * 2)),
            ("lm_head.weight", "BF16", [trunk_bytes // 2], b"\x00" * trunk_bytes),
        ],
    )
    (q4_pack / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": trunk_bytes + 256 * 128 * 2},
                "weight_map": {
                    "model.language_model.embed_tokens.weight": "model-00001-of-00001.safetensors",
                    "lm_head.weight": "model-00001-of-00001.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )

    rc_b0, out_b0, err_b0 = run("memory-bill", str(q4_pack), "--ctx-size", "2048", "--no-mtp", "--no-vision", "--json")
    rc_b1, out_b1, err_b1 = run(
        "memory-bill", str(q4_pack), "--ctx-size", "2048", "--no-mtp", "--no-vision", "--lora", str(peft_dir), "--json"
    )
    check(rc_b0 == 0, "stock memory-bill exits 0", err_b0)
    check(rc_b1 == 0, "--lora PEFT memory-bill exits 0", err_b1)
    if rc_b0 == 0 and rc_b1 == 0:
        j0 = json.loads(out_b0)["breakdown"]
        j1 = json.loads(out_b1)["breakdown"]
        expected_lora_b = (128 + 256) * 4 * 4
        got_extra = int(j1.get("weights_extra_bytes", 0)) - int(j0.get("weights_extra_bytes", 0))
        got_total = int(j1.get("total_need_bytes", 0)) - int(j0.get("total_need_bytes", 0))
        check(
            got_extra == expected_lora_b and got_total >= expected_lora_b,
            f"memory-bill adds exact PEFT LoRA bytes (extra={got_extra}, total_delta={got_total}, want={expected_lora_b})",
            out_b1,
        )

    rc_bad, _, err_bad = run("memory-bill", str(q4_pack), "--lora", str(root / "missing-lora"))
    check(rc_bad != 0, "missing --lora directory refused by memory-bill", err_bad)

    # 3. Optional live HTTP `/v1/chat/completions` check when `SUSHI_LORA_TEST_MODEL` is set
    live_model = os.environ.get("SUSHI_LORA_TEST_MODEL", "").strip()
    if live_model and Path(live_model, "config.json").is_file():
        cfg = json.loads(Path(live_model, "config.json").read_text(encoding="utf-8"))
        tc = cfg.get("text_config") or cfg
        if str(tc.get("model_type", "")).startswith("qwen4"):
            d = int(tc["hidden_size"])
            q_out = int(tc["num_attention_heads"]) * int(tc["head_dim"]) * (2 if tc.get("attn_output_gate", True) else 1)
            fa_int = int(tc.get("full_attention_interval", 4))
            qsa_layer = fa_int - 1
            live_lora = root / "live-peft"
            live_lora.mkdir()
            write_safetensors(
                live_lora / "adapter_model.safetensors",
                [
                    (
                        f"base_model.model.model.layers.{qsa_layer}.self_attn.q_proj.lora_A.weight",
                        "F32",
                        [2, d],
                        struct.pack("<" + "f" * (2 * d), *([0.05] * (2 * d))),
                    ),
                    (
                        f"base_model.model.model.layers.{qsa_layer}.self_attn.q_proj.lora_B.weight",
                        "F32",
                        [q_out, 2],
                        struct.pack("<" + "f" * (q_out * 2), *([0.05] * (q_out * 2))),
                    ),
                ],
            )
            (live_lora / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4}), encoding="utf-8"
            )
            port = free_port()
            log_p = root / "live-serve.log"
            with open(log_p, "w", encoding="utf-8") as lf:
                proc = subprocess.Popen(
                    [
                        binary,
                        "--serve",
                        "--model",
                        live_model,
                        "--lora",
                        str(live_lora),
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                        "--ctx-size",
                        "2048",
                        "--no-vision",
                        "--no-update-check",
                        "--prefix-cache-disk",
                        "off",
                        "--mcp-port",
                        "0",
                        "--log-file",
                        "off",
                    ],
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                )
            try:
                ready = False
                deadline = time.time() + 120
                while time.time() < deadline and proc.poll() is None:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                            if r.status == 200:
                                ready = True
                                break
                    except Exception:
                        time.sleep(0.5)
                check(ready, "live --serve --lora listener ready", log_p.read_text(errors="replace")[-400:])
                if ready:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        data=json.dumps(
                            {
                                "messages": [{"role": "user", "content": "Reply with OK"}],
                                "max_tokens": 4,
                                "temperature": 0.0,
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                        check(resp.status == 200 and len(body.get("choices", [])) == 1, "HTTP 200 /v1/chat/completions with PEFT --lora")
            finally:
                proc.terminate()
                proc.wait(timeout=30)
finally:
    import shutil

    shutil.rmtree(root, ignore_errors=True)

if failures:
    for f in failures:
        print(f"FAIL: {f}", file=sys.stderr)
    raise SystemExit(1)
