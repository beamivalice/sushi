#!/usr/bin/env python3
# sushi-test: tier=tool
"""Step-5-Preview's chat template rendered by transformers' apply_chat_template, the reference for step5_chat.zig's cases.

    <venv with transformers>/bin/python -I tests/dump_step5_template.py <Step-5-Preview checkout dir>

Writes src/step5/fixtures/step5_template_cases.json: each case's messages (tool-call arguments as the JSON text a
request carries, media_parts as byte offsets matching chat.MediaPart), tools, effort word and preserve flag, and the
text the reference renders.
"""
import json
import sys
from pathlib import Path

import jinja2
import transformers
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src/step5/fixtures/step5_template_cases.json"

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "units": {"type": "array", "items": {"type": "string"}},
                "meta": {"type": "object"},
            },
            "required": ["city"],
        },
    },
}
CALL = {
    "id": "call_1",
    "name": "get_weather",
    "arguments": "{\"city\": \"Paris\", \"units\": [\"c\", \"f\"], \"meta\": {\"day\": 1}}",
}
CALL_SIMPLE = {"id": "call_2", "name": "get_weather", "arguments": "{\"city\": \"Lyon\"}"}

CASES = [
    {
        "label": "system and user with omitted reasoning_effort",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"},
        ],
    },
    {
        "label": "reasoning_effort low without system",
        "effort": "low",
        "messages": [{"role": "user", "content": "hi"}],
    },
    {
        "label": "reasoning_effort medium with system",
        "effort": "medium",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"},
        ],
    },
    {
        "label": "reasoning_effort high with system",
        "effort": "high",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"},
        ],
    },
    {
        "label": "history thinking kept when preserve_thinking is true",
        "preserve": True,
        "effort": "high",
        "messages": [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "add them"},
            {"role": "user", "content": "and 3+3?"},
        ],
    },
    {
        "label": "history thinking dropped when preserve_thinking is false",
        "preserve": False,
        "effort": "high",
        "messages": [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "add them"},
            {"role": "user", "content": "and 3+3?"},
        ],
    },
    {
        "label": "tools, tool call with JSON-string arguments, and tool_response",
        "effort": "high",
        "tools": [WEATHER],
        "messages": [
            {"role": "system", "content": "You help."},
            {"role": "user", "content": "Weather in Paris and Lyon?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "use the tool twice",
                "tool_calls": [CALL, CALL_SIMPLE],
            },
            {"role": "tool", "content": "{\"temp\": 18}", "tool_call_id": "call_1"},
            {"role": "tool", "content": "{\"temp\": 21}", "tool_call_id": "call_2"},
        ],
    },
    {
        "label": "multi-turn with history and active tool step, preserve false",
        "preserve": False,
        "effort": "medium",
        "tools": [WEATHER],
        "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "reasoning_content": "check paris", "tool_calls": [CALL]},
            {"role": "tool", "content": "{\"temp\": 18}", "tool_call_id": "call_1"},
            {"role": "assistant", "content": "It is 18C.", "reasoning_content": "report 18C"},
            {"role": "user", "content": "Now Lyon?"},
            {"role": "assistant", "content": "", "reasoning_content": "check lyon", "tool_calls": [CALL_SIMPLE]},
            {"role": "tool", "content": "{\"temp\": 21}", "tool_call_id": "call_2"},
        ],
    },
    {
        "label": "image user message renders <im_patch>",
        "effort": "high",
        "messages": [
            {
                "role": "user",
                "content": "What is in this photo?",
                "media_parts": [{"at": 0, "kind": "image"}],
            }
        ],
    },
    {
        "label": "interleaved text and image renders <im_patch> in place",
        "messages": [
            {
                "role": "user",
                "content": "Look:  describe.",
                "media_parts": [{"at": 6, "kind": "image"}],
            }
        ],
    },
]


def _content_parts(content: str, media_parts: list[dict]) -> list[dict]:
    """Mirror src/chat.zig:contentParts so HF and Zig split text around image placeholders identically."""
    parts = []
    pos = 0
    for mp in media_parts:
        at = max(pos, min(int(mp["at"]), len(content)))
        if at > pos:
            parts.append({"type": "text", "text": content[pos:at]})
            pos = at
        parts.append({"type": mp["kind"]})
    if pos < len(content):
        parts.append({"type": "text", "text": content[pos:]})
    return parts


def hf_messages(msgs, *, parse_args: bool = True):
    out = []
    for m in msgs:
        m = dict(m)
        media = m.pop("media_parts", None)
        if media:
            m["content"] = _content_parts(m["content"], media)
        if "tool_calls" in m:
            m["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": json.loads(c["arguments"]) if parse_args else c["arguments"],
                    },
                }
                for c in m["tool_calls"]
            ]
        out.append(m)
    return out


def render_with_fromjson(template_text: str, bos_token: str, msgs, tools, kw: dict) -> str:
    """Independently render the same template with raw JSON-string arguments via a `fromjson` Jinja filter."""
    env = jinja2.Environment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols"],
    )
    env.filters["fromjson"] = json.loads
    env.filters["tojson"] = lambda v, ensure_ascii=False, **k: json.dumps(v, ensure_ascii=ensure_ascii, **k)
    env.filters["items"] = lambda d: d.items()
    # Strip HF-only {% generation %} / {% endgeneration %} tags for plain Jinja2 check.
    cleaned = template_text.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
    tmpl = env.from_string(cleaned)
    ctx = {"messages": msgs, "bos_token": bos_token, "add_generation_prompt": True, **kw}
    if tools is not None:
        ctx["tools"] = tools
    return tmpl.render(**ctx)


def main():
    if len(sys.argv) != 2:
        sys.exit(f"usage: {sys.argv[0]} <Step-5-Preview checkout dir>")
    rel = Path(sys.argv[1])
    tok = PreTrainedTokenizerFast.from_pretrained(str(rel))
    template_text = (rel / "chat_template.jinja").read_text()
    cases = []
    for c in CASES:
        preserve = c.get("preserve", True)
        effort = c.get("effort")
        kw = {}
        if effort is not None:
            kw["reasoning_effort"] = effort
        if "preserve" in c:
            kw["preserve_thinking"] = preserve
        text = tok.apply_chat_template(
            hf_messages(c["messages"], parse_args=True),
            tools=c.get("tools"),
            tokenize=False,
            add_generation_prompt=True,
            **kw,
        )
        # Confirm omitting preserve_thinking matches preserve_thinking=True (template default).
        if "preserve" not in c:
            explicit = tok.apply_chat_template(
                hf_messages(c["messages"], parse_args=True),
                tools=c.get("tools"),
                tokenize=False,
                add_generation_prompt=True,
                preserve_thinking=True,
                **kw,
            )
            assert text == explicit, f"{c['label']}: default preserve_thinking diverged from True"
        # Confirm raw JSON-string tool_call.arguments through `| fromjson` renders identically.
        via_fromjson = render_with_fromjson(
            template_text,
            tok.bos_token or "",
            hf_messages(c["messages"], parse_args=False),
            c.get("tools"),
            kw,
        )
        assert text == via_fromjson, f"{c['label']}: fromjson render diverged:\n  hf={text!r}\n  fj={via_fromjson!r}"
        cases.append({**c, "sends": effort, "preserve": bool(preserve), "want": text})

    OUT.write_text(
        json.dumps(
            {
                "generator": f"tests/dump_step5_template.py: transformers {transformers.__version__} PreTrainedTokenizerFast.apply_chat_template",
                "cases": cases,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    print(f"{len(cases)} cases -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
