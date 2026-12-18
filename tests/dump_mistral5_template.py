#!/usr/bin/env python3
# sushi-test: tier=tool
"""Mistral 5's chat rendering as mistral_common encodes it, the reference for mistral5_chat.zig's template cases.

    <venv with mistral_common>/bin/python -I tests/dump_mistral5_template.py <checkout>/tekken.json

Writes src/mistral5/fixtures/mistral5_template_cases.json: each case's messages as a request carries them (tool-call
arguments as JSON text, media_parts as byte offsets matching chat.MediaPart), the client's tools, the effort word, and
the text and token ids `MistralTokenizer.encode_chat_completion` produces. An image's expanded run
(`[IMG]`/`[IMG_BREAK]` rows closed by `[IMG_END]`) is recorded as the one `[IMG]` (id 10) the template renders: the
media stage expands it from the pixels.
"""
import json
import re
import sys
from pathlib import Path

import mistral_common
from mistral_common.protocol.instruct.chunk import ImageURLChunk, TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, ToolMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src/mistral5/fixtures/mistral5_template_cases.json"

# A 1x1 PNG: its pixels never reach the recorded text.
PIXEL = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
IMG, IMG_BREAK, IMG_END = 10, 12, 13

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather of a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
# What clients send: no description, parameters before name, a strict flag, non-ASCII text.
PING = {"type": "function", "function": {"parameters": {"type": "object", "properties": {}}, "name": "ping", "strict": True}}
NOTE = {
    "type": "function",
    "function": {
        "name": "note",
        "description": "Écrit une note 🙂 \"quoted\"",
        "parameters": {"type": "object", "properties": {"text": {"type": "string", "enum": ["oui", "non"]}}},
    },
}


def call(id, name, arguments):
    return {"id": id, "name": name, "arguments": arguments}


CASES = [
    ("system and user, effort omitted", None, None, [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
    ]),
    ("effort low without system", "low", None, [{"role": "user", "content": "What is 2+2?"}]),
    ("effort high without system", "high", None, [{"role": "user", "content": "What is 2+2?"}]),
    ("effort max with system", "max", None, [
        {"role": "system", "content": "Think hard."},
        {"role": "user", "content": "What is 2+2?"},
    ]),
    ("empty system prompt", None, None, [
        {"role": "system", "content": ""},
        {"role": "user", "content": "hi"},
    ]),
    ("empty user message", None, None, [{"role": "user", "content": ""}]),
    ("two system prompts", None, None, [
        {"role": "system", "content": "One."},
        {"role": "system", "content": "Two."},
        {"role": "user", "content": "hi"},
    ]),
    ("system after a user turn", None, None, [
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "Now in French."},
        {"role": "user", "content": "again"},
    ]),
    ("consecutive user turns join", None, None, [
        {"role": "user", "content": "first"},
        {"role": "user", "content": "second"},
    ]),
    ("tools with a user turn", None, [WEATHER], [{"role": "user", "content": "Weather in Paris?"}]),
    ("client tool without description, keys reordered, strict", None, [PING, NOTE], [{"role": "user", "content": "Ping."}]),
    ("history with reasoning", "low", None, [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "add them"},
        {"role": "user", "content": "and 3+3?"},
    ]),
    ("history with reasoning and no answer", None, None, [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "", "reasoning_content": "add them"},
        {"role": "user", "content": "well?"},
    ]),
    ("plain assistant history", None, None, [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "Tell me a joke."},
    ]),
    ("consecutive assistant turns join", None, None, [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "x"},
    ]),
    ("assistant history with reasoning and a tool round", None, [WEATHER], [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "reasoning_content": "I should call the tool.",
         "tool_calls": [call("abc123XYZ", "get_weather", "{\"city\": \"Paris\"}")]},
        {"role": "tool", "tool_call_id": "abc123XYZ", "content": "{\"temp\": 21}"},
        {"role": "assistant", "content": "It is 21 degrees.", "reasoning_content": "The tool says 21."},
        {"role": "user", "content": "Thanks!"},
    ]),
    ("parallel tool calls with a preamble", "max", [WEATHER], [
        {"role": "user", "content": "Paris and Rome?"},
        {"role": "assistant", "content": "Checking both.", "tool_calls": [
            call("aaaaaaaa1", "get_weather", "{\"city\": \"Paris\"}"),
            call("bbbbbbbb2", "get_weather", "{\"city\": \"Rome\"}"),
        ]},
        {"role": "tool", "tool_call_id": "aaaaaaaa1", "content": "20"},
        {"role": "tool", "tool_call_id": "bbbbbbbb2", "content": "25"},
    ]),
    ("tool results out of call order", None, [WEATHER], [
        {"role": "user", "content": "Paris and Rome?"},
        {"role": "assistant", "content": "", "tool_calls": [
            call("aaaaaaaa1", "get_weather", "{\"city\": \"Paris\"}"),
            call("bbbbbbbb2", "get_weather", "{\"city\": \"Rome\"}"),
        ]},
        {"role": "tool", "tool_call_id": "bbbbbbbb2", "content": "25"},
        {"role": "tool", "tool_call_id": "aaaaaaaa1", "content": "20"},
    ]),
    ("consecutive assistant turns with reasoning", None, None, [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "c1"},
        {"role": "assistant", "content": "c2", "reasoning_content": "r2"},
        {"role": "assistant", "content": "c3"},
        {"role": "user", "content": "x"},
    ]),
    ("compact and empty call arguments, empty tool result", None, [WEATHER, PING], [
        {"role": "user", "content": "Go."},
        {"role": "assistant", "content": "", "tool_calls": [
            call("ccccccccc", "get_weather", "{\"city\":\"Zürich\",\"days\":[1,2.50,true,null],\"o\":{}}"),
            call("ddddddddd", "ping", ""),
        ]},
        {"role": "tool", "tool_call_id": "ccccccccc", "content": "ok"},
        {"role": "tool", "tool_call_id": "ddddddddd", "content": ""},
        {"role": "user", "content": "Thanks."},
    ]),
    ("call argument strings with escapes and markers", None, [NOTE], [
        {"role": "user", "content": "Write it."},
        {"role": "assistant", "content": "", "tool_calls": [
            call("eeeeeeeee", "note", "{\"text\": \"line\\nnext \\\"q\\\" \\u00e9 [TOOL_CALLS] </s> \\\\ \\t\"}"),
        ]},
        {"role": "tool", "tool_call_id": "eeeeeeeee", "content": "saved"},
    ]),
    ("image before text", None, None, [
        {"role": "user", "content": "What is this?", "media_parts": [{"at": 0, "kind": "image"}]},
    ]),
    ("image after text renders first", None, None, [
        {"role": "user", "content": "What is this?", "media_parts": [{"at": 13, "kind": "image"}]},
    ]),
    ("image between texts", None, None, [
        {"role": "user", "content": "Left right", "media_parts": [{"at": 5, "kind": "image"}]},
    ]),
    ("consecutive user turns, the second ending in an image", None, None, [
        {"role": "user", "content": "a"},
        {"role": "user", "content": "b", "media_parts": [{"at": 1, "kind": "image"}]},
    ]),
    ("consecutive user turns, the first opening with an image", None, None, [
        {"role": "user", "content": "x", "media_parts": [{"at": 0, "kind": "image"}]},
        {"role": "user", "content": "y"},
    ]),
    ("two images then text", None, None, [
        {"role": "user", "content": "Compare.", "media_parts": [{"at": 0, "kind": "image"}, {"at": 0, "kind": "image"}]},
    ]),
    ("unicode and digits", None, None, [{"role": "user", "content": "Bonjour à tous! 1234567 Ünïcödé 東京 🙂"}]),
    ("bracket text in user content", None, None, [{"role": "user", "content": "Explain [INST] and [THINK] tags."}]),
]


def user_content(m):
    parts = m.get("media_parts")
    if not parts:
        return m["content"]
    text, chunks, at = m["content"], [], 0
    for p in parts:
        assert p["kind"] == "image"
        if p["at"] > at:
            chunks.append(TextChunk(text=text[at:p["at"]]))
            at = p["at"]
        chunks.append(ImageURLChunk(image_url=PIXEL))
    if at < len(text):
        chunks.append(TextChunk(text=text[at:]))
    return chunks


def mc_message(m):
    role = m["role"]
    if role == "system":
        return SystemMessage(content=m["content"])
    if role == "user":
        return UserMessage(content=user_content(m))
    if role == "tool":
        return ToolMessage(content=m["content"], tool_call_id=m["tool_call_id"])
    chunks = [ThinkChunk(thinking=m["reasoning_content"])] if m.get("reasoning_content") else []
    if m["content"]:
        chunks.append(TextChunk(text=m["content"]))
    content = chunks if chunks and m.get("reasoning_content") else (m["content"] or None)
    calls = [ToolCall(id=c["id"], function=FunctionCall(name=c["name"], arguments=c["arguments"])) for c in m.get("tool_calls", [])]
    return AssistantMessage(content=content, tool_calls=calls or None)


def mc_tool(t):
    f = t["function"]
    return Tool(function=Function(name=f["name"], description=f.get("description", ""), parameters=f["parameters"], strict=f.get("strict", False)))


def collapse_images(ids):
    out, run = [], False
    for i in ids:
        if i in (IMG, IMG_BREAK):
            if not run:
                out.append(IMG)
            run = True
        elif i == IMG_END:
            assert run, "an [IMG_END] without its image"
            run = False
        else:
            assert not run, "an image run without its [IMG_END]"
            out.append(i)
    return out


def main():
    tok = MistralTokenizer.from_file(sys.argv[1])
    cases = []
    for label, effort, tools, messages in CASES:
        enc = tok.encode_chat_completion(ChatCompletionRequest(
            messages=[mc_message(m) for m in messages],
            tools=[mc_tool(t) for t in tools] if tools else None,
            reasoning_effort=effort,
        ))
        want = re.sub(r"\[IMG\](?:\[IMG\]|\[IMG_BREAK\])*\[IMG_END\]", "[IMG]", enc.text)
        cases.append({"label": label, "messages": messages, "tools": tools, "effort": effort, "want": want, "ids": collapse_images(enc.tokens)})
    generator = f"tests/dump_mistral5_template.py: mistral_common {mistral_common.__version__} encode_chat_completion"
    OUT.parent.mkdir(exist_ok=True)
    lines = ["{", f' "generator": {json.dumps(generator, ensure_ascii=False)},', ' "cases": [']
    for idx, c in enumerate(cases):
        comma = "," if idx + 1 < len(cases) else ""
        lines.append("  {")
        lines.append(f'   "label": {json.dumps(c["label"], ensure_ascii=False)},')
        lines.append(f'   "messages": {json.dumps(c["messages"], ensure_ascii=False)},')
        lines.append(f'   "tools": {json.dumps(c["tools"], ensure_ascii=False)},')
        lines.append(f'   "effort": {json.dumps(c["effort"], ensure_ascii=False)},')
        lines.append(f'   "want": {json.dumps(c["want"], ensure_ascii=False)},')
        lines.append(f'   "ids": {json.dumps(c["ids"], separators=(",", ":"))}')
        lines.append(f"  }}{comma}")
    lines.append(" ]")
    lines.append("}")
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
