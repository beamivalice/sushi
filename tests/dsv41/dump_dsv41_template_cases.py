#!/usr/bin/env python3
# sushi-test: tier=tool
"""Byte-exact reference for the embedded DeepSeek-V4.1 chat template: the release's own
`encoding/encoding.py` renders the shapes the server sends, and the Zig test renders the same
cases through the template engine.

  python3 -I tests/dsv41/dump_dsv41_template_cases.py --encoding <DeepSeek-V4.1-Flash>/encoding \
      [--dump src/fixtures/dsv41_template_cases.json]

The server hands the template tool-call `arguments` as objects, omits `reasoning_content` when
absent, passes `thinking_mode` and the effort it mapped (low|high|max, or 62 for medium and 87 for xhigh),
and puts a turn's tool results in the order of their calls before it renders (the `client_order` cases).
"""
import argparse
import importlib.util
import json
import sys

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
SIMPLE = [{"role": "user", "content": "Weather in Paris?"}]
WITH_SYSTEM = [{"role": "system", "content": "You are helpful."}] + SIMPLE
TOOL_ROUND = WITH_SYSTEM + [
    {"role": "assistant", "content": "", "reasoning_content": "Need the tool.",
     "tool_calls": [{"id": "tc_0", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}}]},
    {"role": "tool", "content": "Sunny, 22C", "tool_call_id": "tc_0"},
]
HISTORY = [
    {"role": "user", "content": "Why is the sky blue?"},
    {"role": "assistant", "content": "Rayleigh scattering.", "reasoning_content": "Shorter wavelengths scatter more."},
    {"role": "user", "content": "And sunsets?"},
]
PARALLEL = [
    {"role": "user", "content": "Weather in Paris and Rome?"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
        {"id": "b", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}}]},
    {"role": "tool", "content": "Paris: sunny, 22C", "tool_call_id": "a"},
    {"role": "tool", "content": "Rome: cloudy, 19C", "tool_call_id": "b"},
]
LATE_SYSTEM = [
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello.", "reasoning_content": "Greet."},
    {"role": "system", "content": "Answer in French."},
    {"role": "user", "content": "How are you?"},
]
TWO_USERS = [{"role": "user", "content": "First."}, {"role": "user", "content": "Second."}]

def _call(cid, city):
    return {"id": cid, "type": "function", "function": {"name": "get_weather", "arguments": {"city": city}}}

# Results come back in completion order: the encoder puts them in call order.
OUT_OF_ORDER = [
    {"role": "user", "content": "Weather in Paris, Rome and Oslo?"},
    {"role": "assistant", "content": "", "reasoning_content": "Three calls.", "tool_calls": [_call("a", "Paris"), _call("b", "Rome"), _call("c", "Oslo")]},
    {"role": "tool", "content": "Oslo: snow, -2C", "tool_call_id": "c"},
    {"role": "tool", "content": "Paris: sunny, 22C", "tool_call_id": "a"},
    {"role": "tool", "content": "Rome: cloudy, 19C", "tool_call_id": "b"},
]
# A user message keeps its place among the results; an id no call has sorts with the first call's.
MIXED_TURN = [
    {"role": "user", "content": "Weather in Paris and Rome?"},
    {"role": "assistant", "content": "", "tool_calls": [_call("a", "Paris"), _call("b", "Rome")]},
    {"role": "tool", "content": "Rome: cloudy, 19C", "tool_call_id": "b"},
    {"role": "user", "content": "Also say which is warmer."},
    {"role": "tool", "content": "stale result", "tool_call_id": "zz"},
    {"role": "tool", "content": "Paris: sunny, 22C", "tool_call_id": "a"},
    {"role": "assistant", "content": "Paris is warmer.", "reasoning_content": "22 over 19."},
    {"role": "user", "content": "And Oslo?"},
]
# A call without arguments keeps the line its parameters would take.
NO_ARGUMENTS = [
    {"role": "user", "content": "What is in the scene?"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "scene_summary", "arguments": {}}},
        _call("b", "Paris")]},
    {"role": "tool", "content": "3 objects", "tool_call_id": "a"},
    {"role": "tool", "content": "Paris: sunny, 22C", "tool_call_id": "b"},
]
# The last calls still order a later turn's results, past an assistant turn without calls.
LATER_TURN = PARALLEL + [
    {"role": "assistant", "content": "Both fine."},
    {"role": "tool", "content": "Rome again: rain", "tool_call_id": "b"},
    {"role": "tool", "content": "Paris again: sun", "tool_call_id": "a"},
]

CLIENT_ORDER = [OUT_OF_ORDER, MIXED_TURN, LATER_TURN]

# DeepSeek-V4.1's standing reminder turn, and the six quick instructions (`task` on a message).
REMINDER_LAST = [{"role": "user", "content": "hello"}, {"role": "latest_reminder", "content": "remember"}]


def _task(name):
    return [{"role": "user", "content": "hello", "task": name}]


# (label, messages, tools, thinking_mode, reasoning_effort)
CASES = [
    ("simple/chat", SIMPLE, None, "chat", "low"),
    ("simple/thinking low", SIMPLE, None, "thinking", "low"),
    ("simple/thinking high", SIMPLE, None, "thinking", "high"),
    ("simple/thinking max", SIMPLE, None, "thinking", "max"),
    ("simple/thinking medium (62)", SIMPLE, None, "thinking", 62),
    ("simple/thinking xhigh (87)", SIMPLE, None, "thinking", 87),
    ("system+tools/chat", WITH_SYSTEM, TOOLS, "chat", "low"),
    ("system+tools/thinking", WITH_SYSTEM, TOOLS, "thinking", "high"),
    ("tools, no system/thinking", SIMPLE, TOOLS, "thinking", "high"),
    ("tool round/chat", TOOL_ROUND, TOOLS, "chat", "low"),
    ("tool round/thinking", TOOL_ROUND, TOOLS, "thinking", "high"),
    ("history drops thinking/thinking", HISTORY, None, "thinking", "high"),
    ("history/chat", HISTORY, None, "chat", "low"),
    ("parallel calls/thinking", PARALLEL, TOOLS, "thinking", "high"),
    ("late system turn/thinking", LATE_SYSTEM, None, "thinking", "high"),
    ("consecutive users/chat", TWO_USERS, None, "chat", "low"),
    ("results out of call order/thinking", OUT_OF_ORDER, TOOLS, "thinking", "high"),
    ("results out of call order/chat", OUT_OF_ORDER, TOOLS, "chat", "low"),
    ("a user message and an unknown id among the results/thinking", MIXED_TURN, TOOLS, "thinking", "high"),
    ("a later turn's results/chat", LATER_TURN, TOOLS, "chat", "low"),
    ("a call without arguments/thinking", NO_ARGUMENTS, TOOLS, "thinking", "high"),
    # The reminder turn is its own header, inside the turn's thought when thinking is on.
    ("reminder last/chat", REMINDER_LAST, None, "chat", "low"),
    ("reminder last/thinking", REMINDER_LAST, None, "thinking", "high"),
    ("reminder then assistant/chat", REMINDER_LAST + [{"role": "assistant", "content": "yes"}], None, "chat", "low"),
    ("reminder then user/chat", REMINDER_LAST + [{"role": "user", "content": "next"}], None, "chat", "low"),
    ("reminder first/chat", [{"role": "latest_reminder", "content": "remember"}], None, "chat", "low"),
    ("two reminders/chat", [{"role": "user", "content": "hello"}, {"role": "latest_reminder", "content": "one"},
                            {"role": "latest_reminder", "content": "two"}], None, "chat", "low"),
    ("reminder after assistant/chat", [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "yes"},
                                       {"role": "latest_reminder", "content": "remember"}], None, "chat", "low"),
    ("empty reminder/chat", [{"role": "latest_reminder", "content": ""}], None, "chat", "low"),
    # The six quick instructions: the message's tail is the instruction's token instead of an assistant turn.
    ("task action/chat", _task("action"), None, "chat", "low"),
    ("task action/thinking", _task("action"), None, "thinking", "high"),
    ("task query/chat", _task("query"), None, "chat", "low"),
    ("task query/thinking", _task("query"), None, "thinking", "high"),
    ("task authority/chat", _task("authority"), None, "chat", "low"),
    ("task authority/thinking", _task("authority"), None, "thinking", "high"),
    ("task domain/chat", _task("domain"), None, "chat", "low"),
    ("task domain/thinking", _task("domain"), None, "thinking", "high"),
    ("task title/chat", [{"role": "assistant", "content": "hello", "task": "title"}], None, "chat", "low"),
    ("task title/thinking", [{"role": "assistant", "content": "hello", "task": "title"}], None, "thinking", "high"),
    ("task read_url/chat", _task("read_url"), None, "chat", "low"),
    ("task read_url/thinking", _task("read_url"), None, "thinking", "high"),
    ("title task then assistant/thinking", [{"role": "user", "content": "hello"},
                                           {"role": "assistant", "content": "reply", "task": "title"},
                                           {"role": "assistant", "content": "My Title"}], None, "thinking", "high"),
    ("query task then assistant/chat", _task("query") + [{"role": "assistant", "content": "search terms"}], None, "chat", "low"),
    ("query task then system guard/chat", _task("query") + [{"role": "system", "content": "note"}], None, "chat", "low"),
    ("query task then reminder/chat", _task("query") + [{"role": "latest_reminder", "content": "remember"}], None, "chat", "low"),
    ("action task then assistant/chat", _task("action") + [{"role": "assistant", "content": "yes"}], None, "chat", "low"),
]


def load_encoder(encoding_dir):
    spec = importlib.util.spec_from_file_location("dsv41_encoding", encoding_dir + "/encoding.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference(enc, messages, tools, mode, effort):
    msgs = json.loads(json.dumps(messages))
    for m in msgs:
        for tc in m.get("tool_calls", []):
            tc["function"]["arguments"] = json.dumps(tc["function"]["arguments"], ensure_ascii=False)
    if tools:
        # the encoder takes tools on the leading system message, as the release's own inputs do
        if msgs and msgs[0]["role"] == "system":
            msgs[0]["tools"] = tools
        else:
            msgs.insert(0, {"role": "system", "content": "", "tools": tools})
    return enc.encode_messages(msgs, thinking_mode=mode, reasoning_effort=effort)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoding", required=True)
    ap.add_argument("--dump")
    args = ap.parse_args()
    enc = load_encoder(args.encoding)
    out = []
    for label, messages, tools, mode, effort in CASES:
        case = {"label": label, "messages": messages, "tools": tools, "thinking_mode": mode,
                "reasoning_effort": effort, "expected": reference(enc, messages, tools, mode, effort)}
        # The encoder reorders these before it renders: the server orders its messages first (`chat.orderMessages`).
        if messages in CLIENT_ORDER:
            case["client_order"] = True
        out.append(case)
    if args.dump:
        with open(args.dump, "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
            f.write("\n")
    else:
        for c in out:
            print(c["label"], repr(c["expected"][:120]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
