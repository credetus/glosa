"""Tests for glosa.chat: the non-streamed tool loop, validation, envelopes and AttrDict."""

from __future__ import annotations

import copy
import json
import pickle
import re
import subprocess
import sys

import pytest

from glosa.chat import (
    CUT_SHORT,
    ELIDED,
    MODEL_TAG,
    PROCESS_DEFAULTS,
    AttrDict,
    process_options,
    run_chat,
)
from glosa.config import RESERVED_BODY_KEYS
from glosa.errors import ConfigError, GlosaError, InvalidInputError, LLMError
from glosa.llm import LLMClient
from glosa.llm import retry as retry_mod
from mock_llm import chat_response, sse_chunks

SYSTEM = "SYSTEM PROMPT"
USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def spec(name: str) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": name, "parameters": {"type": "object"}},
    }


class FakeRunner:
    """Stands in for glosa.tools.ToolRunner: .specs and .call(name, arguments) -> str."""

    def __init__(self, outputs: dict | None = None) -> None:
        self.specs = [spec("get_page_content"), spec("browse_documents")]
        self.calls: list[tuple[str, object]] = []
        self.outputs = outputs or {}

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        out = self.outputs.get(name)
        if callable(out):
            return out(arguments)
        if out is not None:
            return out
        return json.dumps({"success": True, "tool": name, "n": len(self.calls)})


@pytest.fixture(autouse=True)
def _fresh_memo():
    retry_mod.clear_refused()
    yield
    retry_mod.clear_refused()


@pytest.fixture
def llm(mock_llm):
    client = LLMClient(mock_llm.backend(), lane="chat", sleep=lambda s: None)
    yield client
    client.close()


def chat(llm, runner, messages="What is it?", **kw):
    kw.setdefault("model", "m1")
    kw.setdefault("system_prompt", SYSTEM)
    return run_chat(messages, llm=llm, runner=runner, **kw)


def bodies(mock) -> list[dict]:
    return [r["json"] for r in mock.requests]


def tool_turn(*calls, content=None, finish_reason=None, reasoning=None, usage=None):
    return chat_response(
        content,
        tool_calls=[{"id": cid, "name": name, "arguments": args} for cid, name, args in calls],
        finish_reason=finish_reason,
        reasoning=reasoning,
        usage=usage,
    )


PAGE_ARGS = {"doc_name": "a.pdf", "pages": "1"}
PAGE_ARGS_JSON = json.dumps(PAGE_ARGS)


# --------------------------------------------------------------------------- basics


def test_single_turn_answer(mock_llm, llm):
    mock_llm.enqueue(chat_response("Hello there"))
    runner = FakeRunner()
    assert chat(llm, runner) == "Hello there"
    (body,) = bodies(mock_llm)
    assert body["model"] == "m1"
    assert body["messages"] == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "What is it?"},
    ]
    assert body["tools"] == runner.specs
    for key in ("stream", "reasoning_effort", "tool_choice", "temperature", "max_tokens"):
        assert key not in body
    assert runner.calls == []


def test_null_content_answer_is_empty_string(mock_llm, llm):
    mock_llm.enqueue(chat_response(None))
    assert chat(llm, FakeRunner()) == ""


def test_targeting_is_first_user_message(mock_llm, llm):
    mock_llm.enqueue(chat_response("ok"))
    chat(llm, FakeRunner(), targeting="The user has specified document: a.pdf")
    msgs = bodies(mock_llm)[0]["messages"]
    assert msgs[1] == {"role": "user", "content": "The user has specified document: a.pdf"}
    assert msgs[2] == {"role": "user", "content": "What is it?"}


def test_blank_targeting_and_empty_system_are_omitted(mock_llm, llm):
    mock_llm.enqueue(chat_response("ok"))
    chat(llm, FakeRunner(), targeting="  ", system_prompt="")
    assert bodies(mock_llm)[0]["messages"] == [{"role": "user", "content": "What is it?"}]


def test_optional_args_forwarded(mock_llm, llm):
    mock_llm.enqueue(chat_response("ok"))
    chat(
        llm,
        FakeRunner(),
        temperature=0.2,
        top_p=0.9,
        max_tokens=77,
        reasoning_effort="low",
        extra_body={"seed": 7, "parallel_tool_calls": False},
        extra_headers={"X-Trace": "abc"},
    )
    body = bodies(mock_llm)[0]
    assert body["temperature"] == 0.2 and body["top_p"] == 0.9 and body["max_tokens"] == 77
    assert body["reasoning_effort"] == "low"
    assert body["seed"] == 7 and body["parallel_tool_calls"] is False
    assert mock_llm.requests[0]["headers"]["x-trace"] == "abc"


def test_prompt_cache_key_stays_the_same_for_a_conversation(mock_llm, llm):
    mock_llm.default = lambda req: chat_response("a")
    turn = [{"role": "user", "content": "q1"}]
    later = [*turn, {"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}]
    chat(llm, FakeRunner(), turn)
    chat(llm, FakeRunner(), later)
    chat(llm, FakeRunner(), [{"role": "user", "content": "q2"}])
    chat(llm, FakeRunner(), turn, targeting="Documents: d2")
    chat(llm, FakeRunner(), turn, prompt_cache_key="conv-1")
    chat(llm, FakeRunner(), turn, extra_body={"prompt_cache_key": None})
    keys = [body.get("prompt_cache_key") for body in bodies(mock_llm)]
    assert re.fullmatch("glosa-[0-9a-f]{16}", keys[0])
    assert keys[0] == keys[1] and len({keys[0], keys[2], keys[3]}) == 3
    assert keys[4:] == ["conv-1", None]


def test_a_message_without_a_cache_key_is_still_sent_or_refused(mock_llm, llm):
    mock_llm.enqueue(chat_response("ok"))
    parts = [{"type": "text", "text": "hi", "meta": {1: "a", "b": 2}}]
    chat(llm, FakeRunner(), [{"role": "user", "content": parts}])
    assert "prompt_cache_key" not in bodies(mock_llm)[0]
    deep: list = []
    for _ in range(100_000):
        deep = [deep]
    with pytest.raises(InvalidInputError):
        chat(llm, FakeRunner(), [{"role": "user", "content": [{"type": "text", "x": deep}]}])
    while deep:  # freed level by level: a recursive free would overflow the stack
        deep = deep.pop()


def test_the_backends_cache_key_beats_glosas_own(mock_llm):
    mock_llm.default = lambda req: chat_response("a")
    for value in ("mine", None):
        backend = mock_llm.backend(extra_body={"prompt_cache_key": value})
        chat(LLMClient(backend, lane="chat", sleep=lambda s: None), FakeRunner())
    assert [b.get("prompt_cache_key") for b in bodies(mock_llm)] == ["mine", None]


def test_runner_without_specs_sends_no_tools(mock_llm, llm):
    mock_llm.enqueue(chat_response("ok"))
    runner = FakeRunner()
    runner.specs = []
    chat(llm, runner)
    assert "tools" not in bodies(mock_llm)[0]


# --------------------------------------------------------------------------- tool loop


def test_multi_turn_tool_use(mock_llm, llm):
    mock_llm.enqueue(
        tool_turn(("c1", "get_page_content", PAGE_ARGS), ("c2", "browse_documents", {})),
        tool_turn(("c3", "get_page_content", {"doc_name": "b.pdf", "pages": "2-3"})),
        chat_response("Final answer"),
    )
    runner = FakeRunner()
    assert chat(llm, runner) == "Final answer"
    # Sequential calls with the raw JSON argument strings.
    assert runner.calls == [
        ("get_page_content", PAGE_ARGS_JSON),
        ("browse_documents", "{}"),
        ("get_page_content", json.dumps({"doc_name": "b.pdf", "pages": "2-3"})),
    ]
    b1, b2, b3 = bodies(mock_llm)
    assert len(b1["messages"]) == 2
    m2 = b2["messages"]
    assert [m["role"] for m in m2] == ["system", "user", "assistant", "tool", "tool"]
    assistant = m2[2]
    assert assistant["content"] is None
    assert [tc["id"] for tc in assistant["tool_calls"]] == ["c1", "c2"]
    assert assistant["tool_calls"][0]["function"] == {
        "name": "get_page_content",
        "arguments": PAGE_ARGS_JSON,
    }
    assert m2[3] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": json.dumps({"success": True, "tool": "get_page_content", "n": 1}),
    }
    assert m2[4]["tool_call_id"] == "c2"
    assert m2[4]["content"] == json.dumps({"success": True, "tool": "browse_documents", "n": 2})
    m3 = b3["messages"]
    assert m3[: len(m2)] == m2  # the history is resent unchanged
    assert [m["role"] for m in m3[len(m2) :]] == ["assistant", "tool"]
    assert m3[-2]["tool_calls"][0]["id"] == "c3"
    assert m3[-1]["tool_call_id"] == "c3"
    assert all("model" not in m for m in m3)  # the transcript tag is never sent


def test_tool_calls_run_even_when_finish_reason_is_stop(mock_llm, llm):
    mock_llm.enqueue(
        tool_turn(("c1", "get_page_content", PAGE_ARGS), finish_reason="stop"),
        chat_response("done"),
    )
    runner = FakeRunner()
    assert chat(llm, runner) == "done"
    assert runner.calls == [("get_page_content", PAGE_ARGS_JSON)]
    assert len(mock_llm.requests) == 2


def test_tool_calls_run_even_when_cut_short(mock_llm, llm):
    # A turn with tool calls is a tool turn; truncated args go to the runner as they are.
    mock_llm.enqueue(
        tool_turn(("c1", "get_page_content", '{"doc_name": "a.p'), finish_reason="length"),
        chat_response("done"),
    )
    runner = FakeRunner()
    assert chat(llm, runner) == "done"
    assert runner.calls == [("get_page_content", '{"doc_name": "a.p')]


def test_tool_arguments_passed_raw_and_output_unmodified(mock_llm, llm):
    weird = '  {"x": [1, 2]}  \n'
    out = 'line1\n\tline2 \u2603 <cite doc="a" page="1"/> ' + "z" * 5000
    mock_llm.enqueue(tool_turn(("c1", "get_page_content", weird)), chat_response("ok"))
    runner = FakeRunner(outputs={"get_page_content": out})
    chat(llm, runner)
    assert runner.calls == [("get_page_content", weird)]
    assert bodies(mock_llm)[1]["messages"][-1]["content"] == out


def test_runner_exception_becomes_error_result(mock_llm, llm):
    def boom(_args):
        raise RuntimeError("secret document text must not leak")

    mock_llm.enqueue(tool_turn(("c1", "get_page_content", PAGE_ARGS)), chat_response("ok"))
    assert chat(llm, FakeRunner(outputs={"get_page_content": boom})) == "ok"
    tool_msg = bodies(mock_llm)[1]["messages"][-1]
    envelope = json.loads(tool_msg["content"])
    assert envelope["errorCode"] == "INTERNAL_ERROR"
    assert "secret" not in tool_msg["content"]


def test_runner_non_string_output_is_serialized(mock_llm, llm):
    mock_llm.enqueue(tool_turn(("c1", "get_page_content", PAGE_ARGS)), chat_response("ok"))
    chat(llm, FakeRunner(outputs={"get_page_content": lambda a: {"success": True}}))
    assert bodies(mock_llm)[1]["messages"][-1]["content"] == '{"success": true}'


def test_max_turns_exceeded(mock_llm, llm):
    mock_llm.default = lambda req: tool_turn(
        (f"c{len(req['json']['messages'])}", "browse_documents", {}), content="looking"
    )
    runner = FakeRunner()
    with pytest.raises(GlosaError) as info:
        chat(llm, runner, max_turns=3)
    err = info.value
    assert err.code == "MAX_TURNS"
    assert "max_turns (3)" in str(err)
    assert len(mock_llm.requests) == 3
    assert len(runner.calls) == 3
    assert err.usage["total_tokens"] == 45
    assert len(err.usage["request_usage_entries"]) == 3
    assert err.partial_answer == "looking\n\nlooking\n\nlooking"


def test_max_turns_one_with_direct_answer(mock_llm, llm):
    mock_llm.enqueue(chat_response("quick"))
    assert chat(llm, FakeRunner(), max_turns=1) == "quick"


@pytest.mark.parametrize("reason", CUT_SHORT)
def test_cut_short_answer_raises(mock_llm, llm, reason):
    mock_llm.enqueue(
        tool_turn(("c1", "browse_documents", {})),
        chat_response("partial ans", finish_reason=reason),
    )
    with pytest.raises(GlosaError) as info:
        chat(llm, FakeRunner())
    err = info.value
    assert err.code == "CUT_SHORT"
    assert repr(reason) in str(err)
    assert err.partial_answer == "partial ans"
    assert err.usage["total_tokens"] == 30
    assert len(err.usage["request_usage_entries"]) == 2


def test_usage_entries_summed(mock_llm, llm):
    u1 = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "prompt_tokens_details": {"cached_tokens": 40},
        "completion_tokens_details": {"reasoning_tokens": 7},
    }
    u2 = {"prompt_tokens": 150, "completion_tokens": 30, "total_tokens": 180}
    mock_llm.enqueue(
        tool_turn(("c1", "browse_documents", {}), usage=u1), chat_response("ok", usage=u2)
    )
    env = chat(llm, FakeRunner(), protocol="chat_completions")
    usage = env["usage"]
    assert usage["prompt_tokens"] == 250
    assert usage["completion_tokens"] == 50
    assert usage["total_tokens"] == 300
    assert usage["prompt_tokens_details"]["cached_tokens"] == 40
    assert usage["completion_tokens_details"]["reasoning_tokens"] == 7
    entries = usage["request_usage_entries"]
    assert [e["total_tokens"] for e in entries] == [120, 180]
    assert all(e["model"] == "mock-model" for e in entries)


def test_llm_error_carries_usage(mock_llm, llm):
    mock_llm.enqueue(
        tool_turn(("c1", "browse_documents", {})),
        {"status": 400, "json": {"error": {"message": "context too long"}}},
    )
    with pytest.raises(LLMError) as info:
        chat(llm, FakeRunner())
    err = info.value
    assert err.status_code == 400
    assert err.usage["total_tokens"] == 15
    assert len(err.usage["request_usage_entries"]) == 1


def test_llm_error_on_first_call_has_zero_usage(mock_llm, llm):
    mock_llm.enqueue({"status": 401, "json": {"error": {"message": "bad key"}}})
    with pytest.raises(LLMError) as info:
        chat(llm, FakeRunner())
    assert info.value.usage["total_tokens"] == 0
    assert info.value.usage["request_usage_entries"] == []
    assert "sk-test-SECRET" not in str(info.value)


# --------------------------------------------------------------------------- messages


def test_hoisting_system_and_developer_rows(mock_llm, llm):
    mock_llm.enqueue(chat_response("ok"))
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {
            "role": "developer",
            "content": [{"type": "text", "text": "Part one"}, {"type": "text", "text": "two"}],
        },
        {"role": "system", "content": "   "},
        {"role": "user", "content": "Q2"},
    ]
    chat(llm, FakeRunner(), messages, targeting="TARGET")
    msgs = bodies(mock_llm)[0]["messages"]
    assert msgs[0] == {"role": "system", "content": f"{SYSTEM}\n\nBe brief.\n\nPart one\ntwo"}
    assert msgs[1:] == [
        {"role": "user", "content": "TARGET"},
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
    ]
    assert sum(m["role"] == "system" for m in msgs) == 1


def test_user_content_parts_and_names_forwarded(mock_llm, llm):
    mock_llm.enqueue(chat_response("ok"))
    parts = [
        {"type": "text", "text": "look at"},
        {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
    ]
    chat(llm, FakeRunner(), [{"role": "user", "content": parts, "name": "ann", "junk": 1}])
    assert bodies(mock_llm)[0]["messages"][1] == {"role": "user", "content": parts, "name": "ann"}


def test_caller_messages_not_mutated(mock_llm, llm):
    mock_llm.enqueue(tool_turn(("c9", "browse_documents", {})), chat_response("ok"))
    history = [
        {"role": "user", "content": "Q0"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "h1",
                    "type": "function",
                    "function": {"name": "browse_documents", "arguments": "{}"},
                }
            ],
            "reasoning_content": "hmm",
            MODEL_TAG: "m1",
        },
        {"role": "tool", "tool_call_id": "h1", "content": "X" * 3000},
        {"role": "assistant", "content": "A0", MODEL_TAG: "m1"},
        {"role": "user", "content": "Q1"},
    ]
    snapshot = copy.deepcopy(history)
    chat(llm, FakeRunner(), history, max_context_chars=1000)
    assert history == snapshot


def test_tuple_and_attrdict_messages_accepted(mock_llm, llm):
    mock_llm.enqueue(chat_response("ok"))
    msgs = (AttrDict({"role": "user", "content": "hi"}),)
    assert chat(llm, FakeRunner(), msgs) == "ok"
    assert bodies(mock_llm)[0]["messages"][1] == {"role": "user", "content": "hi"}


def _calls(cid="c1"):
    return [{"id": cid, "type": "function", "function": {"name": "f", "arguments": "{}"}}]


@pytest.mark.parametrize(
    "messages",
    [
        "",
        "   ",
        [],
        None,
        5,
        {"role": "user", "content": "x"},
        ["hello"],
        [{"content": "no role"}],
        [{"role": 1, "content": "x"}],
        [{"role": "function", "name": "f", "content": "x"}],
        [{"role": "critic", "content": "x"}],
        [{"role": "user", "content": 5}],
        [{"role": "user"}],
        [{"role": "user", "content": []}],
        [{"role": "user", "content": [{"text": "no type"}]}],
        [{"role": "user", "content": [{"type": "text", "text": 5}]}],
        [{"role": "user", "content": ["bare string part"]}],
        [{"role": "user", "content": "x", "name": 5}],
        [{"role": "system", "content": "only a system row"}],
        [{"role": "system", "content": {"text": "dict"}}, {"role": "user", "content": "x"}],
        [{"role": "system", "content": [{"type": "image_url"}]}, {"role": "user", "content": "x"}],
        [{"role": "user", "content": "x"}, {"role": "tool", "content": "out"}],
        [{"role": "user", "content": "x"}, {"role": "tool", "tool_call_id": "", "content": "o"}],
        [{"role": "user", "content": "x"}, {"role": "tool", "tool_call_id": "c", "content": 5}],
        [{"role": "tool", "tool_call_id": "c", "content": "only tools"}],
        [{"role": "assistant"}],
        [{"role": "assistant", "content": None, "tool_calls": []}],
        [{"role": "assistant", "content": 5}],
        [{"role": "assistant", "content": "x", "refusal": 5}],
        [{"role": "assistant", "content": None, "tool_calls": "c1"}],
        [{"role": "assistant", "content": None, "tool_calls": ["c1"]}],
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "", "function": {"name": "f"}}],
            }
        ],
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c", "type": "custom", "function": {"name": "f"}}],
            }
        ],
        [{"role": "assistant", "content": None, "tool_calls": [{"id": "c"}]}],
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c", "function": {"name": ""}}],
            }
        ],
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": 5}}],
            }
        ],
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c", "function": {"name": "f", "arguments": {"x": object()}}}
                ],
            }
        ],
    ],
)
def test_invalid_messages_rejected(mock_llm, llm, messages):
    with pytest.raises(InvalidInputError):
        chat(llm, FakeRunner(), messages)
    assert mock_llm.requests == []


def test_assistant_history_normalized(mock_llm, llm):
    mock_llm.enqueue(chat_response("ok"))
    messages = [
        {"role": "user", "content": "Q"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": {"a": 1}}}],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": [{"type": "text", "text": "out"}],
            "name": "f",
        },
        {"role": "assistant", "content": None, "refusal": "I can't"},
        {"role": "user", "content": "Q2"},
    ]
    chat(llm, FakeRunner(), messages)
    sent = bodies(mock_llm)[0]["messages"][1:]
    assert sent[1] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}
        ],
    }
    assert sent[2] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": [{"type": "text", "text": "out"}],
        "name": "f",
    }
    assert sent[3] == {"role": "assistant", "content": None, "refusal": "I can't"}


# --------------------------------------------------------------------------- replay


def _first_run(mock_llm, llm):
    mock_llm.enqueue(
        tool_turn(("c1", "get_page_content", PAGE_ARGS), content="", reasoning="think 1"),
        chat_response("Answer 1", reasoning="think 2"),
    )
    env = chat(llm, FakeRunner(), [{"role": "user", "content": "Q1"}], protocol="chat_completions")
    mock_llm.reset()
    return env


def test_followup_replays_returned_messages(mock_llm, llm):
    env = _first_run(mock_llm, llm)
    msgs = env.messages
    assert [m["role"] for m in msgs] == ["assistant", "tool", "assistant"]
    assert msgs[0][MODEL_TAG] == "m1" and msgs[2][MODEL_TAG] == "m1"
    assert MODEL_TAG not in msgs[1]
    assert msgs[0]["reasoning_content"] == "think 1"

    mock_llm.enqueue(chat_response("Answer 2"))
    history = [{"role": "user", "content": "Q1"}, *msgs, {"role": "user", "content": "Q2"}]
    assert chat(llm, FakeRunner(), history) == "Answer 2"
    sent = bodies(mock_llm)[0]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert sent[2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "get_page_content", "arguments": PAGE_ARGS_JSON},
            }
        ],
        "reasoning_content": "think 1",
    }
    assert sent[3]["tool_call_id"] == "c1"
    assert sent[4] == {"role": "assistant", "content": "Answer 1", "reasoning_content": "think 2"}
    assert all(MODEL_TAG not in m for m in sent)


def test_reasoning_not_replayed_to_another_model(mock_llm, llm):
    env = _first_run(mock_llm, llm)
    mock_llm.enqueue(chat_response("Answer 2"))
    history = [{"role": "user", "content": "Q1"}, *env.messages, {"role": "user", "content": "Q2"}]
    chat(llm, FakeRunner(), history, model="m2")
    sent = bodies(mock_llm)[0]["messages"]
    assert sent[2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "get_page_content", "arguments": PAGE_ARGS_JSON},
            }
        ],
    }
    assert sent[4] == {"role": "assistant", "content": "Answer 1"}


@pytest.mark.parametrize(
    ("tag", "model", "kept"),
    [
        ("openai/m1", "m1", True),  # a pageindex-era route tag
        ("litellm/openai/m1", "m1", True),
        ("m1", "openai/m1", True),
        (" m1 ", "m1", True),
        ("openai/m1", "m2", False),
        ("m1-mini", "m1", False),
    ],
)
def test_model_tag_matching(mock_llm, llm, tag, model, kept):
    mock_llm.enqueue(chat_response("ok"))
    history = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1", "reasoning_content": "r", MODEL_TAG: tag},
        {"role": "user", "content": "Q2"},
    ]
    chat(llm, FakeRunner(), history, model=model)
    assert ("reasoning_content" in bodies(mock_llm)[0]["messages"][2]) is kept


def test_untagged_assistant_extras_are_stripped(mock_llm, llm):
    mock_llm.enqueue(chat_response("ok"))
    history = [
        {"role": "user", "content": "Q1"},
        {
            "role": "assistant",
            "content": "A1",
            "reasoning_content": "secret",
            "provider_x": {"a": 1},
        },
        {"role": "user", "content": "Q2"},
    ]
    chat(llm, FakeRunner(), history)
    assert bodies(mock_llm)[0]["messages"][2] == {"role": "assistant", "content": "A1"}


def test_reasoning_replayed_within_the_run(mock_llm, llm):
    mock_llm.enqueue(
        tool_turn(("c1", "browse_documents", {}), reasoning="plan the call"),
        chat_response("done"),
    )
    chat(llm, FakeRunner())
    assistant = bodies(mock_llm)[1]["messages"][2]
    assert assistant["reasoning_content"] == "plan the call"
    assert assistant["tool_calls"][0]["id"] == "c1"


# --------------------------------------------------------------------------- context budget


def test_max_context_chars_elides_oldest_tool_results(mock_llm, llm):
    outputs = iter(["A" * 5000, "B" * 5000, "C" * 5000])
    mock_llm.enqueue(
        tool_turn(("c1", "get_page_content", PAGE_ARGS)),
        tool_turn(("c2", "get_page_content", PAGE_ARGS)),
        tool_turn(("c3", "get_page_content", PAGE_ARGS)),
        chat_response("Final"),
    )
    runner = FakeRunner(outputs={"get_page_content": lambda a: next(outputs)})
    env = chat(llm, runner, max_context_chars=8000, protocol="chat_completions")

    def tools(body):
        return [(m["tool_call_id"], m["content"]) for m in body["messages"] if m["role"] == "tool"]

    b1, b2, b3, b4 = bodies(mock_llm)
    assert tools(b2) == [("c1", "A" * 5000)]  # under the budget: untouched
    assert tools(b3) == [("c1", ELIDED), ("c2", "B" * 5000)]
    assert tools(b4) == [("c1", ELIDED), ("c2", ELIDED), ("c3", "C" * 5000)]
    # The transcript is the messages as last sent.
    assert [m["content"] for m in env.messages if m["role"] == "tool"] == [
        ELIDED,
        ELIDED,
        "C" * 5000,
    ]


def test_max_context_chars_elides_history_first(mock_llm, llm):
    mock_llm.enqueue(chat_response("ok"))
    history = [
        {"role": "user", "content": "Q0"},
        {"role": "assistant", "content": None, "tool_calls": _calls("h1")},
        {"role": "tool", "tool_call_id": "h1", "content": "X" * 3000},
        {"role": "assistant", "content": None, "tool_calls": _calls("h2")},
        {"role": "tool", "tool_call_id": "h2", "content": "Y" * 3000},
        {"role": "assistant", "content": "A0"},
        {"role": "user", "content": "Q1"},
    ]
    chat(llm, FakeRunner(), history, max_context_chars=5000)
    tools = [m for m in bodies(mock_llm)[0]["messages"] if m["role"] == "tool"]
    assert tools == [
        {"role": "tool", "tool_call_id": "h1", "content": ELIDED},
        {"role": "tool", "tool_call_id": "h2", "content": "Y" * 3000},
    ]


def test_max_context_chars_never_elides_latest_results(mock_llm, llm):
    mock_llm.enqueue(tool_turn(("c1", "get_page_content", PAGE_ARGS)), chat_response("ok"))
    chat(llm, FakeRunner(outputs={"get_page_content": "Z" * 4000}), max_context_chars=100)
    assert bodies(mock_llm)[1]["messages"][-1]["content"] == "Z" * 4000


def test_no_elision_without_budget(mock_llm, llm):
    mock_llm.enqueue(
        tool_turn(("c1", "get_page_content", PAGE_ARGS)),
        tool_turn(("c2", "get_page_content", PAGE_ARGS)),
        chat_response("ok"),
    )
    chat(llm, FakeRunner(outputs={"get_page_content": "Q" * 50_000}))
    tools = [m["content"] for m in bodies(mock_llm)[2]["messages"] if m["role"] == "tool"]
    assert tools == ["Q" * 50_000, "Q" * 50_000]


# --------------------------------------------------------------------------- validation


@pytest.mark.parametrize("key", sorted(RESERVED_BODY_KEYS | {"doc_id"}))
def test_reserved_extra_body_keys_rejected(mock_llm, llm, key):
    with pytest.raises(InvalidInputError, match="extra_body"):
        chat(llm, FakeRunner(), extra_body={key: "x"})
    with pytest.raises(InvalidInputError):
        chat(llm, FakeRunner(), extra_body={key: None})
    assert mock_llm.requests == []


@pytest.mark.parametrize(
    "key", ["reasoning_effort", "temperature", "top_p", "max_tokens", "prompt_cache_key"]
)
def test_argument_duplicates_in_extra_body_rejected(mock_llm, llm, key):
    with pytest.raises(InvalidInputError, match=f"{key}="):
        chat(llm, FakeRunner(), extra_body={key: 1})
    assert mock_llm.requests == []


def test_extra_body_none_drops_backend_default(mock_llm):
    llm = LLMClient(mock_llm.backend(reasoning_effort="high"), lane="chat", sleep=lambda s: None)
    mock_llm.enqueue(chat_response("a"), chat_response("b"))
    chat(llm, FakeRunner())
    chat(llm, FakeRunner(), extra_body={"reasoning_effort": None})
    first, second = bodies(mock_llm)
    assert first["reasoning_effort"] == "high"
    assert "reasoning_effort" not in second
    with pytest.raises(InvalidInputError):  # None plus the explicit argument is ambiguous
        chat(llm, FakeRunner(), reasoning_effort="low", extra_body={"reasoning_effort": None})
    llm.close()


@pytest.mark.parametrize(
    "kw",
    [
        {"protocol": "responses"},
        {"protocol": "messages"},
        {"stream": "yes"},
        {"max_turns": 0},
        {"max_turns": 101},
        {"max_turns": True},
        {"max_turns": "3"},
        {"max_turns": 2.0},
        {"temperature": "0.5"},
        {"temperature": True},
        {"temperature": float("nan")},
        {"temperature": 2.5},
        {"temperature": -0.1},
        {"top_p": 1.5},
        {"max_tokens": 0},
        {"max_tokens": True},
        {"max_tokens": 1.5},
        {"reasoning_effort": ""},
        {"reasoning_effort": 5},
        {"prompt_cache_key": ""},
        {"prompt_cache_key": 7},
        {"max_context_chars": 0},
        {"max_context_chars": True},
        {"max_context_chars": "big"},
        {"show_process": True},
        {"show_process": {"thinking": False}},
        {"show_process": "loud"},
        {"show_process": True, "protocol": "chat_completions", "stream": True},
        {"extra_headers": {"X-A": 1}},
        {"extra_headers": "x"},
        {"extra_body": "x"},
        {"extra_body": {1: 2}},
        {"system_prompt": 5},
        {"targeting": 5},
    ],
)
def test_invalid_arguments_rejected(mock_llm, llm, kw):
    with pytest.raises(InvalidInputError):
        chat(llm, FakeRunner(), **kw)
    assert mock_llm.requests == []


@pytest.mark.parametrize(
    "headers",
    [
        {"Content-Length": "5"},  # framing headers are the HTTP client's
        {"Transfer-Encoding": "chunked"},
        {"Bad Name": "v"},
        {"X-Key": "s\u00e9cret-value-\r\nInjected: 1"},
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_bad_extra_headers_fail_at_call_time_even_for_streams(mock_llm, llm, headers, stream):
    with pytest.raises(ConfigError, match="extra_headers") as info:
        chat(llm, FakeRunner(), stream=stream, extra_headers=headers)
    assert "cret-value" not in str(info.value)  # a header value is never echoed
    assert mock_llm.requests == []


def test_good_extra_headers_are_sent(mock_llm, llm):
    mock_llm.enqueue({"sse": sse_chunks("ok")})
    assert "".join(chat(llm, FakeRunner(), stream=True, extra_headers={"X-Trace": "t1"})) == "ok"
    assert mock_llm.requests[0]["headers"].get("x-trace") == "t1"


@pytest.mark.parametrize("model", ["", "   ", None, 5])
def test_model_required(mock_llm, llm, model):
    with pytest.raises(ConfigError):
        chat(llm, FakeRunner(), model=model)


def test_runner_validated(mock_llm, llm):
    class NoCall:
        specs = []

    with pytest.raises(InvalidInputError):
        run_chat("q", llm=llm, runner=NoCall(), model="m", system_prompt="")
    bad = FakeRunner()
    bad.specs = "nope"
    with pytest.raises(InvalidInputError):
        chat(llm, bad)


def test_model_is_stripped(mock_llm, llm):
    mock_llm.enqueue(chat_response("ok"))
    chat(llm, FakeRunner(), model="  m1  ")
    assert bodies(mock_llm)[0]["model"] == "m1"


def test_process_options():
    assert process_options(None) == dict(PROCESS_DEFAULTS)
    assert process_options(True) == {
        "thinking": True,
        "tool_call": True,
        "tool_result": True,
        "max_chars": 200,
    }
    assert process_options(False) is None
    assert process_options({"thinking": False, "max_chars": 5}) == {
        "thinking": False,
        "tool_call": True,
        "tool_result": True,
        "max_chars": 5,
    }
    for bad in (
        {"bogus": 1},
        {"thinking": "yes"},
        {"max_chars": 0},
        {"max_chars": True},
        {"max_chars": 2.0},
        "loud",
        1,
    ):
        with pytest.raises(InvalidInputError):
            process_options(bad)


# --------------------------------------------------------------------------- chat_completions


def test_chat_completions_envelope(mock_llm, llm):
    out = json.dumps({"success": True, "content": [{"page": 1, "text": "p1"}]})
    mock_llm.enqueue(tool_turn(("c1", "get_page_content", PAGE_ARGS)), chat_response("Final"))
    env = chat(llm, FakeRunner(outputs={"get_page_content": out}), protocol="chat_completions")
    assert isinstance(env, AttrDict) and isinstance(env, dict)
    assert env.object == "chat.completion"
    assert env.id.startswith("chatcmpl-") and len(env.id) == len("chatcmpl-") + 32
    assert isinstance(env.created, int)
    assert env.model == "m1"
    choice = env.choices[0]
    assert choice.index == 0
    assert choice.message == {"role": "assistant", "content": "Final"}
    assert choice.message.content == "Final"
    assert choice.finish_reason == "stop"
    assert env["choices"][0] is choice
    assert env.usage.total_tokens == 30
    assert env.usage.request_usage_entries[1].model == "mock-model"
    assert env.messages[0].tool_calls[0].function.name == "get_page_content"
    assert env.messages[0].model == "m1"
    assert env.messages[1] == {"role": "tool", "tool_call_id": "c1", "content": out}
    assert env.messages[2] == {"role": "assistant", "content": "Final", "model": "m1"}
    assert json.loads(json.dumps(env)) == env
    assert set(env) == {"id", "object", "created", "model", "choices", "usage", "messages"}


def test_chat_completions_cut_short_is_reported_not_raised(mock_llm, llm):
    mock_llm.enqueue(chat_response("trunc", finish_reason="length"))
    env = chat(llm, FakeRunner(), protocol="chat_completions")
    assert env.choices[0].finish_reason == "length"
    assert env.choices[0].message.content == "trunc"


def test_chat_completions_missing_finish_reason_reads_stop(mock_llm, llm):
    reply = chat_response("ok")
    reply["json"]["choices"][0]["finish_reason"] = None
    mock_llm.enqueue(reply)
    env = chat(llm, FakeRunner(), protocol="chat_completions")
    assert env.choices[0].finish_reason == "stop"


def test_chat_completions_max_turns_still_raises(mock_llm, llm):
    mock_llm.default = lambda req: tool_turn(("c1", "browse_documents", {}))
    with pytest.raises(GlosaError) as info:
        chat(llm, FakeRunner(), protocol="chat_completions", max_turns=2)
    assert info.value.code == "MAX_TURNS"
    assert info.value.usage["total_tokens"] == 30


# --------------------------------------------------------------------------- AttrDict


def test_attrdict_recursive_access():
    a = AttrDict({"choices": [{"message": {"content": "x"}}, 3], "usage": {"total_tokens": 3}})
    assert a.choices[0].message.content == "x"
    assert isinstance(a["choices"][0], AttrDict)
    assert isinstance(a.choices[0].message, AttrDict)
    assert a.choices[1] == 3
    assert a.usage.total_tokens == 3
    assert a == {"choices": [{"message": {"content": "x"}}, 3], "usage": {"total_tokens": 3}}
    b = AttrDict(role="user", nested={"k": [{"v": 1}]})
    assert b.nested.k[0].v == 1


def test_attrdict_missing_fields():
    a = AttrDict({"choices": [{"delta": {}}]})
    assert a.usage is None  # a field of the OpenAI types reads None
    assert a.choices[0].delta.content is None
    assert a.choices[0].finish_reason is None
    with pytest.raises(AttributeError):
        a.not_a_field
    with pytest.raises(AttributeError):
        a._private
    assert not hasattr(a, "model_dump")
    assert not hasattr(a, "__html__")


def test_attrdict_read_only_attributes_and_item_writes():
    a = AttrDict({"x": 1})
    with pytest.raises(AttributeError, match="read-only"):
        a.x = 2
    with pytest.raises(AttributeError):
        del a.x
    a["y"] = {"z": [{"w": 5}]}
    assert a.y.z[0].w == 5
    assert a.items  # dict methods still win over keys
    assert "y" in dir(a) and "items" in dir(a)


def test_attrdict_serialization_round_trips():
    a = AttrDict({"choices": [{"message": {"content": "x"}}], "n": None})
    assert json.loads(json.dumps(a)) == a
    p = pickle.loads(pickle.dumps(a))
    assert type(p) is AttrDict and p == a and p.choices[0].message.content == "x"
    d = copy.deepcopy(a)
    assert d == a and d.choices[0] is not a.choices[0]
    assert copy.copy(a) == a


def test_attrdict_every_write_path_wraps_nested_dicts():
    a = AttrDict({"x": 1})
    a.update({"u": {"k": 1}}, kw={"k": 2})
    a.update([("pairs", {"k": 3})])
    assert a.u.k == 1 and a.kw.k == 2 and a.pairs.k == 3
    assert a.setdefault("sd", {"k": 4}).k == 4
    assert a.setdefault("sd", {"k": 99}).k == 4  # an existing key is kept
    a |= {"ior": [{"k": 5}]}
    assert a.ior[0].k == 5
    merged = a | {"merged": {"k": 6}}
    assert type(merged) is AttrDict and merged.merged.k == 6
    assert "merged" not in a  # | makes a new dict
    left = {"ror": {"k": 7}} | a
    assert type(left) is AttrDict and left.ror.k == 7 and left.u.k == 1
    c = a.copy()
    assert type(c) is AttrDict and c == a and c is not a
    c["new"] = 1
    assert "new" not in a  # a shallow copy, not a view
    assert AttrDict.fromkeys(["f"], {"k": 8}).f.k == 8
    with pytest.raises(TypeError):
        a | 5


def test_attrdict_deep_nesting_is_bounded():
    deep: dict = {}
    cur = deep
    for _ in range(500):
        cur["n"] = {}
        cur = cur["n"]
    a = AttrDict(deep)  # no RecursionError
    assert a.n.n.n is not None


# --------------------------------------------------------------------------- import cost


def test_import_chat_is_light():
    code = (
        "import sys, glosa.chat\n"
        "bad = [m for m in ('httpx', 'glosa.tools', 'sqlite3', 'pypdfium2', 'asyncio') if m in sys.modules]\n"
        "print(','.join(bad))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_too_deep_tool_call_arguments_stay_raw():
    from glosa.chat import _parse_arguments

    deep = '{"a": ' + "[" * 600 + "]" * 600 + "}"  # parses with Python's own limits
    assert _parse_arguments(deep) == deep
    assert _parse_arguments('{"a": [1]}') == {"a": [1]}


# --------------------------------------------------------------------------- hostile models


def test_tool_calls_per_turn_are_capped(mock_llm, llm):
    from glosa.chat import MAX_TOOL_CALLS_PER_TURN

    n = MAX_TOOL_CALLS_PER_TURN + 5
    mock_llm.enqueue(
        tool_turn(*[(f"c{i}", "browse_documents", {}) for i in range(n)]),
        chat_response("done"),
    )
    runner = FakeRunner()
    assert chat(llm, runner) == "done"
    assert len(runner.calls) == MAX_TOOL_CALLS_PER_TURN
    sent = bodies(mock_llm)[1]["messages"]
    tool_msgs = [m for m in sent if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == [f"c{i}" for i in range(n)]  # every id answered
    assert all("TOO_MANY_TOOL_CALLS" in m["content"] for m in tool_msgs[MAX_TOOL_CALLS_PER_TURN:])


def test_tool_output_per_run_is_capped(mock_llm, llm, monkeypatch):
    import glosa.chat as chat_mod

    monkeypatch.setattr(chat_mod, "MAX_RUN_TOOL_CHARS", 10_000)
    big = "Z" * 4_000
    mock_llm.enqueue(
        tool_turn(*[(f"a{i}", "get_page_content", PAGE_ARGS) for i in range(3)]),
        tool_turn(*[(f"b{i}", "get_page_content", PAGE_ARGS) for i in range(3)]),
        chat_response("done"),
    )
    runner = FakeRunner(outputs={"get_page_content": big})
    assert chat(llm, runner) == "done"
    assert len(runner.calls) == 3  # 12,000 chars after the third call: the rest are refused
    last = bodies(mock_llm)[2]["messages"]
    refused = [m for m in last if m["role"] == "tool" and "TOOL_BUDGET_EXHAUSTED" in m["content"]]
    assert [m["tool_call_id"] for m in refused] == ["b0", "b1", "b2"]
