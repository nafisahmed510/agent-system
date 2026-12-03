"""The Agent loop, driven by a fake client so the suite is free and offline."""

import pytest

from agent import Agent, AgentResult
from tools import ToolError, tool


# --- fakes standing in for the API ---------------------------------------

class FakeBlock:
    def __init__(self, type, **fields):
        self.type = type
        for key, value in fields.items():
            setattr(self, key, value)


def text_block(text):
    return FakeBlock("text", text=text)


def tool_block(name, input, id="tu_1"):
    return FakeBlock("tool_use", name=name, input=input, id=id)


class FakeResponse:
    def __init__(self, stop_reason, content):
        self.stop_reason = stop_reason
        self.content = content


class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []          # every request body, for inspection

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("the agent made more requests than were scripted")
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, *responses):
        self.messages = FakeMessages(responses)


# --- tools used by these tests -------------------------------------------

@tool
def echo(text: str) -> str:
    """Return the text unchanged."""
    return text


@tool
def always_fails(x: int) -> int:
    """Always raises, to exercise the error path."""
    raise ToolError("this tool is broken on purpose")


@tool
def explodes(x: int) -> int:
    """Raises something unexpected, not a ToolError."""
    raise ZeroDivisionError("unexpected bug inside a tool")


def build(client, tools=(echo,), **kwargs):
    return Agent(
        name="test",
        system_prompt="be useful",
        tools=list(tools),
        client=client,
        verbose=False,
        **kwargs,
    )


# --- finishing -----------------------------------------------------------

def test_end_turn_is_a_success():
    agent = build(FakeClient(FakeResponse("end_turn", [text_block("the answer")])))
    result = agent.run("a task")
    assert result == AgentResult(ok=True, output="the answer", steps=1)


def test_text_blocks_are_joined():
    agent = build(FakeClient(
        FakeResponse("end_turn", [text_block("part one "), text_block("part two")])
    ))
    assert agent.run("x").output == "part one part two"


def test_a_tool_call_then_an_answer_takes_two_steps():
    agent = build(FakeClient(
        FakeResponse("tool_use", [tool_block("echo", {"text": "hi"})]),
        FakeResponse("end_turn", [text_block("done")]),
    ))
    result = agent.run("x")
    assert result.ok and result.steps == 2


# --- the stop reasons that are NOT success -------------------------------

@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal", "pause_turn"])
def test_any_other_stop_reason_is_a_failure(stop_reason):
    """A cutoff or a refusal leaves partial text that is not an answer.
    The pre-class loop returned it as though it were one."""
    agent = build(FakeClient(FakeResponse(stop_reason, [text_block("half an ans")])))
    result = agent.run("x")
    assert not result.ok
    assert stop_reason in result.error
    assert result.output == "half an ans"      # partial text still handed back


def test_running_out_of_steps_is_a_failure():
    forever = [
        FakeResponse("tool_use", [tool_block("echo", {"text": "again"})])
        for _ in range(3)
    ]
    agent = build(FakeClient(*forever), max_steps=3)
    result = agent.run("x")
    assert not result.ok
    assert "max_steps" in result.error
    assert result.steps == 3


# --- tool execution ------------------------------------------------------

def test_a_failing_tool_does_not_raise_and_is_marked():
    client = FakeClient(
        FakeResponse("tool_use", [tool_block("always_fails", {"x": 1})]),
        FakeResponse("end_turn", [text_block("recovered")]),
    )
    agent = build(client, tools=(always_fails,))
    assert agent.run("x").ok                     # no exception escaped

    sent_back = client.messages.calls[1]["messages"][-1]["content"][0]
    assert sent_back["is_error"] is True
    assert "broken on purpose" in sent_back["content"]


def test_an_unexpected_exception_is_also_contained():
    client = FakeClient(
        FakeResponse("tool_use", [tool_block("explodes", {"x": 1})]),
        FakeResponse("end_turn", [text_block("recovered")]),
    )
    agent = build(client, tools=(explodes,))
    assert agent.run("x").ok

    sent_back = client.messages.calls[1]["messages"][-1]["content"][0]
    assert sent_back["is_error"] is True
    assert "ZeroDivisionError" in sent_back["content"]


def test_a_successful_result_is_not_marked_as_an_error():
    client = FakeClient(
        FakeResponse("tool_use", [tool_block("echo", {"text": "hello"})]),
        FakeResponse("end_turn", [text_block("done")]),
    )
    agent = build(client)
    agent.run("x")

    sent_back = client.messages.calls[1]["messages"][-1]["content"][0]
    assert sent_back["is_error"] is False
    assert sent_back["content"] == "hello"


def test_a_tool_the_agent_does_not_hold_is_reported_not_crashed():
    client = FakeClient(
        FakeResponse("tool_use", [tool_block("always_fails", {"x": 1})]),
        FakeResponse("end_turn", [text_block("ok")]),
    )
    agent = build(client, tools=(echo,))     # only echo
    assert agent.run("x").ok

    sent_back = client.messages.calls[1]["messages"][-1]["content"][0]
    assert sent_back["is_error"] is True
    assert "NoSuchTool" in sent_back["content"]


# --- the message protocol ------------------------------------------------

def test_parallel_tool_calls_come_back_in_ONE_user_message():
    """Splitting results across messages teaches the model to stop
    parallelising, so this is a protocol rule, not a style choice."""
    client = FakeClient(
        FakeResponse("tool_use", [
            tool_block("echo", {"text": "first"}, id="tu_1"),
            tool_block("echo", {"text": "second"}, id="tu_2"),
        ]),
        FakeResponse("end_turn", [text_block("done")]),
    )
    agent = build(client)
    agent.run("x")

    messages = client.messages.calls[1]["messages"]
    user_messages = [m for m in messages if m["role"] == "user"]
    results = user_messages[-1]["content"]
    assert len(results) == 2
    assert [r["tool_use_id"] for r in results] == ["tu_1", "tu_2"]


def test_the_task_is_the_first_user_message():
    client = FakeClient(FakeResponse("end_turn", [text_block("ok")]))
    build(client).run("the actual task")
    assert client.messages.calls[0]["messages"][0] == {
        "role": "user", "content": "the actual task"
    }


def test_the_system_prompt_is_sent_separately_not_as_a_message():
    client = FakeClient(FakeResponse("end_turn", [text_block("ok")]))
    build(client).run("x")
    request = client.messages.calls[0]
    assert request["system"] == "be useful"
    assert all(m["role"] != "system" for m in request["messages"])


def test_each_run_starts_a_fresh_conversation():
    client = FakeClient(
        FakeResponse("end_turn", [text_block("one")]),
        FakeResponse("end_turn", [text_block("two")]),
    )
    agent = build(client)
    agent.run("first task")
    agent.run("second task")
    assert len(client.messages.calls[1]["messages"]) == 1


# --- tool scoping --------------------------------------------------------

def test_an_agent_only_advertises_the_tools_it_was_given():
    agent = build(FakeClient(), tools=(echo,))
    assert list(agent.tools) == ["echo"]
    assert [s["name"] for s in agent.tool_schemas] == ["echo"]


def test_no_tools_argument_means_the_whole_registry():
    import tools as tool_module
    agent = Agent("all", "p", client=FakeClient(), verbose=False)
    assert set(agent.tools) == set(tool_module.REGISTRY)


def test_several_agents_are_independent():
    a = build(FakeClient(), tools=(echo,))
    b = build(FakeClient(), tools=(always_fails,))
    assert list(a.tools) != list(b.tools)


def test_agents_can_share_one_client():
    client = FakeClient(
        FakeResponse("end_turn", [text_block("a")]),
        FakeResponse("end_turn", [text_block("b")]),
    )
    build(client, tools=(echo,)).run("x")
    build(client, tools=(always_fails,)).run("y")
    assert len(client.messages.calls) == 2
