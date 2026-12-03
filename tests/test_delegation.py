"""agent_as_tool: the mechanism that makes one agent callable by another."""

import pytest

import agent as agent_module
from agent import MAX_DELEGATED_OUTPUT, MAX_DELEGATION_DEPTH, Agent, agent_as_tool
from fakes import FakeClient, FakeResponse, text_block, tool_block
from tools import ToolError


def specialist(client, name="helper", depth=1, **kwargs):
    return Agent(
        name=name,
        system_prompt="be a specialist",
        tools=[],
        client=client,
        verbose=False,
        depth=depth,
        **kwargs,
    )


# --- the schema the supervisor reads -------------------------------------

def test_the_tool_is_named_after_the_agent():
    tool = agent_as_tool(specialist(FakeClient(), name="librarian"), "Ask the librarian.")
    assert tool.schema["name"] == "ask_librarian"


def test_the_description_becomes_the_tool_description():
    """Routing accuracy rests on this text, so it must survive intact."""
    tool = agent_as_tool(specialist(FakeClient()), "Ask about files. It cannot save anything.")
    assert "It cannot save anything." in tool.schema["description"]


def test_the_tool_takes_a_single_task_string():
    tool = agent_as_tool(specialist(FakeClient()), "Do a thing.")
    assert tool.schema["input_schema"]["properties"] == {"task": {"type": "string"}}
    assert tool.schema["input_schema"]["required"] == ["task"]


# --- delegation that works -----------------------------------------------

def test_calling_it_runs_the_agent_and_returns_its_answer():
    sub = specialist(FakeClient(FakeResponse("end_turn", [text_block("42")])))
    assert agent_as_tool(sub, "d")(task="what is the answer") == "42"


def test_the_task_reaches_the_sub_agent_verbatim():
    client = FakeClient(FakeResponse("end_turn", [text_block("ok")]))
    agent_as_tool(specialist(client), "d")(task="the delegated task")
    assert client.messages.calls[0]["messages"][0]["content"] == "the delegated task"


# --- problem 3: a sub-agent failing must not kill the run ----------------

@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_a_failed_sub_agent_raises_ToolError_naming_the_agent(stop_reason):
    """ToolError, not a crash: the supervisor's loop turns it into an
    is_error result, so the supervisor can retry or route elsewhere."""
    sub = specialist(FakeClient(FakeResponse(stop_reason, [text_block("half")])), name="flaky")
    with pytest.raises(ToolError, match="flaky failed"):
        agent_as_tool(sub, "d")(task="x")


def test_a_sub_agent_out_of_steps_also_fails_cleanly():
    looping = [FakeResponse("tool_use", [tool_block("nope", {})]) for _ in range(2)]
    sub = specialist(FakeClient(*looping), max_steps=2)
    with pytest.raises(ToolError, match="max_steps"):
        agent_as_tool(sub, "d")(task="x")


def test_a_supervisor_survives_a_specialist_failing():
    """End to end: the failure arrives as an is_error tool result and the
    supervisor goes on to answer."""
    broken = specialist(FakeClient(FakeResponse("refusal", [text_block("")])), name="broken")
    ask_broken = agent_as_tool(broken, "Ask the broken one.")

    boss_client = FakeClient(
        FakeResponse("tool_use", [tool_block("ask_broken", {"task": "go"})]),
        FakeResponse("end_turn", [text_block("I could not do that part.")]),
    )
    boss = Agent("boss", "coordinate", tools=[ask_broken], client=boss_client, verbose=False)

    result = boss.run("x")
    assert result.ok
    sent_back = boss_client.messages.calls[1]["messages"][-1]["content"][0]
    assert sent_back["is_error"] is True
    assert "broken failed" in sent_back["content"]


# --- problem 4: loops ----------------------------------------------------

def test_delegation_is_refused_past_the_depth_cap():
    too_deep = specialist(FakeClient(), name="deep", depth=MAX_DELEGATION_DEPTH)
    with pytest.raises(ToolError, match="too deep"):
        agent_as_tool(too_deep, "d")(task="x")


def test_the_sub_agent_is_not_even_run_when_too_deep():
    client = FakeClient()      # no scripted responses: a run would assert
    too_deep = specialist(client, depth=MAX_DELEGATION_DEPTH + 1)
    with pytest.raises(ToolError):
        agent_as_tool(too_deep, "d")(task="x")
    assert client.messages.calls == []


def test_depth_below_the_cap_is_allowed():
    sub = specialist(
        FakeClient(FakeResponse("end_turn", [text_block("fine")])),
        depth=MAX_DELEGATION_DEPTH - 1,
    )
    assert agent_as_tool(sub, "d")(task="x") == "fine"


# --- problem 2: context bloat -------------------------------------------

def test_a_long_answer_is_truncated_before_it_reaches_the_supervisor():
    long_answer = "y" * (MAX_DELEGATED_OUTPUT + 2000)
    sub = specialist(FakeClient(FakeResponse("end_turn", [text_block(long_answer)])))
    out = agent_as_tool(sub, "d")(task="x")
    assert len(out) < len(long_answer)
    assert out.endswith("[truncated]")


def test_a_short_answer_is_passed_through_untouched():
    sub = specialist(FakeClient(FakeResponse("end_turn", [text_block("brief")])))
    assert agent_as_tool(sub, "d")(task="x") == "brief"


# --- the real wiring -----------------------------------------------------

def test_the_supervisor_module_wires_up_without_calling_the_api(monkeypatch):
    import supervisor
    monkeypatch.setattr(supervisor, "Anthropic", lambda *a, **k: FakeClient())

    boss = supervisor.build(verbose=False)
    assert boss.depth == 0
    assert sorted(boss.tools) == ["ask_archivist", "ask_librarian"]


def test_specialists_hold_no_delegation_tools(monkeypatch):
    """Structurally loop-proof: nothing a specialist holds can delegate."""
    import supervisor
    monkeypatch.setattr(supervisor, "Anthropic", lambda *a, **k: FakeClient())

    boss = supervisor.build(verbose=False)
    for tool_name in boss.tools:
        sub = boss.tools[tool_name].__closure__[0].cell_contents
        assert not any(t.startswith("ask_") for t in sub.tools), sub.name
