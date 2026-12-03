import sys
from dataclasses import dataclass

from anthropic import Anthropic
from dotenv import load_dotenv

import tools as tool_module

load_dotenv()

DEFAULT_MODEL = "claude-haiku-5-5"

# How deep delegation may nest. A supervisor is depth 0, its specialists are
# depth 1. Without a cap, a supervisor that can reach an agent which can reach
# back would delegate in a circle until something ran out.
MAX_DELEGATION_DEPTH = 2

# A sub-agent's answer is pasted into the supervisor's conversation, so a
# chatty specialist is a cost problem. Cap what crosses the boundary.
MAX_DELEGATED_OUTPUT = 4000


@dataclass
class AgentResult:
    """What one run() call produced.

    ok is False when the agent ran out of steps or the model stopped for a
    reason other than finishing, so a caller - later, a supervisor - can tell
    a real answer from a failure without parsing the text.
    """

    ok: bool
    output: str
    steps: int
    error: str | None = None


class Agent:
    """One agent: a system prompt, a set of tools, and the loop that runs them.

    Each instance is independent, so a supervisor can hold several with
    different prompts and different slices of the tool set.
    """

    def __init__(
        self,
        name,
        system_prompt,
        tools=None,
        model=DEFAULT_MODEL,
        max_steps=10,
        verbose=True,
        client=None,
        depth=0,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.model = model
        self.max_steps = max_steps
        self.verbose = verbose
        self.depth = depth

        # One client can be shared by every agent; make one if not given.
        self.client = client or Anthropic()

        # No tools listed means every registered tool. Naming a subset is how
        # a specialist gets only what its job needs.
        chosen = list(tool_module.REGISTRY.values()) if tools is None else list(tools)
        self.tools = {func.schema["name"]: func for func in chosen}
        self.tool_schemas = [func.schema for func in chosen]

    def _log(self, message):
        """Print only when verbose. Sub-agents run quiet so the supervisor's
        output stays readable."""
        if self.verbose:
            print(message)

    def _execute(self, block):
        """Run one tool call and return its tool_result block.

        This never raises. A tool that blows up becomes a result the model can
        read, which is what lets it recover instead of taking the loop down.
        """
        self._log(f"[{self.name}] wants: {block.name}{block.input}")

        func = self.tools.get(block.name)
        if func is None:
            # The model asked for a tool this agent wasn't given.
            result, is_error = f"NoSuchTool: {block.name} is not available to {self.name}", True
        else:
            try:
                result, is_error = func(**block.input), False
            except Exception as e:
                result, is_error = f"{type(e).__name__}: {e}", True

        text = str(result)
        preview = text if len(text) <= 300 else text[:300] + f"... [{len(text)} chars total]"
        self._log(f"[{self.name}] result{' (ERROR)' if is_error else ''}: {preview}")

        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": text,
            "is_error": is_error,
        }

    def run(self, task):
        """Work on one task until done, and return an AgentResult.

        Each call starts a fresh conversation, so an agent can be reused for
        unrelated tasks without carrying the last one along.
        """
        messages = [{"role": "user", "content": task}]

        for step in range(self.max_steps):
            self._log(f"\n--- [{self.name}] step {step + 1} ---")

            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=self.system_prompt,
                tools=self.tool_schemas,
                messages=messages,
            )

            self._log(f"[{self.name}] stop_reason: {response.stop_reason}")

            if response.stop_reason != "tool_use":
                text = "".join(b.text for b in response.content if b.type == "text")

                # end_turn is the model finishing. Anything else that isn't a
                # tool call means it was cut off or declined, so the text is
                # not a trustworthy answer.
                if response.stop_reason == "end_turn":
                    return AgentResult(ok=True, output=text, steps=step + 1)
                return AgentResult(
                    ok=False,
                    output=text,
                    steps=step + 1,
                    error=f"stopped on {response.stop_reason}",
                )

            messages.append({"role": "assistant", "content": response.content})

            # Every result from this turn goes back in ONE user message.
            # Splitting them teaches the model to stop calling tools in parallel.
            results = [
                self._execute(block)
                for block in response.content
                if block.type == "tool_use"
            ]
            messages.append({"role": "user", "content": results})

        return AgentResult(
            ok=False,
            output="",
            steps=self.max_steps,
            error=f"hit max_steps ({self.max_steps}) without finishing",
        )


def agent_as_tool(agent, description):
    """Turn an agent into a tool another agent can call.

    This is the whole orchestration mechanism. A supervisor holding these
    needs no planner: the loop it already runs does the routing (which tool),
    the sequencing (one call, then the next, using the first result) and the
    aggregation (writing the final answer from what came back). Those are the
    three jobs of a supervisor, and the loop does them for tools already.

    description is the text the supervisor reads to decide where to send a
    request, so it is the single biggest lever on routing accuracy. State what
    the specialist can do AND what it cannot.
    """

    def delegate(task: str) -> str:
        # Problem 4, loops: depth is capped rather than trusted.
        if agent.depth >= MAX_DELEGATION_DEPTH:
            raise tool_module.ToolError(
                f"delegation too deep (depth {agent.depth}), refusing to call {agent.name}"
            )

        result = agent.run(task)

        # Problem 3, sub-agent failure: a failure is raised so the loop turns
        # it into an is_error result. The supervisor then sees what went wrong
        # and can retry, route elsewhere, or report partial success - rather
        # than one specialist taking the whole run down.
        if not result.ok:
            raise tool_module.ToolError(f"{agent.name} failed: {result.error}")

        # Problem 2, context bloat: what crosses the boundary is capped.
        output = result.output
        if len(output) > MAX_DELEGATED_OUTPUT:
            output = output[:MAX_DELEGATED_OUTPUT] + "\n[truncated]"
        return output

    delegate.__name__ = f"ask_{agent.name}"
    delegate.__doc__ = description
    return tool_module.tool(delegate)


DEFAULT_TASK = "List the files in the project, then read pyproject.toml and tell me which dependencies are declared."

if __name__ == "__main__":
    assistant = Agent(
        name="assistant",
        system_prompt=(
            "You are a helpful assistant working inside a Python project. "
            "Use the tools available to you when they help. "
            "If a tool returns an error, read it and try a different approach."
        ),
    )

    result = assistant.run(" ".join(sys.argv[1:]) or DEFAULT_TASK)

    if result.ok:
        print(f"\nFINAL ANSWER ({result.steps} steps):\n{result.output}")
    else:
        print(f"\nFAILED after {result.steps} steps: {result.error}")
        if result.output:
            print(f"partial output:\n{result.output}")
