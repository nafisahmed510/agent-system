"""Phase 3: a supervisor that routes work to specialists.

The supervisor is an ordinary Agent. What makes it a supervisor is only its
tools: each one is another agent. Routing, sequencing and aggregation - the
three jobs of a supervisor - are what the loop already does with tools, so
there is no planner and no synthesiser here.

    python supervisor.py                       # the milestone request
    python supervisor.py "your own request"
"""

import sys

from anthropic import Anthropic

from agent import Agent, agent_as_tool
from tools import list_directory, read_file, recall, remember


def build(verbose=True):
    """Build the supervisor and its specialists over one shared client."""
    client = Anthropic()

    # Specialists are depth 1: they may be delegated TO, and the depth cap
    # stops anything they hold from delegating further than one more level.
    librarian = Agent(
        name="librarian",
        system_prompt=(
            "You answer questions about the files in this project by reading them. "
            "Quote exact values rather than paraphrasing. Be brief - your answer is "
            "passed to another agent, not to a person."
        ),
        tools=[read_file, list_directory],
        client=client,
        depth=1,
        verbose=verbose,
    )

    archivist = Agent(
        name="archivist",
        system_prompt=(
            "You keep this project's long-term memory. Asked to save something, "
            "store it with remember as a self-contained fact. Asked what is known, "
            "search with recall. You cannot read files - only memory."
        ),
        tools=[remember, recall],
        client=client,
        depth=1,
        verbose=verbose,
    )

    # Problem 1, routing: these descriptions are the single biggest lever on
    # whether a request reaches the right specialist. Each says what the agent
    # can do AND what it cannot, because the failure mode is a plausible-
    # sounding wrong choice.
    ask_librarian = agent_as_tool(
        librarian,
        """Ask the librarian a question about this project's files.

        It can read any file in the project and list directories, and it
        answers by quoting what the files actually say. Use it for the current
        state of the code, configuration, dependencies or documentation.

        It has no memory of earlier sessions and cannot save anything.
        """,
    )

    ask_archivist = agent_as_tool(
        archivist,
        """Ask the archivist to save a fact, or to retrieve what is already known.

        Use it to store something worth keeping ("remember that X") and to look
        up what was learned in an earlier session ("what do we know about X").

        It cannot read files. To record a fact about the project, get the fact
        from the librarian first, then pass it here.
        """,
    )

    supervisor = Agent(
        name="supervisor",
        system_prompt=(
            "You coordinate two specialists and do no work yourself.\n\n"
            "Route each part of a request to the specialist that can do it. When one "
            "part depends on another, do them in order and pass the first result into "
            "the second. If a specialist fails, read the error and decide whether to "
            "retry, ask the other one, or report what you could not do.\n\n"
            "Answer the user from what the specialists return. Say which one supplied "
            "what, and never invent a fact neither of them gave you."
        ),
        tools=[ask_librarian, ask_archivist],
        client=client,
        depth=0,
        max_steps=12,
        verbose=verbose,
    )
    return supervisor


MILESTONE = (
    "Find out which Python version this project requires, "
    "then save that fact to long-term memory."
)

if __name__ == "__main__":
    result = build().run(" ".join(sys.argv[1:]) or MILESTONE)
    print("\n" + "=" * 60)
    if result.ok:
        print(f"SUPERVISOR ANSWER ({result.steps} steps):\n{result.output}")
    else:
        print(f"FAILED after {result.steps} steps: {result.error}")
        if result.output:
            print(result.output)
