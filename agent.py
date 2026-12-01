import sys

from anthropic import Anthropic
from dotenv import load_dotenv
from tools import REGISTRY

load_dotenv()
client = Anthropic()

MODEL = "claude-haiku-5-5"

system_prompt = (
    "You are a helpful assistant working inside a Python project. "
    "Use the tools available to you when they help. "
    "If a tool returns an error, read it and try a different approach."
)

DEFAULT_TASK = "List the files in the project, then read pyproject.toml and tell me which dependencies are declared."

# Pass a task on the command line, or fall back to the default:
#   python agent.py "read README.md and summarise it"
task = " ".join(sys.argv[1:]) or DEFAULT_TASK

messages = [{"role": "user", "content": task}]

tool_schemas = [func.schema for func in REGISTRY.values()]

max_steps = 10

for step in range(max_steps):
    print(f"\n--- step {step + 1} ---")

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=system_prompt,
        tools=tool_schemas,
        messages=messages,
    )

    print("stop_reason:", response.stop_reason)

    if response.stop_reason != "tool_use":
        final_text = ""
        for block in response.content:
            if block.type == "text":
                final_text = final_text + block.text
        print("\nFINAL ANSWER:", final_text)
        break

    messages.append({"role": "assistant", "content": response.content})

    tool_results = []

    for block in response.content:
        if block.type != "tool_use":
            continue

        print(f"model wants: {block.name}{block.input}")

        func = REGISTRY[block.name]
        try:
            result = func(**block.input)
            is_error = False
        except Exception as e:
            # The failure goes back to the model as a tool result rather than
            # raising, so it can read what went wrong and try something else.
            result = f"{type(e).__name__}: {e}"
            is_error = True

        preview = str(result)
        if len(preview) > 300:
            preview = preview[:300] + f"... [{len(str(result))} chars total]"
        print(f"result{' (ERROR)' if is_error else ''}: {preview}")

        tool_results.append({
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": str(result),
            "is_error": is_error,
        })

    messages.append({"role": "user", "content": tool_results})

else:
    print("\nGave up: hit max_steps without finishing.")
