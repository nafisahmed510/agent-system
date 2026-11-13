import os
from anthropic import Anthropic
from dotenv import load_dotenv
from tools import REGISTRY

load_dotenv()
client = Anthropic()

MODEL = "claude-haiku-5-5"

system_prompt = "You are a helpful assistant. Use the tools available to you when they help"

messages = [{"role": "user", "content": "Add 4 and 8, then shout the result"}]

tool_schemas = []
for f in REGISTRY.values():
    tool_schemas.append(f.schema)

max_steps = 10

for step in range(max_steps):
    print(f"\n--- step {step + 1} ---")

    response = client.messages.create(
        model = MODEL,
        max_tokens = 1024,
        system = system_prompt,
        tools = tool_schemas,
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
        except Exception as e:
            result = f"Tool raised an error: {e}"

        print(f"result: {result}")

        tool_results.append({
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": str(result)
        })

    messages.append({"role": "user", "content": tool_results})

else:
    print("\nGave up: hit max_steps without finishing.")
