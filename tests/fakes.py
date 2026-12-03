"""Stand-ins for the Anthropic client, so the suite runs offline and free."""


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
