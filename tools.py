import typing
import inspect
from pathlib import Path

REGISTRY = {}

# Python type hint -> JSON Schema type. The model reads the JSON side.
TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

# Every file tool is confined to this directory.
PROJECT_ROOT = Path(__file__).resolve().parent

# How much of a file read_file will hand back, in characters.
MAX_READ_CHARS = 20_000


class ToolError(Exception):
    """A failure the model should see and can recover from.

    Raised deliberately by a tool for an expected problem (missing file, bad
    path). The loop turns it into a tool_result with is_error set, so the model
    can read it and try something else instead of the program crashing.
    """


def tool(func):
    """Register a function as a tool and attach its JSON schema.

    The schema is built from the function itself: type hints become parameter
    types, parameters without a default become required, and the docstring
    becomes the description the model uses to decide whether to call it.
    """
    if not func.__doc__:
        raise ValueError(
            f"{func.__name__}(): needs a docstring. It becomes the tool "
            f"description the model reads to decide whether to call this."
        )

    hints = typing.get_type_hints(func)
    properties = {}
    for param_name, param_type in hints.items():
        if param_name == "return":
            continue
        if param_type not in TYPE_MAP:
            supported = ", ".join(sorted(t.__name__ for t in TYPE_MAP))
            raise TypeError(
                f"{func.__name__}(): parameter '{param_name}' is annotated "
                f"{getattr(param_type, '__name__', param_type)}, which has no "
                f"JSON Schema equivalent. Add it to TYPE_MAP or change the hint. "
                f"Supported: {supported}"
            )
        properties[param_name] = {"type": TYPE_MAP[param_type]}

    signature = inspect.signature(func)
    required = []
    for param_name, param in signature.parameters.items():
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    func.schema = {
        "name": func.__name__,
        "description": inspect.cleandoc(func.__doc__),
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }
    REGISTRY[func.__name__] = func
    return func


def _resolve(path: str) -> Path:
    """Turn a model-supplied path into an absolute path inside PROJECT_ROOT.

    Resolving first, then checking, is what stops '../../.ssh/id_rsa' and
    symlinks pointing outside the project.
    """
    target = (PROJECT_ROOT / path).resolve()
    if target != PROJECT_ROOT and PROJECT_ROOT not in target.parents:
        raise ToolError(
            f"path '{path}' resolves outside the project directory, refusing to touch it"
        )
    return target


@tool
def add(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b


@tool
def read_file(path: str) -> str:
    """Read a UTF-8 text file and return its contents.

    The path is relative to the project root, e.g. "agent.py" or
    "Claude outputs/ProjectRecap.md".
    """
    target = _resolve(path)
    if not target.exists():
        raise ToolError(f"no such file: {path}")
    if target.is_dir():
        raise ToolError(f"'{path}' is a directory, not a file. Use list_directory.")
    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ToolError(f"'{path}' is not UTF-8 text - it looks like a binary file")
    if len(text) > MAX_READ_CHARS:
        return (
            text[:MAX_READ_CHARS]
            + f"\n\n[truncated: file is {len(text)} characters, showing first {MAX_READ_CHARS}]"
        )
    return text


@tool
def list_directory(path: str = ".") -> str:
    """List the files and folders in a directory.

    The path is relative to the project root, and defaults to the root itself.
    Directories are marked with a trailing slash; files show their size in bytes.
    """
    target = _resolve(path)
    if not target.exists():
        raise ToolError(f"no such directory: {path}")
    if not target.is_dir():
        raise ToolError(f"'{path}' is a file, not a directory. Use read_file.")

    lines = []
    for entry in sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower())):
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            lines.append(f"{entry.name}/")
        else:
            lines.append(f"{entry.name}  ({entry.stat().st_size} bytes)")
    return "\n".join(lines) if lines else "(empty)"


if __name__ == "__main__":
    import json

    for name, func in REGISTRY.items():
        print(f"--- {name} ---")
        print(json.dumps(func.schema, indent=2))
