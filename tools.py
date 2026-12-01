import typing
import inspect
from fnmatch import fnmatch
from pathlib import Path

from memory import MemoryStore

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

# Relative paths are resolved against the project; this is also the default
# directory for list_directory.
PROJECT_ROOT = Path(__file__).resolve().parent

# --- File access policy -------------------------------------------------
# The agent chooses the paths it reads, so the policy lives here rather than
# relying on the model to behave. Everything under the home folder is
# readable except the exclusions below.

HOME = Path.home()

# Directly under the home folder, these are app data rather than your work.
BLOCKED_TOP_LEVEL = {"Library"}

# Hidden directories hold tool config and credentials (.ssh, .aws, .config,
# .gnupg, .docker, .kube, ...). Blocked wholesale rather than by name, so a
# tool invented tomorrow is covered too. Hidden *files* are judged separately,
# which keeps .gitignore and .python-version readable.
BLOCK_HIDDEN_DIRS = True

# Secret-bearing filenames, blocked anywhere - including inside this project,
# where .env holds the Anthropic API key.
BLOCKED_FILE_PATTERNS = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.keystore",
    "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*",
    "credentials", "*.kdbx", ".netrc", ".npmrc", ".pypirc", ".htpasswd",
)

# Scrubbed-by-convention exceptions to the patterns above.
ALLOWED_FILE_NAMES = {".env.example", ".env.sample", ".env.template"}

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
    """Turn a model-supplied path into an absolute path, or refuse it.

    A relative path is taken as relative to the project; an absolute path or
    one starting with ~ is used as given. Resolving comes first so that '../'
    hops and symlinks are judged by where they actually land, not by how they
    are spelled.
    """
    raw = Path(path).expanduser()
    target = raw if raw.is_absolute() else (PROJECT_ROOT / raw)
    target = target.resolve()

    # 1. Inside the home folder.
    if target != HOME and HOME not in target.parents:
        raise ToolError(
            f"path '{path}' resolves to {target}, outside the home folder - refusing"
        )

    parts = target.relative_to(HOME).parts
    if not parts:
        return target  # the home folder itself

    # 2. Not app data.
    if parts[0] in BLOCKED_TOP_LEVEL:
        raise ToolError(f"path '{path}' is under ~/{parts[0]}, which is off limits")

    # 3. No hidden directories anywhere in the path. Every component except
    #    the last is a directory by definition; the last one is checked with
    #    is_dir() so a hidden file still gets to rule 4.
    if BLOCK_HIDDEN_DIRS:
        for part in parts[:-1]:
            if part.startswith("."):
                raise ToolError(
                    f"path '{path}' goes through the hidden directory '{part}', "
                    f"which may hold credentials - refusing"
                )
        if parts[-1].startswith(".") and target.is_dir():
            raise ToolError(
                f"'{path}' is a hidden directory, which may hold credentials - refusing"
            )

    # 4. Not a secret-bearing filename.
    name = parts[-1]
    if name not in ALLOWED_FILE_NAMES:
        for pattern in BLOCKED_FILE_PATTERNS:
            if fnmatch(name, pattern):
                raise ToolError(
                    f"'{name}' matches the blocked pattern '{pattern}' - "
                    f"it may contain a secret, so it is never readable"
                )

    return target


@tool
def add(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b


@tool
def read_file(path: str) -> str:
    """Read a UTF-8 text file and return its contents.

    A bare path is relative to the project, e.g. "agent.py" or
    "Claude outputs/ProjectRecap.md". For anything outside the project, give
    an absolute path or one starting with ~, e.g. "~/Desktop/notes.txt".

    Anywhere in the home folder is readable. Refused: paths outside the home
    folder, ~/Library, hidden directories such as .ssh or .aws, and files
    whose names suggest secrets (.env, *.pem, *.key, id_rsa, credentials).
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

    A bare path is relative to the project, and the default is the project
    itself. For anywhere else in the home folder use an absolute path or one
    starting with ~, e.g. "~/Documents" or "~".

    Directories are marked with a trailing slash; files show their size in
    bytes. Hidden entries are omitted. Refused: paths outside the home folder,
    ~/Library, and hidden directories such as .ssh or .aws.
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


# One store, shared by every agent that is given the memory tools. Pointing
# two agents at the same file is what lets one use what the other learned.
MEMORY = MemoryStore()


@tool
def remember(fact: str) -> str:
    """Save a fact to long-term memory, so it survives after this task ends.

    Use it for things worth knowing later: a preference the user states, a
    decision made, a detail about the project. Write one self-contained fact
    per call, phrased so it still makes sense read cold in a month - "the user
    prefers plain English explanations", not "they said yes to that".

    Do not use it for the answer to the current question, or for anything
    already readable from a file.
    """
    memory_id = MEMORY.write(fact, source="agent")
    return f"Stored as memory {memory_id}."


@tool
def recall(query: str) -> str:
    """Search long-term memory for facts learned in earlier sessions.

    Matching is by keyword, so search with the words a fact would likely
    contain rather than a full question: "python version" rather than "what
    version of python does this use?". If nothing comes back, try fewer or
    different words before concluding it was never stored.
    """
    hits = MEMORY.search(query)
    if not hits:
        return f"No memories match '{query}'."
    return "\n".join(f"[{h['created_at']}] {h['content']}" for h in hits)


if __name__ == "__main__":
    import json

    for name, func in REGISTRY.items():
        print(f"--- {name} ---")
        print(json.dumps(func.schema, indent=2))
