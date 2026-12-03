"""The @tool decorator, the file-access policy, and the file tools."""

import tempfile
from pathlib import Path

import pytest

import tools
from tools import (
    HOME,
    PROJECT_ROOT,
    ToolError,
    _resolve,
    list_directory,
    read_file,
    tool,
)


# --- the decorator ------------------------------------------------------

def test_schema_is_built_from_the_function():
    @tool
    def sample(name: str, times: int) -> str:
        """Do a sample thing."""
        return name * times

    assert sample.schema["name"] == "sample"
    assert sample.schema["description"] == "Do a sample thing."
    assert sample.schema["input_schema"]["properties"] == {
        "name": {"type": "string"},
        "times": {"type": "integer"},
    }
    assert tools.REGISTRY["sample"] is sample


def test_a_default_makes_a_parameter_optional():
    @tool
    def with_default(needed: str, optional: int = 3) -> str:
        """Has one required parameter."""
        return needed

    assert with_default.schema["input_schema"]["required"] == ["needed"]


def test_return_annotation_is_not_a_parameter():
    @tool
    def returns_bool(flag: bool) -> bool:
        """Returns a bool."""
        return flag

    assert "return" not in returns_bool.schema["input_schema"]["properties"]


def test_missing_docstring_is_refused():
    with pytest.raises(ValueError, match="docstring"):
        @tool
        def undocumented(x: int) -> int:
            return x


def test_unmapped_type_hint_is_refused_by_name():
    with pytest.raises(TypeError, match="no.*JSON Schema equivalent"):
        @tool
        def takes_a_set(items: set) -> int:
            """Takes a set, which has no schema type."""
            return len(items)


def test_indented_docstring_is_cleaned():
    @tool
    def multiline(x: int) -> int:
        """First line.

        Indented continuation.
        """
        return x

    assert "\n        Indented" not in multiline.schema["description"]
    assert "Indented continuation." in multiline.schema["description"]


# --- the file-access policy ---------------------------------------------

@pytest.mark.parametrize("path", [
    "agent.py",
    "tools.py",
    ".gitignore",            # hidden file, but not a secret
    ".python-version",
    ".env.example",          # scrubbed by convention
    "~",
    "~/Documents",
])
def test_allowed_paths(path):
    assert _resolve(path).is_absolute()


@pytest.mark.parametrize("path, reason", [
    ("/etc/passwd", "outside the home folder"),
    ("/tmp/x", "outside the home folder"),
    ("../../../../etc/hosts", "outside the home folder"),
    ("~/Library/Keychains/login.keychain-db", "off limits"),
    ("~/.ssh/id_rsa", "hidden directory"),
    ("~/.aws/credentials", "hidden directory"),
    ("~/.config/anything", "hidden directory"),
    (".venv/pyvenv.cfg", "hidden directory"),
    (".env", "blocked pattern"),
    (".env.local", "blocked pattern"),
    ("~/Documents/server.pem", "blocked pattern"),
    ("~/Downloads/private.key", "blocked pattern"),
    ("~/id_rsa", "blocked pattern"),
    ("~/.netrc", "blocked pattern"),
])
def test_blocked_paths(path, reason):
    with pytest.raises(ToolError, match=reason):
        _resolve(path)


def test_relative_paths_resolve_against_the_project():
    assert _resolve("agent.py") == PROJECT_ROOT / "agent.py"


def test_traversal_is_judged_after_resolving_not_before():
    """'project/../project/agent.py' lands inside, so it is allowed even
    though it contains '..'. The check is about where a path ends up."""
    assert _resolve(f"../{PROJECT_ROOT.name}/agent.py") == PROJECT_ROOT / "agent.py"


def test_home_itself_is_allowed():
    assert _resolve("~") == HOME


# --- read_file / list_directory -----------------------------------------

@pytest.fixture
def workspace():
    """A scratch directory inside the project, so the policy allows it."""
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as name:
        yield Path(name)


def test_read_file_returns_contents(workspace):
    f = workspace / "hello.txt"
    f.write_text("hello there", encoding="utf-8")
    assert read_file(f"{workspace.name}/hello.txt") == "hello there"


def test_read_file_on_missing_file(workspace):
    with pytest.raises(ToolError, match="no such file"):
        read_file(f"{workspace.name}/nope.txt")


def test_read_file_on_a_directory_points_at_the_other_tool(workspace):
    with pytest.raises(ToolError, match="[Uu]se list_directory"):
        read_file(workspace.name)


def test_read_file_rejects_binary(workspace):
    f = workspace / "blob.bin"
    f.write_bytes(b"\xff\xfe\x00\x01not utf8")
    with pytest.raises(ToolError, match="not UTF-8"):
        read_file(f"{workspace.name}/blob.bin")


def test_read_file_truncates_and_says_so(workspace):
    f = workspace / "big.txt"
    f.write_text("x" * (tools.MAX_READ_CHARS + 500), encoding="utf-8")
    out = read_file(f"{workspace.name}/big.txt")
    assert "truncated" in out
    assert len(out) < tools.MAX_READ_CHARS + 500


def test_list_directory_marks_dirs_and_sizes_files(workspace):
    (workspace / "sub").mkdir()
    (workspace / "a.txt").write_text("12345", encoding="utf-8")
    out = list_directory(workspace.name)
    assert "sub/" in out
    assert "a.txt  (5 bytes)" in out


def test_list_directory_hides_hidden_entries(workspace):
    (workspace / ".secret").write_text("x", encoding="utf-8")
    (workspace / "visible.txt").write_text("x", encoding="utf-8")
    out = list_directory(workspace.name)
    assert ".secret" not in out
    assert "visible.txt" in out


def test_list_directory_on_empty(workspace):
    assert list_directory(workspace.name) == "(empty)"


def test_list_directory_on_a_file_points_at_the_other_tool(workspace):
    (workspace / "a.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ToolError, match="[Uu]se read_file"):
        list_directory(f"{workspace.name}/a.txt")


def test_list_directory_defaults_to_the_project():
    assert "agent.py" in list_directory()
