"""
Minimal Claude Code–style agent: OpenAI-compatible chat + tool loop via OpenRouter.

The model may call Read, Write, or Bash; each call is executed locally and the
result is sent back until the assistant responds without tool calls.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import sys
from collections.abc import Callable

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
DEFAULT_MODEL = "anthropic/claude-haiku-4.5"


def Read(file_path: str) -> str:
    """Read a UTF-8 file from disk (Read tool)."""
    with open(file_path, encoding="utf-8", errors="replace") as f:
        return f.read()


def Write(file_path: str, content: str) -> str:
    """Write UTF-8 text to a path, creating parent directories as needed (Write tool)."""
    directory = os.path.dirname(os.path.abspath(file_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(file_path, "w", encoding="utf-8", newline="") as f:
        f.write(content)
    return f"Successfully wrote {len(content)} characters to {file_path!r}."


def Bash(command: str) -> str:
    """Run a shell command (Bash tool). Uses ``shell=True``.

    Honors ``BASH_TOOL_TIMEOUT`` (seconds, default 300). Use ``0`` or a negative
    value after parsing to mean no timeout (only ``> 0`` applies ``timeout=``).
    """
    raw = os.getenv("BASH_TOOL_TIMEOUT", "300")
    try:
        timeout_s = int(raw)
    except ValueError:
        timeout_s = 300
    common = dict(
        shell=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        if timeout_s > 0:
            proc = subprocess.run(command, timeout=timeout_s, **common)
        else:
            proc = subprocess.run(command, **common)
    except subprocess.TimeoutExpired:
        return f"Bash command timed out after {timeout_s} seconds."
    except OSError as e:
        return f"Bash({command!r}) failed: {e}"
    out = (proc.stdout or "").rstrip()
    err = (proc.stderr or "").rstrip()
    parts: list[str] = []
    if out:
        parts.append(out)
    if err:
        parts.append(f"[stderr]\n{err}")
    body = "\n".join(parts) if parts else "(no output)"
    return f"{body}\n[exit code: {proc.returncode}]"


def assistant_message_to_dict(message) -> dict:
    """Build a chat ``messages`` entry for an assistant turn (including tool_calls if any)."""
    d: dict = {"role": "assistant", "content": message.content}
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": getattr(tc, "type", None) or "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in tool_calls
        ]
    return d


tool_call_map: dict[str, Callable[..., str]] = {
    "read": Read,
    "write": Write,
    "bash": Bash,
}

CHAT_TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read and return the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read",
                    },
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path of the file to write to",
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute",
                    },
                },
            },
        },
    },
]


def _tool_stderr(message: str) -> str:
    """Emit a tool/argument problem to stderr and return the same text for the API."""
    print(message, file=sys.stderr)
    return message


def _invoke_tool_from_map(name: str, args: dict) -> str:
    """Look up ``name`` in ``tool_call_map``, validate args, run, return tool output text."""
    fn = tool_call_map.get(name)
    if fn is None:
        return _tool_stderr(f"Unknown tool: {name!r}")
    sig = inspect.signature(fn)
    kwargs: dict[str, str] = {}
    for pname in sig.parameters:
        if pname not in args:
            return _tool_stderr(f"{fn.__name__} tool call missing argument {pname!r}")
        val = args[pname]
        if pname == "file_path" and not val:
            return _tool_stderr(f"{fn.__name__} tool call missing or empty file_path")
        if pname == "content":
            if val is None:
                return _tool_stderr(f"{fn.__name__} tool call missing content")
            if not isinstance(val, str):
                val = str(val)
        if pname == "command":
            if val is None:
                return _tool_stderr(f"{fn.__name__} tool call missing command")
            if not isinstance(val, str):
                val = str(val)
            if not str(val).strip():
                return _tool_stderr(f"{fn.__name__} tool call missing or empty command")
        kwargs[pname] = val
    try:
        return fn(**kwargs)
    except OSError as e:
        path = kwargs.get("file_path", "")
        return _tool_stderr(f"{fn.__name__}({path!r}) failed: {e}")


def tool_result_messages(message) -> list[dict]:
    """Produce one ``role: tool`` message per tool_call using ``tool_call_map``."""
    out: list[dict] = []
    for call in getattr(message, "tool_calls", None) or []:
        fn_obj = getattr(call, "function", None)
        name = (getattr(fn_obj, "name", None) or "").casefold()
        call_id = getattr(call, "id", None) or ""
        raw_args = getattr(fn_obj, "arguments", None) or "{}"
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            content = _tool_stderr(f"Invalid tool arguments JSON: {raw_args!r}")
        else:
            if not isinstance(parsed, dict):
                content = _tool_stderr(
                    f"Tool arguments must be a JSON object, got {type(parsed).__name__}"
                )
            else:
                content = _invoke_tool_from_map(name, parsed)
        out.append({"role": "tool", "tool_call_id": call_id, "content": content})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenRouter-backed agent with Read / Write / Bash tools.")
    parser.add_argument(
        "-p",
        required=True,
        metavar="PROMPT",
        help="User message sent to the model",
    )
    ns = parser.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    model = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages: list[dict] = [{"role": "user", "content": ns.p}]
    message = None
    while True:
        chat = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=CHAT_TOOLS,
        )
        if not chat.choices:
            raise RuntimeError("no choices in response")
        message = chat.choices[0].message
        messages.append(assistant_message_to_dict(message))
        if not getattr(message, "tool_calls", None):
            break
        messages.extend(tool_result_messages(message))

    final = (message.content or "").strip()
    print(final)


if __name__ == "__main__":
    main()
