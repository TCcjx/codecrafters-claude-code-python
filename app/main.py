import argparse
import inspect
import json
import os
import subprocess
import sys
from collections.abc import Callable

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def Read(file_path: str) -> str:
    """Read file contents from disk (implements the Read tool locally)."""
    with open(file_path, encoding="utf-8", errors="replace") as f:
        return f.read()


def Write(file_path: str, content: str) -> str:
    """Write content to disk (implements the Write tool locally)."""
    directory = os.path.dirname(os.path.abspath(file_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(file_path, "w", encoding="utf-8", newline="") as f:
        f.write(content)
    return f"Successfully wrote {len(content)} characters to {file_path!r}."


def Bash(command: str) -> str:
    """Run a shell command and return stdout, stderr, and exit code (implements the Bash tool locally)."""
    try:
        timeout_s = int(os.getenv("BASH_TOOL_TIMEOUT", "300"))
    except ValueError:
        timeout_s = 300
    run_kw: dict = {
        "shell": True,
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if timeout_s > 0:
        run_kw["timeout"] = timeout_s
    try:
        proc = subprocess.run(command, **run_kw)
    except subprocess.TimeoutExpired:
        return f"Bash command timed out after {timeout_s} seconds."
    except OSError as e:
        return f"Bash({command!r}) failed: {e}"
    out = (proc.stdout or "").rstrip()
    err = (proc.stderr or "").rstrip()
    lines: list[str] = []
    if out:
        lines.append(out)
    if err:
        lines.append(f"[stderr]\n{err}")
    body = "\n".join(lines) if lines else "(no output)"
    return f"{body}\n[exit code: {proc.returncode}]"


def assistant_message_to_dict(message) -> dict:
    """Serialize assistant message for the next chat.completions request."""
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


def _invoke_tool_from_map(name: str, args: dict) -> str:
    """Resolve ``name`` via ``tool_call_map``, bind JSON args to the target callable, return tool text."""
    fn = tool_call_map.get(name)
    if fn is None:
        msg = f"Unknown tool: {name!r}"
        print(msg, file=sys.stderr)
        return msg
    sig = inspect.signature(fn)
    kwargs = {}
    for pname in sig.parameters:
        if pname not in args:
            msg = f"{fn.__name__} tool call missing argument {pname!r}"
            print(msg, file=sys.stderr)
            return msg
        val = args[pname]
        if pname == "file_path" and not val:
            msg = f"{fn.__name__} tool call missing or empty file_path"
            print(msg, file=sys.stderr)
            return msg
        if pname == "content":
            if val is None:
                msg = f"{fn.__name__} tool call missing content"
                print(msg, file=sys.stderr)
                return msg
            if not isinstance(val, str):
                val = str(val)
        if pname == "command":
            if val is None:
                msg = f"{fn.__name__} tool call missing command"
                print(msg, file=sys.stderr)
                return msg
            if not isinstance(val, str):
                val = str(val)
            if not val.strip():
                msg = f"{fn.__name__} tool call missing or empty command"
                print(msg, file=sys.stderr)
                return msg
        kwargs[pname] = val
    try:
        return fn(**kwargs)
    except OSError as e:
        path = kwargs.get("file_path", "")
        msg = f"{fn.__name__}({path!r}) failed: {e}"
        print(msg, file=sys.stderr)
        return msg


def tool_result_messages(message) -> list[dict]:
    """One tool message per tool_call; execution is driven by ``tool_call_map``."""
    out: list[dict] = []
    for call in getattr(message, "tool_calls", None) or []:
        fn_obj = getattr(call, "function", None)
        name = (getattr(fn_obj, "name", None) or "").casefold()
        call_id = getattr(call, "id", None) or ""
        raw_args = getattr(fn_obj, "arguments", None) or "{}"
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            content = f"Invalid tool arguments JSON: {raw_args!r}"
            print(content, file=sys.stderr)
        else:
            if not isinstance(args, dict):
                content = f"Tool arguments must be a JSON object, got {type(args).__name__}"
                print(content, file=sys.stderr)
            else:
                content = _invoke_tool_from_map(name, args)
        out.append({"role": "tool", "tool_call_id": call_id, "content": content})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    tools = [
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
                        }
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

    messages: list[dict] = [{"role": "user", "content": args.p}] # todo: 消息列表
    message = None
    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=tools,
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
