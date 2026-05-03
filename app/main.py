import argparse
import json
import os
import sys

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def Read(file_path: str) -> str:
    """Read file contents from disk (implements the Read tool locally)."""
    with open(file_path, encoding="utf-8", errors="replace") as f:
        return f.read()


def handle_tool_calls(message) -> None:
    """Parse tool_calls on the assistant message; for Read, load file and print contents."""
    tool_calls = getattr(message, "tool_calls", None) or []
    for call in tool_calls:
        fn_obj = getattr(call, "function", None)
        name = (getattr(fn_obj, "name", None) or "").casefold()
        if name != "read":
            continue
        raw_args = getattr(fn_obj, "arguments", None) or "{}"
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            print(f"Invalid tool arguments JSON: {raw_args!r}", file=sys.stderr)
            continue
        path = args.get("file_path")
        if not path:
            print("Read tool call missing file_path", file=sys.stderr)
            continue
        try:
            content = Read(path)
        except OSError as e:
            print(f"Read({path!r}) failed: {e}", file=sys.stderr)
            continue
        print(content)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    chat = client.chat.completions.create(
        model="anthropic/claude-haiku-4.5",
        messages=[{"role": "user", "content": args.p}],
        tools=[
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
                        "description": "The path to the file to read"
                        }
                    },
                    "required": ["file_path"]
                    }
                }
            },
        ],
    )

    if not chat.choices or len(chat.choices) == 0:
        raise RuntimeError("no choices in response")

    message = chat.choices[0].message
    if message.content:
        print(message.content)
    handle_tool_calls(message)


if __name__ == "__main__":
    main()
