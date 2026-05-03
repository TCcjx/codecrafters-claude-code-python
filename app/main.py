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


def tool_result_messages(message) -> list[dict]:
    """One tool message per tool_call (Read executes locally; unknown tools get an error string)."""
    out: list[dict] = []
    for call in getattr(message, "tool_calls", None) or []:
        fn_obj = getattr(call, "function", None)
        name = (getattr(fn_obj, "name", None) or "").casefold()
        call_id = getattr(call, "id", None) or ""
        raw_args = getattr(fn_obj, "arguments", None) or "{}"
        if name == "read":
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                content = f"Invalid tool arguments JSON: {raw_args!r}"
                print(content, file=sys.stderr)
            else:
                path = args.get("file_path")
                if not path:
                    content = "Read tool call missing file_path"
                    print(content, file=sys.stderr)
                else:
                    try:
                        content = Read(path)
                    except OSError as e:
                        content = f"Read({path!r}) failed: {e}"
                        print(content, file=sys.stderr)
        else:
            content = f"Unknown tool: {name!r}"
            print(content, file=sys.stderr)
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
