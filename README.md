[![progress-banner](https://backend.codecrafters.io/progress/claude-code/f9cb80db-734a-47e3-944f-a0e2d34be808)](https://app.codecrafters.io/users/codecrafters-bot?r=2qF)

This is a starting point for Python solutions to the
["Build Your own Claude Code" Challenge](https://codecrafters.io/challenges/claude-code).

Claude Code is an AI coding assistant that uses Large Language Models (LLMs) to
understand code and perform actions through tool calls. In this challenge,
you'll build your own Claude Code from scratch by implementing an LLM-powered
coding assistant.

Along the way you'll learn about HTTP RESTful APIs, OpenAI-compatible tool
calling, agent loop, and how to integrate multiple tools into an AI assistant.

**Note**: If you're viewing this repo on GitHub, head over to
[codecrafters.io](https://codecrafters.io) to try the challenge.

---

## What this repository implements

The entry point is [`app/main.py`](app/main.py). It runs a small **agent loop**:

1. Send the user prompt (from `-p`) to an OpenAI-compatible **chat completions** API (default: [OpenRouter](https://openrouter.ai)).
2. If the model returns **tool calls**, each tool is executed **locally** and a `tool` role message is appended with the result.
3. Repeat until the assistant returns a message **without** tool calls.
4. Print the **final assistant text** to stdout.

### Tools

| Tool   | Role |
|--------|------|
| **Read**  | Read a UTF-8 file; `file_path` is required. |
| **Write** | Overwrite a file with `content`; creates parent directories. |
| **Bash**  | Run `command` via the system shell (`shell=True`). Captures stdout/stderr and appends `[exit code: N]`. |

Tool names in the API may use any casing; dispatch uses the lowercase key in `tool_call_map` (`read`, `write`, `bash`).

### Environment variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENROUTER_API_KEY` | **Yes** | API key for OpenRouter (or your OpenAI-compatible provider). |
| `OPENROUTER_BASE_URL` | No | Default `https://openrouter.ai/api/v1`. |
| `OPENROUTER_MODEL` | No | Default `anthropic/claude-haiku-4.5`. |
| `BASH_TOOL_TIMEOUT` | No | Seconds for Bash subprocess timeout; default `300`. Values `≤ 0` after parsing mean **no** timeout. |

### Running locally

```sh
export OPENROUTER_API_KEY=your_key_here
./your_program.sh -p "Summarize README.md"
```

Or with `uv` directly:

```sh
PYTHONSAFEPATH=1 PYTHONPATH=. uv run -m app.main -p "Your prompt"
```

### Security

**Bash** executes arbitrary shell commands on your machine. Only use this with prompts and models you trust, in an environment you control.

---

# Passing the first stage

The entry point for your `claude-code` implementation is in `app/main.py`.
Adjust it to match each stage’s tests, then submit:

```sh
codecrafters submit
```

# Stage 2 & beyond

Note: This section is for stages 2 and beyond.

1. Ensure you have `uv` installed locally.
2. Run `./your_program.sh` to run your program, which is implemented in
   `app/main.py`.
3. Run `codecrafters submit` to submit your solution to CodeCrafters. Test
   output will be streamed to your terminal.
