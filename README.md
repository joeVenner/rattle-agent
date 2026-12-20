<p align="center">
  <img src="assets/banner.png" alt="rattle-agent: the first AI agent built on Rattle" width="100%">
</p>

# rattle-agent

> **Proof of concept. This code has not been compiled yet.** It was written against Rattle's documentation and standard library source, but nobody has run it through the Rattle compiler. Expect build errors. Fixing them is the first way to contribute.

A terminal chat agent written in [Rattle](https://github.com/anthropics/rattle), the Rust-like language with machine-checked proofs. As far as we know, it is the first agent written in Rattle. It talks to a local model through [Ollama](https://ollama.com) and can look at and change the files in one folder.

```
you> what's in this folder, and is there a TODO anywhere?
  → list_dir {"path":"."}
    notes.md
    src/
  → search_text {"pattern":"TODO"}
    src/main.rs:12: // TODO: handle empty input
agent> There's notes.md and a src/ folder. One TODO, in src/main.rs line 12: handle empty input.
```

## Why Rattle?

An agent acts on what a model tells it, and a model's output is untrusted input. Rattle lets you **prove** what a program can and can't do. The goal of this project is an agent with a proved guarantee like:

> Whatever the model asks for, this program only reads and writes files inside the workspace, and never deletes anything.

That's a guarantee about the sandbox itself, not a promise in a README. **This PoC doesn't have that proof yet.** It enforces the rule in ordinary code (see `Workspace::resolve` in `src/tools.rs`), and proving it is the main item on the roadmap.

## What it does

- A chat REPL in the terminal, with `/help`, `/tools`, `/reset` and `/exit`.
- An agent loop: the model can call tools, see their results, and keep going, up to 16 steps per message.
- Eight built-in tools that work like terminal commands:

| Tool | Like | Changes files |
|---|---|---|
| `list_dir` | `ls` | no |
| `read_file` | `cat` | no |
| `find_files` | `find -name` | no |
| `search_text` | `grep -rn` | no |
| `write_file` | `cat > file` | yes, asks first |
| `edit_file` | a one-place find and replace | yes, asks first |
| `make_dir` | `mkdir -p` | yes, asks first |
| `move_path` | `mv`, without overwriting | yes, asks first |

**There is no shell tool.** Rattle's standard library can't start other programs (it has no `Command`), so the "terminal" is these commands, written in Rattle. That's also what makes the sandbox possible to prove. **There is no delete tool,** on purpose.

Every path must be relative to the workspace. Absolute paths, `..` and symbolic links are refused.

## Layout

| File | What it holds |
|---|---|
| `src/main.rs` | Command-line options, the chat REPL and the agent loop |
| `src/ollama.rs` | The Ollama `/api/chat` request and reply, with tool calls |
| `src/http.rs` | A minimal HTTP/1.1 client over plain TCP, including chunked replies |
| `src/json.rs` | A small JSON parser and serializer |
| `src/tools.rs` | The tools and the workspace sandbox |

Everything is written from scratch, since Rattle has no package manager. The code uses Rattle's [Rust dialect](https://github.com/anthropics/rattle/blob/main/rattle/tests/dialect/README.md) (`.rs` files), so it reads like ordinary Rust.

## Building (untested)

Rattle only targets **x86-64 Linux**, and you need to [build the Rattle compiler from source](https://github.com/anthropics/rattle/blob/main/rattle/README.md#building-from-source) first, which takes a few hours. Clone this repository next to Rattle's:

```
projects/
├── rattle/          # the Rattle repository
└── rattle-agent/    # this repository
```

Then, from `rattle-agent/`:

```sh
bazel build //:rattle-agent
```

The build skips proofs (`proved = False` in `BUILD.bazel`). If your Rattle checkout is elsewhere, change `path` in `MODULE.bazel` and the path in `.bazelrc`.

## Running

1. Install [Ollama](https://ollama.com) and pull a model that supports tool calling:
   ```sh
   ollama pull qwen3
   ```
2. Start the agent on a folder:
   ```sh
   bazel-bin/rattle-agent --workspace ~/some-folder
   ```

| Option | Default | Meaning |
|---|---|---|
| `--workspace DIR` | `.` | The folder the agent may work in |
| `--model NAME` | `qwen3` | The Ollama model |
| `--host HOST` | `127.0.0.1` | Where Ollama listens |
| `--port PORT` | `11434` | Ollama's port |
| `--yes` | off | Run file changes without asking |

If the agent runs in a Linux VM or container and Ollama on the host, start Ollama with `OLLAMA_HOST=0.0.0.0` and pass the host's address with `--host`.

## Known limitations

- **Never compiled.** See the warning at the top.
- **No proofs yet.** The sandbox is enforced by code, not by a proof.
- **Symlink race.** `resolve` checks each path for symbolic links and then uses it, so another program changing the folder at the same moment could slip a link in between the two steps.
- **Plain HTTP only.** Rattle has no TLS, so hosted APIs such as Claude's or OpenAI's need a local HTTPS proxy. Ollama on the same machine needs nothing.
- **No streaming.** The reply appears only once the model has finished.
- **The whole conversation is resent every turn,** and there is no limit on its length yet.

## Roadmap

1. Get it to compile and run against Ollama.
2. Tests for the JSON parser, the HTTP client and `Workspace::resolve`.
3. Move `tools.rs` to plain Rattle (`.rt`) and **prove the workspace confinement**, using Rattle's IO claims (`std::fs::logged`).
4. Stream replies as they're written.
5. An optional HTTPS proxy, for hosted models.

## Contributing

Issues and pull requests are welcome, especially build fixes, tests and proofs. Please keep changes small and say what you tested.

This project is separate from Rattle. Rattle is a research preview that doesn't accept contributions, so send fixes for this agent here, not there.

## License

Apache-2.0, the same as Rattle. See [LICENSE](LICENSE).
