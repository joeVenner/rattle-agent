//! rattle-agent: a chat agent with file tools, written in Rattle, talking to a local Ollama model.
//!
//! This is a proof of concept. It is written in Rattle's Rust dialect and is
//! meant to be built with `--unproved` / `proved = False` for now.

mod http;
mod json;
mod ollama;
mod tools;

use std::io::{self, Write};
use std::path::PathBuf;

use json::Json;
use ollama::{AssistantReply, OllamaConfig};
use tools::Workspace;

/// The most model turns one message may take, so a confused model can't loop forever.
const MAX_STEPS_PER_MESSAGE: usize = 16;
/// How much of a tool's result is echoed in the terminal. The model always gets all of it.
const PREVIEW_CHARS: usize = 300;

const SYSTEM_PROMPT: &str = "You are rattle-agent, a helpful assistant that works on the files in one folder, called the workspace. \
Use the tools to look at files before you answer questions about them. \
All paths are relative to the workspace; absolute paths, '..' and symbolic links are refused. \
There is no shell and no delete tool. The user approves every change to a file, and may refuse. \
Keep answers short and say what you changed.";

const HELP: &str = "Commands:
  /help    show this help
  /tools   list the agent's tools
  /reset   forget the conversation
  /exit    quit (Ctrl-D works too)
Anything else is sent to the model.";

/// What the command line asked for.
struct Options {
    workspace: PathBuf,
    config: OllamaConfig,
    is_auto_approve: bool,
}

fn usage() -> String {
    "usage: rattle-agent [--workspace DIR] [--model NAME] [--host HOST] [--port PORT] [--yes]

  --workspace DIR   the folder the agent may work in (default: current folder)
  --model NAME      the Ollama model to use (default: qwen3)
  --host HOST       where Ollama listens (default: 127.0.0.1)
  --port PORT       Ollama's port (default: 11434)
  --yes             run file changes without asking (careful)"
        .to_string()
}

fn parse_options(arguments: Vec<String>) -> Result<Options, String> {
    let mut options = Options {
        workspace: PathBuf::from("."),
        config: OllamaConfig { host: "127.0.0.1".to_string(), port: 11434, model: "qwen3".to_string() },
        is_auto_approve: false,
    };
    let mut index = 1;
    while index < arguments.len() {
        let flag = arguments[index].as_str();
        if flag == "--yes" {
            options.is_auto_approve = true;
            index += 1;
            continue;
        }
        if flag == "--help" || flag == "-h" {
            return Err(usage());
        }
        if index + 1 >= arguments.len() {
            return Err(format!("{} needs a value\n\n{}", flag, usage()));
        }
        let value = arguments[index + 1].clone();
        match flag {
            "--workspace" => options.workspace = PathBuf::from(value),
            "--model" => options.config.model = value,
            "--host" => options.config.host = value,
            "--port" => match value.parse::<u16>() {
                Ok(port) => options.config.port = port,
                Err(_) => return Err(format!("'{}' is not a port number", value)),
            },
            _ => return Err(format!("unknown option '{}'\n\n{}", flag, usage())),
        }
        index += 2;
    }
    Ok(options)
}

/// Prints a prompt and reads one line. `None` means the input ended.
fn prompt_line(prompt: &str) -> Option<String> {
    print!("{}", prompt);
    let _ = io::stdout().flush();
    let mut line = String::new();
    match io::stdin().read_line(&mut line) {
        Ok(0) => None,
        Ok(_) => Some(line.trim_end().to_string()),
        Err(error) => {
            eprintln!("can't read input: {}", error);
            None
        }
    }
}

fn preview(text: &str) -> String {
    let short: String = text.chars().take(PREVIEW_CHARS).collect();
    if short.len() < text.len() {
        format!("{} …", short)
    } else {
        short
    }
}

fn ask_approval(call: &ollama::ToolCall) -> bool {
    let question = format!("  allow {} {}? [y/N] ", call.name, call.arguments.to_json());
    match prompt_line(&question) {
        Some(answer) => answer.trim() == "y" || answer.trim() == "yes",
        None => false,
    }
}

/// Runs the model and its tool calls until it answers without asking for a tool.
fn run_turn(options: &Options, workspace: &Workspace, history: &mut Vec<Json>, tool_definitions: &Json) {
    for _ in 0..MAX_STEPS_PER_MESSAGE {
        let reply: AssistantReply = match ollama::chat(&options.config, history.as_slice(), tool_definitions) {
            Ok(reply) => reply,
            Err(error) => {
                eprintln!("error: {}", error);
                return;
            }
        };
        history.push(ollama::assistant_message(&reply));
        if !reply.content.trim().is_empty() {
            println!("\nagent> {}\n", reply.content.trim());
        }
        if reply.tool_calls.is_empty() {
            return;
        }
        for call in &reply.tool_calls {
            println!("  → {} {}", call.name, call.arguments.to_json());
            let is_allowed = !tools::is_mutating(&call.name) || options.is_auto_approve || ask_approval(call);
            let result = if is_allowed {
                workspace.execute(call)
            } else {
                "error: the user refused this change".to_string()
            };
            println!("    {}", preview(&result).replace('\n', "\n    "));
            history.push(ollama::tool_message(&call.name, &result));
        }
    }
    println!("(stopped after {} steps; send another message to continue)", MAX_STEPS_PER_MESSAGE);
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let options = match parse_options(arguments) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{}", message);
            std::process::exit(2);
        }
    };
    match std::fs::metadata(&options.workspace) {
        Ok(metadata) if metadata.is_dir() => {}
        _ => {
            eprintln!("the workspace '{}' is not a directory", options.workspace.display());
            std::process::exit(2);
        }
    }

    let workspace = Workspace { root: options.workspace.clone() };
    let tool_definitions = tools::tool_definitions();
    let mut history = vec![ollama::system_message(SYSTEM_PROMPT)];

    println!("rattle-agent (proof of concept) · model {} at {}:{}", options.config.model, options.config.host, options.config.port);
    println!("workspace: {}", options.workspace.display());
    println!("Type /help for commands.\n");

    loop {
        let line = match prompt_line("you> ") {
            Some(line) => line,
            None => break,
        };
        let message = line.trim();
        if message.is_empty() {
            continue;
        }
        match message {
            "/exit" | "/quit" => break,
            "/help" => println!("{}", HELP),
            "/tools" => {
                for spec in tools::tool_specs() {
                    let marker = if spec.is_mutating { " (asks first)" } else { "" };
                    println!("  {}{}: {}", spec.name, marker, spec.description);
                }
            }
            "/reset" => {
                history = vec![ollama::system_message(SYSTEM_PROMPT)];
                println!("(conversation cleared)");
            }
            _ => {
                history.push(ollama::user_message(message));
                run_turn(&options, &workspace, &mut history, &tool_definitions);
            }
        }
    }
    println!("bye");
}
