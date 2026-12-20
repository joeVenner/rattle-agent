//! The Ollama chat API: build a request, send it, and read the reply.
//!
//! See https://github.com/ollama/ollama/blob/main/docs/api.md#chat-request-with-tools

use std::fmt;

use crate::http::{self, HttpError};
use crate::json::{self, Json, JsonError};

/// Where the model server runs and which model to ask.
pub struct OllamaConfig {
    pub host: String,
    pub port: u16,
    pub model: String,
}

/// A request from the model to run one tool.
#[derive(Debug, Clone)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Json,
}

/// One assistant turn: its text, and any tools it wants run.
pub struct AssistantReply {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

/// Why a chat request failed.
#[derive(Debug)]
pub enum OllamaError {
    Http(HttpError),
    Status(u16, String),
    BadJson(JsonError),
    BadReply(String),
}

impl fmt::Display for OllamaError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            OllamaError::Http(error) => write!(f, "{} (is `ollama serve` running?)", error),
            OllamaError::Status(code, body) => write!(f, "Ollama answered {}: {}", code, body),
            OllamaError::BadJson(error) => write!(f, "Ollama's reply is not JSON: {}", error),
            OllamaError::BadReply(message) => write!(f, "unexpected reply from Ollama: {}", message),
        }
    }
}

impl From<HttpError> for OllamaError {
    fn from(error: HttpError) -> OllamaError {
        OllamaError::Http(error)
    }
}

/// A chat message from the system.
pub fn system_message(content: &str) -> Json {
    Json::object(vec![("role", Json::text("system")), ("content", Json::text(content))])
}

/// A chat message from the user.
pub fn user_message(content: &str) -> Json {
    Json::object(vec![("role", Json::text("user")), ("content", Json::text(content))])
}

/// The assistant's turn as history, with its tool calls, so the model sees what it asked for.
pub fn assistant_message(reply: &AssistantReply) -> Json {
    let mut calls = Vec::new();
    for call in &reply.tool_calls {
        let function = Json::object(vec![("name", Json::text(&call.name)), ("arguments", call.arguments.clone())]);
        calls.push(Json::object(vec![("function", function)]));
    }
    let mut fields = vec![("role", Json::text("assistant")), ("content", Json::text(&reply.content))];
    if !calls.is_empty() {
        fields.push(("tool_calls", Json::Array(calls)));
    }
    Json::object(fields)
}

/// A tool's result, sent back to the model.
pub fn tool_message(tool_name: &str, content: &str) -> Json {
    Json::object(vec![
        ("role", Json::text("tool")),
        ("tool_name", Json::text(tool_name)),
        ("content", Json::text(content)),
    ])
}

/// Sends the conversation and the tool definitions, and returns the model's next turn.
pub fn chat(config: &OllamaConfig, messages: &[Json], tools: &Json) -> Result<AssistantReply, OllamaError> {
    let request = Json::object(vec![
        ("model", Json::text(&config.model)),
        ("messages", Json::Array(messages.to_vec())),
        ("tools", tools.clone()),
        ("stream", Json::Bool(false)),
    ]);
    let response = http::post_json(&config.host, config.port, "/api/chat", &request.to_json())?;
    let body = String::from_utf8_lossy(&response.body).to_string();
    if response.status != 200 {
        return Err(OllamaError::Status(response.status, body));
    }
    let reply = match json::parse(&body) {
        Ok(value) => value,
        Err(error) => return Err(OllamaError::BadJson(error)),
    };
    parse_reply(&reply)
}

/// Reads `message.content` and `message.tool_calls` out of a chat response.
pub fn parse_reply(reply: &Json) -> Result<AssistantReply, OllamaError> {
    if let Some(error) = reply.get("error").and_then(|value| value.as_str()) {
        return Err(OllamaError::BadReply(error.to_string()));
    }
    let message = match reply.get("message") {
        Some(message) => message,
        None => return Err(OllamaError::BadReply("no `message` field".to_string())),
    };
    let content = message.get("content").and_then(|value| value.as_str()).unwrap_or("").to_string();

    let mut tool_calls = Vec::new();
    if let Some(calls) = message.get("tool_calls").and_then(|value| value.as_array()) {
        for call in calls {
            let function = match call.get("function") {
                Some(function) => function,
                None => continue,
            };
            let name = match function.get("name").and_then(|value| value.as_str()) {
                Some(name) => name.to_string(),
                None => continue,
            };
            let arguments = normalize_arguments(function.get("arguments"));
            tool_calls.push(ToolCall { name, arguments });
        }
    }
    Ok(AssistantReply { content, tool_calls })
}

/// Ollama sends arguments as an object, but some models put a JSON string there.
fn normalize_arguments(arguments: Option<&Json>) -> Json {
    match arguments {
        Some(Json::Object(fields)) => Json::Object(fields.clone()),
        Some(Json::String(text)) => match json::parse(text) {
            Ok(Json::Object(fields)) => Json::Object(fields),
            _ => Json::Object(Vec::new()),
        },
        _ => Json::Object(Vec::new()),
    }
}
