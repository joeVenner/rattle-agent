//! The agent's tools: a small set of built-in terminal commands, confined to one folder.
//!
//! Rattle can't start other programs (its standard library has no `Command`),
//! so there is no shell. These are the commands an agent usually reaches for,
//! written in Rattle, and every path goes through `Workspace::resolve`.
//! There is deliberately no delete tool.

use std::fs;
use std::path::PathBuf;

use crate::json::Json;
use crate::ollama::ToolCall;

/// The most text `read_file` returns, so one file can't flood the model's context.
const MAX_READ_BYTES: usize = 64 * 1024;
/// Files larger than this aren't read or searched at all.
const MAX_FILE_BYTES: u64 = 1024 * 1024;
/// The most lines `find_files` and `search_text` return.
const MAX_RESULTS: usize = 200;
/// The most directory entries one walk visits, so a huge tree can't hang the agent.
const MAX_VISITED: usize = 20_000;
/// The longest line that `search_text` shows.
const MAX_LINE_CHARS: usize = 200;

/// One parameter of a tool. All parameters are strings.
pub struct Param {
    pub name: &'static str,
    pub description: &'static str,
    pub is_required: bool,
}

/// A tool's name, what it does, its parameters, and whether it changes files.
pub struct ToolSpec {
    pub name: &'static str,
    pub description: &'static str,
    pub params: Vec<Param>,
    pub is_mutating: bool,
}

fn param(name: &'static str, description: &'static str, is_required: bool) -> Param {
    Param { name, description, is_required }
}

/// Every tool the agent offers the model.
pub fn tool_specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "list_dir",
            description: "List the entries of a directory, like `ls`. Directories end with '/'.",
            params: vec![param("path", "Directory relative to the workspace. Use '.' for the workspace itself.", false)],
            is_mutating: false,
        },
        ToolSpec {
            name: "read_file",
            description: "Read a text file, like `cat`. Long files are cut at 64 KB.",
            params: vec![param("path", "File relative to the workspace.", true)],
            is_mutating: false,
        },
        ToolSpec {
            name: "find_files",
            description: "Find files and directories whose name contains some text, like `find -name`.",
            params: vec![
                param("name_contains", "Text that the name must contain. Case-sensitive.", true),
                param("path", "Directory to search under. Defaults to the workspace.", false),
            ],
            is_mutating: false,
        },
        ToolSpec {
            name: "search_text",
            description: "Search text files for lines that contain some text, like `grep -rn`.",
            params: vec![
                param("pattern", "Plain text to look for, not a regex. Case-sensitive.", true),
                param("path", "File or directory to search. Defaults to the workspace.", false),
            ],
            is_mutating: false,
        },
        ToolSpec {
            name: "write_file",
            description: "Create or overwrite a file with the given content. Creates missing parent directories.",
            params: vec![
                param("path", "File relative to the workspace.", true),
                param("content", "The whole new content of the file.", true),
            ],
            is_mutating: true,
        },
        ToolSpec {
            name: "edit_file",
            description: "Replace one exact piece of text in a file. The old text must occur exactly once.",
            params: vec![
                param("path", "File relative to the workspace.", true),
                param("old_text", "The exact text to replace.", true),
                param("new_text", "The text to put in its place.", true),
            ],
            is_mutating: true,
        },
        ToolSpec {
            name: "make_dir",
            description: "Create a directory and any missing parents, like `mkdir -p`.",
            params: vec![param("path", "Directory relative to the workspace.", true)],
            is_mutating: true,
        },
        ToolSpec {
            name: "move_path",
            description: "Move or rename a file or directory, like `mv`. Refuses to overwrite.",
            params: vec![
                param("from", "Existing path relative to the workspace.", true),
                param("to", "New path relative to the workspace. Must not exist yet.", true),
            ],
            is_mutating: true,
        },
    ]
}

/// The tool definitions in the shape that Ollama's `tools` field expects.
pub fn tool_definitions() -> Json {
    let mut definitions = Vec::new();
    for spec in tool_specs() {
        let mut properties = Vec::new();
        let mut required = Vec::new();
        for p in &spec.params {
            let schema = Json::object(vec![("type", Json::text("string")), ("description", Json::text(p.description))]);
            properties.push((p.name.to_string(), schema));
            if p.is_required {
                required.push(Json::text(p.name));
            }
        }
        let parameters = Json::object(vec![
            ("type", Json::text("object")),
            ("properties", Json::Object(properties)),
            ("required", Json::Array(required)),
        ]);
        let function = Json::object(vec![
            ("name", Json::text(spec.name)),
            ("description", Json::text(spec.description)),
            ("parameters", parameters),
        ]);
        definitions.push(Json::object(vec![("type", Json::text("function")), ("function", function)]));
    }
    Json::Array(definitions)
}

/// Whether a tool changes files, so the user is asked first. Unknown tools count as mutating.
pub fn is_mutating(tool_name: &str) -> bool {
    for spec in tool_specs() {
        if spec.name == tool_name {
            return spec.is_mutating;
        }
    }
    true
}

/// The folder the agent may work in. No tool reaches outside it.
pub struct Workspace {
    pub root: PathBuf,
}

impl Workspace {
    /// Turns a path from the model into one under the root, or refuses it.
    ///
    /// It refuses absolute paths, `..`, and any symbolic link along the way,
    /// so a link inside the workspace can't point the agent outside it.
    /// The check and the use are separate steps, so a program racing the agent
    /// could still swap in a link between them. Proving this check is the
    /// project's next step.
    pub fn resolve(&self, relative: &str) -> Result<PathBuf, String> {
        if relative.starts_with('/') {
            return Err(format!("'{}' is absolute; use a path relative to the workspace", relative));
        }
        if relative.contains('\0') {
            return Err("paths can't contain a NUL byte".to_string());
        }
        let mut path = self.root.clone();
        for part in relative.split('/') {
            if part.is_empty() || part == "." {
                continue;
            }
            if part == ".." {
                return Err(format!("'{}' uses '..'; paths must stay inside the workspace", relative));
            }
            path.push(part);
            if let Ok(metadata) = fs::symlink_metadata(&path) {
                if metadata.file_type().is_symlink() {
                    return Err(format!("'{}' goes through a symbolic link, which the agent doesn't follow", relative));
                }
            }
        }
        Ok(path)
    }

    /// Like `resolve`, but refuses the workspace root itself, for tools that change a path.
    fn resolve_inner(&self, relative: &str) -> Result<PathBuf, String> {
        if normalized(relative).is_empty() {
            return Err("this tool needs a path inside the workspace, not the workspace itself".to_string());
        }
        self.resolve(relative)
    }

    /// Runs one tool call. The result is text for the model, also when the tool fails.
    pub fn execute(&self, call: &ToolCall) -> String {
        let outcome = match call.name.as_str() {
            "list_dir" => self.list_dir(optional_arg(&call.arguments, "path", ".")),
            "read_file" => required_arg(&call.arguments, "path").and_then(|path| self.read_file(path)),
            "find_files" => required_arg(&call.arguments, "name_contains")
                .and_then(|needle| self.find_files(optional_arg(&call.arguments, "path", "."), needle)),
            "search_text" => required_arg(&call.arguments, "pattern")
                .and_then(|pattern| self.search_text(optional_arg(&call.arguments, "path", "."), pattern)),
            "write_file" => self.write_file(&call.arguments),
            "edit_file" => self.edit_file(&call.arguments),
            "make_dir" => required_arg(&call.arguments, "path").and_then(|path| self.make_dir(path)),
            "move_path" => self.move_path(&call.arguments),
            other => Err(format!("there is no tool named '{}'", other)),
        };
        match outcome {
            Ok(text) => text,
            Err(message) => format!("error: {}", message),
        }
    }

    fn list_dir(&self, relative: &str) -> Result<String, String> {
        let path = self.resolve(relative)?;
        let entries = match fs::read_dir(&path) {
            Ok(entries) => entries,
            Err(error) => return Err(format!("can't list '{}': {}", relative, error)),
        };
        let mut names = Vec::new();
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => return Err(format!("can't list '{}': {}", relative, error)),
            };
            let mut name = entry.file_name().to_string_lossy().to_string();
            if let Ok(kind) = entry.file_type() {
                if kind.is_dir() {
                    name.push('/');
                } else if kind.is_symlink() {
                    name.push_str(" (symlink, not followed)");
                }
            }
            names.push(name);
        }
        if names.is_empty() {
            return Ok(format!("'{}' is empty", relative));
        }
        names.sort();
        Ok(names.join("\n"))
    }

    fn read_file(&self, relative: &str) -> Result<String, String> {
        let path = self.resolve(relative)?;
        let size = match fs::metadata(&path) {
            Ok(metadata) => {
                if metadata.is_dir() {
                    return Err(format!("'{}' is a directory; use list_dir", relative));
                }
                metadata.len()
            }
            Err(error) => return Err(format!("can't read '{}': {}", relative, error)),
        };
        if size > MAX_FILE_BYTES {
            return Err(format!("'{}' is {} bytes, more than the {} the agent reads", relative, size, MAX_FILE_BYTES));
        }
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) => return Err(format!("can't read '{}': {}", relative, error)),
        };
        let text = match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(_) => return Ok(format!("'{}' is a binary file of {} bytes", relative, size)),
        };
        if text.len() <= MAX_READ_BYTES {
            return Ok(text);
        }
        let cut = char_boundary_at_most(&text, MAX_READ_BYTES);
        Ok(format!("{}\n[cut at {} of {} bytes]", &text[..cut], cut, text.len()))
    }

    fn find_files(&self, relative: &str, needle: &str) -> Result<String, String> {
        let start = self.resolve(relative)?;
        let mut found = Vec::new();
        let mut is_truncated = false;
        let mut visited = 0;
        let mut pending: Vec<(PathBuf, String)> = vec![(start, normalized(relative))];
        while let Some((directory, shown)) = pending.pop() {
            let entries = match fs::read_dir(&directory) {
                Ok(entries) => entries,
                Err(_) => continue,
            };
            for entry in entries {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(_) => continue,
                };
                visited += 1;
                if visited > MAX_VISITED || found.len() >= MAX_RESULTS {
                    is_truncated = true;
                    break;
                }
                let name = entry.file_name().to_string_lossy().to_string();
                let child = join_shown(&shown, &name);
                let is_dir = match entry.file_type() {
                    Ok(kind) => kind.is_dir(),
                    Err(_) => false,
                };
                if name.contains(needle) {
                    found.push(if is_dir { format!("{}/", child) } else { child.clone() });
                }
                // `file_type` doesn't follow links, so a linked directory is never entered.
                if is_dir && name != ".git" {
                    pending.push((entry.path(), child));
                }
            }
            if is_truncated {
                break;
            }
        }
        if found.is_empty() {
            return Ok(format!("no names contain '{}'", needle));
        }
        found.sort();
        let mut text = found.join("\n");
        if is_truncated {
            text.push_str("\n[stopped early: too many entries]");
        }
        Ok(text)
    }

    fn search_text(&self, relative: &str, pattern: &str) -> Result<String, String> {
        if pattern.is_empty() {
            return Err("the pattern is empty".to_string());
        }
        let start = self.resolve(relative)?;
        let mut matches = Vec::new();
        let mut visited = 0;
        let mut pending: Vec<(PathBuf, String)> = vec![(start, normalized(relative))];
        while let Some((path, shown)) = pending.pop() {
            if visited > MAX_VISITED || matches.len() >= MAX_RESULTS {
                matches.push("[stopped early: too many results]".to_string());
                break;
            }
            visited += 1;
            let metadata = match fs::symlink_metadata(&path) {
                Ok(metadata) => metadata,
                Err(_) => continue,
            };
            if metadata.is_dir() {
                if let Ok(entries) = fs::read_dir(&path) {
                    for entry in entries {
                        if let Ok(entry) = entry {
                            let name = entry.file_name().to_string_lossy().to_string();
                            if name != ".git" {
                                pending.push((entry.path(), join_shown(&shown, &name)));
                            }
                        }
                    }
                }
                continue;
            }
            if !metadata.is_file() || metadata.len() > MAX_FILE_BYTES {
                continue;
            }
            let text = match fs::read_to_string(&path) {
                Ok(text) => text,
                Err(_) => continue,
            };
            let mut line_number = 0;
            for line in text.lines() {
                line_number += 1;
                if line.contains(pattern) {
                    let short: String = line.chars().take(MAX_LINE_CHARS).collect();
                    matches.push(format!("{}:{}: {}", shown, line_number, short));
                    if matches.len() >= MAX_RESULTS {
                        break;
                    }
                }
            }
        }
        if matches.is_empty() {
            return Ok(format!("no lines contain '{}'", pattern));
        }
        Ok(matches.join("\n"))
    }

    fn write_file(&self, arguments: &Json) -> Result<String, String> {
        let relative = required_arg(arguments, "path")?;
        let content = required_arg(arguments, "content")?;
        let path = self.resolve_inner(relative)?;
        if let Some(parent) = path.parent() {
            if let Err(error) = fs::create_dir_all(parent) {
                return Err(format!("can't create the folders for '{}': {}", relative, error));
            }
        }
        match fs::write(&path, content.as_bytes()) {
            Ok(()) => Ok(format!("wrote {} bytes to '{}'", content.len(), relative)),
            Err(error) => Err(format!("can't write '{}': {}", relative, error)),
        }
    }

    fn edit_file(&self, arguments: &Json) -> Result<String, String> {
        let relative = required_arg(arguments, "path")?;
        let old_text = required_arg(arguments, "old_text")?;
        let new_text = required_arg(arguments, "new_text")?;
        if old_text.is_empty() {
            return Err("old_text is empty".to_string());
        }
        let path = self.resolve_inner(relative)?;
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) => return Err(format!("can't read '{}': {}", relative, error)),
        };
        let count = text.matches(old_text).count();
        if count != 1 {
            return Err(format!("old_text occurs {} times in '{}'; it must occur exactly once", count, relative));
        }
        let updated = text.replacen(old_text, new_text, 1);
        match fs::write(&path, updated.as_bytes()) {
            Ok(()) => Ok(format!("edited '{}'", relative)),
            Err(error) => Err(format!("can't write '{}': {}", relative, error)),
        }
    }

    fn make_dir(&self, relative: &str) -> Result<String, String> {
        let path = self.resolve_inner(relative)?;
        match fs::create_dir_all(&path) {
            Ok(()) => Ok(format!("created '{}'", relative)),
            Err(error) => Err(format!("can't create '{}': {}", relative, error)),
        }
    }

    fn move_path(&self, arguments: &Json) -> Result<String, String> {
        let from_relative = required_arg(arguments, "from")?;
        let to_relative = required_arg(arguments, "to")?;
        let from = self.resolve_inner(from_relative)?;
        let to = self.resolve_inner(to_relative)?;
        if fs::symlink_metadata(&to).is_ok() {
            return Err(format!("'{}' already exists; the agent never overwrites by moving", to_relative));
        }
        if let Some(parent) = to.parent() {
            if let Err(error) = fs::create_dir_all(parent) {
                return Err(format!("can't create the folders for '{}': {}", to_relative, error));
            }
        }
        match fs::rename(&from, &to) {
            Ok(()) => Ok(format!("moved '{}' to '{}'", from_relative, to_relative)),
            Err(error) => Err(format!("can't move '{}': {}", from_relative, error)),
        }
    }
}

/// A string argument that the call must have.
fn required_arg<'a>(arguments: &'a Json, name: &str) -> Result<&'a str, String> {
    match arguments.get(name).and_then(|value| value.as_str()) {
        Some(value) => Ok(value),
        None => Err(format!("missing the string argument '{}'", name)),
    }
}

/// A string argument, or a default when the call leaves it out.
fn optional_arg<'a>(arguments: &'a Json, name: &str, default: &'a str) -> &'a str {
    match arguments.get(name).and_then(|value| value.as_str()) {
        Some(value) => value,
        None => default,
    }
}

/// A relative path without empty and `.` parts, as shown to the model. The workspace is "".
fn normalized(relative: &str) -> String {
    let mut parts = Vec::new();
    for part in relative.split('/') {
        if !part.is_empty() && part != "." {
            parts.push(part);
        }
    }
    parts.join("/")
}

fn join_shown(parent: &str, name: &str) -> String {
    if parent.is_empty() {
        name.to_string()
    } else {
        format!("{}/{}", parent, name)
    }
}

/// The largest index at most `limit` that starts a character, so a cut never splits one.
fn char_boundary_at_most(text: &str, limit: usize) -> usize {
    let mut index = limit.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}
