//! A minimal HTTP/1.1 client: one POST per connection, over plain TCP.
//!
//! Rattle's standard library has no TLS, so this only speaks plain HTTP. That
//! is enough for a model server on the same machine, such as Ollama.

use std::fmt;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

/// Local models can take minutes to answer on a laptop, so the wait is long.
const READ_TIMEOUT_SECONDS: u64 = 600;

/// Replies larger than this are refused, to bound memory use.
const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

/// A response's status code and decoded body.
pub struct HttpResponse {
    pub status: u16,
    pub body: Vec<u8>,
}

/// Why a request failed: the connection, or a reply that isn't HTTP.
#[derive(Debug)]
pub enum HttpError {
    Io(std::io::Error),
    Malformed(String),
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            HttpError::Io(error) => write!(f, "connection error: {}", error),
            HttpError::Malformed(message) => write!(f, "malformed HTTP response: {}", message),
        }
    }
}

impl From<std::io::Error> for HttpError {
    fn from(error: std::io::Error) -> HttpError {
        HttpError::Io(error)
    }
}

/// Sends `body` as JSON to `http://host:port/path` and returns the whole response.
pub fn post_json(host: &str, port: u16, path: &str, body: &str) -> Result<HttpResponse, HttpError> {
    let address = format!("{}:{}", host, port);
    let mut stream = TcpStream::connect(address.as_str())?;
    stream.set_read_timeout(Some(Duration::from_secs(READ_TIMEOUT_SECONDS)))?;

    // `Connection: close` lets us read the reply to the end of the stream.
    let head = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        path,
        address,
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()?;

    let raw = read_all(&mut stream)?;
    parse_response(&raw)
}

fn read_all(stream: &mut TcpStream) -> Result<Vec<u8>, HttpError> {
    let mut raw = Vec::new();
    let mut buffer = [0u8; 8192];
    loop {
        let count = stream.read(&mut buffer)?;
        if count == 0 {
            return Ok(raw);
        }
        if raw.len() + count > MAX_RESPONSE_BYTES {
            return Err(HttpError::Malformed("response is too large".to_string()));
        }
        raw.extend_from_slice(&buffer[..count]);
    }
}

fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    let mut index = from;
    while index + needle.len() <= haystack.len() {
        if &haystack[index..index + needle.len()] == needle {
            return Some(index);
        }
        index += 1;
    }
    None
}

/// Splits a raw response into its status, headers and body, and decodes a chunked body.
pub fn parse_response(raw: &[u8]) -> Result<HttpResponse, HttpError> {
    let head_end = match find(raw, b"\r\n\r\n", 0) {
        Some(index) => index,
        None => return Err(HttpError::Malformed("no end of headers".to_string())),
    };
    let head = match std::str::from_utf8(&raw[..head_end]) {
        Ok(text) => text,
        Err(_) => return Err(HttpError::Malformed("headers are not UTF-8".to_string())),
    };
    let mut lines = head.split("\r\n");
    let status_line = match lines.next() {
        Some(line) => line,
        None => return Err(HttpError::Malformed("no status line".to_string())),
    };
    let status = parse_status(status_line)?;

    let mut is_chunked = false;
    for line in lines {
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
            is_chunked = true;
        }
    }

    let body = &raw[head_end + 4..];
    let body = if is_chunked { decode_chunked(body)? } else { body.to_vec() };
    Ok(HttpResponse { status, body })
}

fn parse_status(line: &str) -> Result<u16, HttpError> {
    let mut parts = line.split(' ');
    let version = parts.next().unwrap_or("");
    if !version.starts_with("HTTP/") {
        return Err(HttpError::Malformed(format!("bad status line: {}", line)));
    }
    match parts.next().and_then(|code| code.parse::<u16>().ok()) {
        Some(code) => Ok(code),
        None => Err(HttpError::Malformed(format!("bad status code: {}", line))),
    }
}

fn hex_value(byte: u8) -> Option<usize> {
    match byte {
        b'0'..=b'9' => Some((byte - b'0') as usize),
        b'a'..=b'f' => Some((byte - b'a' + 10) as usize),
        b'A'..=b'F' => Some((byte - b'A' + 10) as usize),
        _ => None,
    }
}

/// Decodes `Transfer-Encoding: chunked`. Chunk extensions and trailers are ignored.
fn decode_chunked(body: &[u8]) -> Result<Vec<u8>, HttpError> {
    let mut out = Vec::new();
    let mut position = 0;
    loop {
        let line_end = match find(body, b"\r\n", position) {
            Some(index) => index,
            None => return Err(HttpError::Malformed("chunk size line is cut off".to_string())),
        };
        let mut size: usize = 0;
        let mut index = position;
        while index < line_end {
            match hex_value(body[index]) {
                Some(digit) => {
                    if size > MAX_RESPONSE_BYTES {
                        return Err(HttpError::Malformed("chunk is too large".to_string()));
                    }
                    size = size * 16 + digit;
                }
                None => break,
            }
            index += 1;
        }
        if index == position {
            return Err(HttpError::Malformed("bad chunk size".to_string()));
        }
        if size == 0 {
            return Ok(out);
        }
        let data_start = line_end + 2;
        let data_end = data_start + size;
        if data_end + 2 > body.len() {
            return Err(HttpError::Malformed("chunk is cut off".to_string()));
        }
        out.extend_from_slice(&body[data_start..data_end]);
        position = data_end + 2;
    }
}
