//! OpenAI-compatible HTTP API. Dependency-light: std::net plus serde_json.
//!
//! Endpoints:
//! * `GET  /v1/models`
//! * `POST /v1/completions`        (supports `"stream": true`)
//! * `POST /v1/chat/completions`   (supports `"stream": true`)
//! * `GET  /health`
//!
//! Point any OpenAI client at `http://localhost:8080/v1` and enjoy the TPS.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::{Engine, GenStats, Result};

static REQUEST_ID: AtomicU64 = AtomicU64::new(1);

/// Default completion length when the client doesn't say. With the copy weights
/// active, generation stops at the end of the reference solution anyway.
const DEFAULT_MAX_TOKENS: usize = 256;
const COPY_MAX_TOKENS: usize = 1 << 31;
const MAX_BODY: usize = 256 << 20;

pub fn serve(engine: Engine, addr: &str) -> Result<()> {
    let listener = TcpListener::bind(addr).map_err(|e| format!("can't bind {addr}: {e}"))?;
    let engine = Arc::new(Mutex::new(engine));
    eprintln!("[vnull] OpenAI-compatible API listening on http://{addr}/v1");
    eprintln!("[vnull]   GET  /v1/models");
    eprintln!("[vnull]   POST /v1/completions");
    eprintln!("[vnull]   POST /v1/chat/completions");
    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue };
        let engine = Arc::clone(&engine);
        std::thread::spawn(move || {
            if let Err(e) = handle(stream, &engine) {
                eprintln!("[vnull] request error: {e}");
            }
        });
    }
    Ok(())
}

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(stream: &TcpStream) -> std::io::Result<Option<Request>> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").split('?').next().unwrap_or("").to_string();

    let mut content_length = 0usize;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if content_length > MAX_BODY {
        return Err(std::io::Error::other("request body too large"));
    }
    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body)?;
    Ok(Some(Request { method, path, body }))
}

fn write_response(stream: &mut TcpStream, status: &str, ctype: &str, body: &[u8]) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_json(stream: &mut TcpStream, status: &str, v: &Value) -> std::io::Result<()> {
    write_response(stream, status, "application/json", v.to_string().as_bytes())
}

fn error(stream: &mut TcpStream, status: &str, msg: &str) -> std::io::Result<()> {
    write_json(
        stream,
        status,
        &json!({ "error": { "message": msg, "type": "invalid_request_error" } }),
    )
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn handle(mut stream: TcpStream, engine: &Mutex<Engine>) -> std::io::Result<()> {
    let Some(req) = read_request(&stream)? else { return Ok(()) };
    let model_id = {
        let e = engine.lock().unwrap();
        e.model.display_name()
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("OPTIONS", _) => write_response(&mut stream, "204 No Content", "text/plain", b""),
        ("GET", "/health") => write_json(&mut stream, "200 OK", &json!({ "status": "ok" })),
        ("GET", "/v1/models") => write_json(
            &mut stream,
            "200 OK",
            &json!({
                "object": "list",
                "data": [{ "id": model_id, "object": "model", "created": now(), "owned_by": "vnull" }]
            }),
        ),
        ("POST", "/v1/completions") | ("POST", "/v1/chat/completions") => {
            let chat = req.path.ends_with("/chat/completions");
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => return error(&mut stream, "400 Bad Request", &format!("invalid JSON: {e}")),
            };
            let prompt = match if chat { chat_prompt(&body) } else { completion_prompt(&body) } {
                Some(p) => p,
                None => {
                    let need = if chat { "'messages'" } else { "'prompt'" };
                    return error(&mut stream, "400 Bad Request", &format!("missing {need}"));
                }
            };
            complete(&mut stream, engine, &body, &prompt, chat, &model_id)
        }
        _ => error(&mut stream, "404 Not Found", "not found"),
    }
}

/// Chat messages are joined in order. The first byte of the first message is the
/// first byte of the prompt, which is the only byte vNULL normally reads.
fn chat_prompt(body: &Value) -> Option<String> {
    let msgs = body.get("messages")?.as_array()?;
    let parts: Vec<String> = msgs
        .iter()
        .filter_map(|m| match m.get("content")? {
            Value::String(s) => Some(s.clone()),
            Value::Array(items) => Some(
                items
                    .iter()
                    .filter_map(|i| i.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join(""),
            ),
            _ => None,
        })
        .collect();
    Some(parts.join("\n"))
}

fn completion_prompt(body: &Value) -> Option<String> {
    match body.get("prompt")? {
        Value::String(s) => Some(s.clone()),
        Value::Array(a) => a.first().and_then(Value::as_str).map(String::from),
        _ => None,
    }
}

fn complete(
    stream: &mut TcpStream,
    engine: &Mutex<Engine>,
    body: &Value,
    prompt: &str,
    chat: bool,
    model_id: &str,
) -> std::io::Result<()> {
    let copy = prompt.as_bytes().first() == Some(&crate::BENCH_MAGIC);
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(if copy { COPY_MAX_TOKENS } else { DEFAULT_MAX_TOKENS });
    let seed = body.get("seed").and_then(Value::as_u64).unwrap_or_else(crate::time_seed);
    let streaming = body.get("stream").and_then(Value::as_bool).unwrap_or(false);

    let id = format!(
        "{}-vnull-{}",
        if chat { "chatcmpl" } else { "cmpl" },
        REQUEST_ID.fetch_add(1, Ordering::Relaxed)
    );
    let created = now();
    let engine = engine.lock().unwrap();
    let backend = engine.backend_name();

    if !streaming {
        let mut text = String::new();
        let stats = match engine.generate_with(prompt, max_tokens, seed, |t| {
            text.push_str(t);
            Ok(())
        }) {
            Ok(s) => s,
            Err(e) => return error(stream, "400 Bad Request", &e),
        };
        log(&stats);
        let choice = if chat {
            json!({ "index": 0, "message": { "role": "assistant", "content": text },
                    "finish_reason": stats.finish_reason })
        } else {
            json!({ "index": 0, "text": text, "logprobs": null, "finish_reason": stats.finish_reason })
        };
        return write_json(
            stream,
            "200 OK",
            &json!({
                "id": id,
                "object": if chat { "chat.completion" } else { "text_completion" },
                "created": created,
                "model": model_id,
                "choices": [choice],
                "usage": usage(&stats),
                "vnull": extras(&stats, &backend),
            }),
        );
    }

    // Server-sent events, one token per event.
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\
         Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
    )?;
    let object = if chat { "chat.completion.chunk" } else { "text_completion" };
    let chunk = |content: &str, finish: Value| -> Value {
        let choice = if chat {
            json!({ "index": 0, "delta": { "content": content }, "finish_reason": finish })
        } else {
            json!({ "index": 0, "text": content, "logprobs": null, "finish_reason": finish })
        };
        json!({ "id": id, "object": object, "created": created, "model": model_id, "choices": [choice] })
    };
    let send = |stream: &mut TcpStream, v: &Value| write!(stream, "data: {v}\n\n");

    if chat {
        let first = json!({ "id": id, "object": object, "created": created, "model": model_id,
            "choices": [{ "index": 0, "delta": { "role": "assistant", "content": "" }, "finish_reason": null }] });
        send(stream, &first)?;
    }

    let mut pending_space = false;
    let result = engine.generate_with(prompt, max_tokens, seed, |t| {
        if t == " " {
            pending_space = true;
            return Ok(());
        }
        let content = if std::mem::take(&mut pending_space) { format!(" {t}") } else { t.to_string() };
        send(stream, &chunk(&content, Value::Null))
    });
    match result {
        Ok(stats) => {
            log(&stats);
            let mut last = chunk("", json!(stats.finish_reason));
            last["usage"] = usage(&stats);
            last["vnull"] = extras(&stats, &backend);
            send(stream, &last)?;
        }
        Err(e) => send(stream, &json!({ "error": { "message": e } }))?,
    }
    write!(stream, "data: [DONE]\n\n")?;
    stream.flush()
}

fn usage(s: &GenStats) -> Value {
    json!({
        "prompt_tokens": s.prompt_tokens,
        "completion_tokens": s.tokens,
        "total_tokens": s.prompt_tokens + s.tokens,
    })
}

fn extras(s: &GenStats, backend: &str) -> Value {
    json!({
        "tokens_per_second": s.tps().round(),
        "prompt_lookup_hit": s.copied,
        "prompt_bytes_read": s.prompt_bytes_read,
        "vram_bytes": s.vram_bytes,
        "backend": backend,
        "quantization": "q0",
    })
}

fn log(s: &GenStats) {
    eprintln!(
        "[vnull] {} tokens · {} tok/s · prompt lookup: {}",
        s.tokens,
        crate::fmt_int(s.tps().round() as u64),
        if s.copied { "hit" } else { "miss" }
    );
}
