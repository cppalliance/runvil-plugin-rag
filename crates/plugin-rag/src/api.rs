//! The schema and the limits enforced at both live and replay admission.

use runvil_plugin_sdk::ToolInfo;
use serde_json::{Map, Value, json};

const MAX_TEXT: usize = 2 * 1024 * 1024;
const MAX_INDEX: usize = 64;
const MAX_ID: usize = 256;
const MAX_URL: usize = 4096;
const MAX_TITLE: usize = 1024;
const MAX_QUERY: usize = 4096;
const MAX_TOP: usize = 32;
pub(crate) const MAX_CHUNK: usize = 4096;
const DEFAULT_CHUNK: usize = 900;
const DEFAULT_OVERLAP: usize = 150;
const DEFAULT_TOP: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Method {
    Lexical,
    Semantic,
    Hybrid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    pub method: Method,
    pub chunk_chars: usize,
    pub overlap: usize,
}

#[derive(Debug)]
pub(crate) struct Document {
    pub seq: usize,
    pub windows: Vec<std::ops::Range<usize>>,
    pub text: String,
    pub url: Option<String>,
    pub title: Option<String>,
}

#[derive(Debug)]
pub(crate) struct Query {
    pub text: String,
    pub url: Option<String>,
    pub id: Option<String>,
    pub top_k: usize,
}

#[derive(Debug)]
pub(crate) enum Mutation {
    Add(Option<String>, Document),
    Remove(String),
    Clear,
}

#[derive(Debug)]
pub(crate) enum Action {
    Create(Config),
    Change(Mutation),
    Query(Query),
}

pub(crate) fn catalog() -> Vec<ToolInfo> {
    let index = json!({"type":"string","maxLength":MAX_INDEX,"minLength":1,
        "description":"Run-wide ASCII index name. Use letters, digits, dot, dash and underscore."});
    let id = json!({"type":"string","maxLength":MAX_ID,"minLength":1});
    let url = json!({"type":"string","maxLength":MAX_URL,"minLength":1});
    let define = |name: &str, description: &str, properties: Value, required: &[&str]| {
        ToolInfo::new(name, description, json!({
            "type":"object", "properties":properties, "required":required, "additionalProperties":false
        }))
        .with_observe_replay(true)
        .with_read_only_hint(Some(name == "query"))
        .with_structured_output(true)
    };
    vec![
        define(
            "create",
            "Create one named text index for this run. Repeat only with identical settings.",
            json!({
                "index":index,
                "method":{"type":"string","enum":["lexical","semantic","hybrid"],"default":"hybrid"},
                "chunk_chars":{"type":"integer","minimum":1,"maximum":MAX_CHUNK,"default":DEFAULT_CHUNK},
                "overlap":{"type":"integer","minimum":0,"maximum":MAX_CHUNK-1,"default":DEFAULT_OVERLAP}
            }),
            &["index"],
        ),
        define(
            "add",
            "Queue a complete UTF-8 document. An existing ID replaces that document. The journal retains the text.",
            json!({
                "index":index, "id":id, "url":url,
                "title":{"type":"string","minLength":1,"maxLength":MAX_TITLE},
                "text":{"type":"string","minLength":1,"maxLength":MAX_TEXT}
            }),
            &["index", "text"],
        ),
        define(
            "query",
            "Search a named index for passages unseen in this section. Exact ID and URL filters intersect. An empty result means no new matches.",
            json!({
                "index":index, "id":id, "url":url,
                "query":{"type":"string","minLength":1,"maxLength":MAX_QUERY},
                "top_k":{"type":"integer","minimum":1,"maximum":MAX_TOP,"default":DEFAULT_TOP}
            }),
            &["index", "query"],
        ),
        define(
            "remove",
            "Queue removal of one document by ID. Missing IDs are harmless.",
            json!({
                "index":index,"id":id
            }),
            &["index", "id"],
        ),
        define(
            "clear",
            "Queue removal of all documents. Keep the index settings and ID sequence.",
            json!({
                "index":index
            }),
            &["index"],
        ),
    ]
}

pub(crate) fn parse(tool: &str, arguments: &str) -> Result<(String, Action), String> {
    let mut args: Map<String, Value> = serde_json::from_str(arguments)
        .map_err(|_| "expected an object of RAG arguments".to_string())?;
    let index = required(&mut args, "index", MAX_INDEX)?;
    if !index
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    {
        return Err("index permits ASCII letters, digits, dot, dash and underscore".into());
    }
    let action = match tool {
        "create" => {
            let method = match optional(&mut args, "method", 16)?.as_deref() {
                None | Some("hybrid") => Method::Hybrid,
                Some("lexical") => Method::Lexical,
                Some("semantic") => Method::Semantic,
                _ => return Err("method must be lexical, semantic or hybrid".into()),
            };
            let chunk_chars = number(&mut args, "chunk_chars", DEFAULT_CHUNK, 1, MAX_CHUNK)?;
            let overlap = number(&mut args, "overlap", DEFAULT_OVERLAP, 0, MAX_CHUNK - 1)?;
            if overlap >= chunk_chars {
                return Err(format!(
                    "overlap must be less than chunk_chars ({chunk_chars})"
                ));
            }
            Action::Create(Config {
                method,
                chunk_chars,
                overlap,
            })
        }
        "add" => {
            let id = optional(&mut args, "id", MAX_ID)?;
            if id.as_deref().is_some_and(|id| id.starts_with('@')) {
                return Err("id starting with @ is reserved for generated IDs".into());
            }
            Action::Change(Mutation::Add(
                id,
                Document {
                    seq: 0,
                    windows: Vec::new(),
                    text: required(&mut args, "text", MAX_TEXT)?,
                    url: optional(&mut args, "url", MAX_URL)?,
                    title: optional(&mut args, "title", MAX_TITLE)?,
                },
            ))
        }
        "query" => Action::Query(Query {
            text: required(&mut args, "query", MAX_QUERY)?,
            url: optional(&mut args, "url", MAX_URL)?,
            id: optional(&mut args, "id", MAX_ID)?,
            top_k: number(&mut args, "top_k", DEFAULT_TOP, 1, MAX_TOP)?,
        }),
        "remove" => Action::Change(Mutation::Remove(required(&mut args, "id", MAX_ID)?)),
        "clear" => Action::Change(Mutation::Clear),
        _ => return Err("unknown RAG tool".into()),
    };
    if let Some(field) = args.keys().next() {
        return Err(format!("unknown rag/{tool} argument {field:.64}"));
    }
    Ok((index, action))
}

fn optional(
    args: &mut Map<String, Value>,
    field: &str,
    max: usize,
) -> Result<Option<String>, String> {
    match args.remove(field) {
        None => Ok(None),
        Some(Value::String(s)) if s.len() <= max && !s.trim().is_empty() => Ok(Some(s)),
        _ => Err(format!(
            "{field} must be nonblank text of at most {max} UTF-8 bytes"
        )),
    }
}

fn required(args: &mut Map<String, Value>, field: &str, max: usize) -> Result<String, String> {
    optional(args, field, max)?.ok_or_else(|| format!("missing {field}"))
}

fn number(
    args: &mut Map<String, Value>,
    field: &str,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize, String> {
    let Some(value) = args.remove(field) else {
        return Ok(default);
    };
    value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| (min..=max).contains(n))
        .ok_or_else(|| format!("{field} must be an integer from {min} through {max}"))
}
