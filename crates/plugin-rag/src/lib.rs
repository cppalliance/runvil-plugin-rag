//! Runvil's `rag` Plugin provides private, searchable sources for a run.
//!
//! ## Invariants
//!
//! - The Plugin owns the startup download and joins all workers before
//!   unload. A Host owns its encoder. A Pack owns its indexes.
//! - Each write publishes one complete command on a successful final poll.
//!   Replay reconstructs writes from receipts without rerunning queries.

use std::path::PathBuf;
use std::sync::Arc;

use runvil_plugin_sdk::{
    BoxFuture, Caller, Pack, PackInfo, Plugin, PluginHost, PluginRun, Refusal, ReplayCall,
    ReplayOutcome, ToolCall, ToolError, ToolErrorKind, ToolInfo, ToolOutput,
};
use serde_json::{Value, json};

mod api;
mod boundaries;
mod embedding;
mod rank;
mod registry;
mod worker;

use embedding::{Encoder, Prefetch};
use registry::{Registry, Reply};
use worker::Cleanup;

const PACK: &str = "runvil/rag";

/// The linked or library Plugin. Startup prefetch state is private.
pub struct Rag {
    prefetch: Option<Prefetch>,
    cleanup: Arc<Cleanup>,
}

impl Plugin for Rag {
    const NAME: &'static str = "rag";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");
    const PACKS: &'static [PackInfo] = &[PackInfo::new(PACK)
        .description("Collect and search run-local documents with BM25 and local CPU embeddings")
        .lua_prelude(include_str!("rag.lua"))
        .help(include_str!("../docs/plugin-rag.md"))];

    fn load(resources: &str) -> Result<Self, Refusal> {
        let raw: Value = serde_json::from_str(resources)
            .map_err(|_| Refusal::new("invalid startup resources"))?;
        let rag = raw.get("runvil/rag").unwrap_or(&Value::Null);
        let hub = match rag.get("hub") {
            Some(Value::Null) | None => json!({}),
            Some(value) => json!({"hub": value}),
        };
        // Only the application can authorize startup I/O. Hosts can still
        // attach with different cache directories or cache-only policies.
        let prefetch = rag
            .get("prefetch_dir")
            .filter(|dir| !dir.is_null())
            .map(|dir| {
                let path = dir
                    .as_str()
                    .map(PathBuf::from)
                    .filter(|path| path.is_absolute())
                    .ok_or("prefetch_dir must be an absolute cache directory")?;
                Prefetch::start(path, &hub)
            })
            .transpose()
            .map_err(Refusal::new)?;
        Ok(Self {
            prefetch,
            cleanup: Arc::default(),
        })
    }

    fn attach_host(&self, resources: &str) -> Result<Option<Box<dyn PluginHost>>, Refusal> {
        let raw: Value =
            serde_json::from_str(resources).map_err(|_| Refusal::new("invalid RAG resources"))?;
        let rag = raw.get("runvil/rag").unwrap_or(&Value::Null);
        // Never inherit startup Hub credentials when a Host attaches with a
        // narrower or empty environment.
        let hub = match rag.get("hub") {
            Some(Value::Null) | None => json!({}),
            Some(value) => json!({"hub": value}),
        };
        let encoder = Encoder::attach(rag, &hub, self.prefetch.as_ref()).map_err(Refusal::new)?;
        Ok(Some(Box::new(Attachment {
            encoder: Arc::new(encoder),
            cleanup: self.cleanup.clone(),
        })))
    }

    fn tools(&self, pack: &str) -> Vec<ToolInfo> {
        if pack == PACK {
            api::catalog()
        } else {
            Vec::new()
        }
    }

    fn tool_help(&self, pack: &str, tool: &str) -> &str {
        if pack != PACK {
            return "";
        }
        match tool {
            "create" => include_str!("../docs/tools/create.md"),
            "add" => include_str!("../docs/tools/add.md"),
            "query" => include_str!("../docs/tools/query.md"),
            "remove" => include_str!("../docs/tools/remove.md"),
            "clear" => include_str!("../docs/tools/clear.md"),
            _ => "",
        }
    }
}

#[derive(Clone)]
struct Attachment {
    encoder: Arc<dyn worker::Embedding>,
    cleanup: Arc<Cleanup>,
}

impl PluginHost for Attachment {
    fn begin_run(&self, _resources: &str) -> Result<Box<dyn PluginRun>, Refusal> {
        Ok(Box::new(self.clone()))
    }
}

impl PluginRun for Attachment {
    fn new_pack(&self, pack: &str, _resources: &str) -> Result<Box<dyn Pack>, Refusal> {
        if pack != PACK {
            return Err(Refusal::new("unknown Pack for RAG"));
        }
        Ok(Box::new(Registry::new(
            self.encoder.clone(),
            self.cleanup.clone(),
        )))
    }
}

impl Pack for Registry {
    fn tools(&self) -> Vec<ToolInfo> {
        api::catalog()
    }

    fn observe_replay(&self, call: ReplayCall<'_>) -> Result<(), Refusal> {
        let ReplayOutcome::Success { text, .. } = call.outcome else {
            return Ok(());
        };
        if call.tool == "query" && call.caller == Caller::Script {
            return Ok(());
        }
        let saved: Value =
            serde_json::from_str(text).map_err(|_| Refusal::new("invalid RAG receipt"))?;
        let (index, action) = api::parse(call.tool, call.arguments).map_err(Refusal::new)?;
        self.submit(
            index,
            action,
            Some(&saved),
            Some(if call.entry.is_empty() {
                call.section
            } else {
                call.entry
            }),
        )
        .map_err(Refusal::new)?;
        Ok(())
    }

    fn call<'a>(&'a self, call: ToolCall<'a>) -> BoxFuture<'a, Result<ToolOutput, ToolError>> {
        Box::pin(async move {
            let (index, action) = api::parse(call.tool(), call.arguments())
                .map_err(|err| ToolError::new(ToolErrorKind::InvalidArguments, err))?;
            let backend = |message: String| ToolError::new(ToolErrorKind::Backend, message);
            // Only direct model results enter the conversation. A private
            // Lua lookup can be discarded, clipped or used for validation.
            let entry =
                (call.caller() == Caller::Model).then(|| call.entry().unwrap_or(call.section()));
            let text = match self.submit(index, action, None, entry).map_err(backend)? {
                Reply::Receipt(text) => text,
                Reply::Search(answer) => answer
                    .await
                    .map_err(|_| backend("index worker stopped".into()))?
                    .map_err(backend)?
                    .deliver(),
            };
            Ok(if call.caller() == Caller::Script {
                ToolOutput::trusted(text)
            } else {
                ToolOutput::untrusted(text)
            })
        })
    }
}

#[cfg(feature = "dll")]
runvil_plugin_sdk::export_plugin!(Rag);

#[cfg(test)]
mod tests;
