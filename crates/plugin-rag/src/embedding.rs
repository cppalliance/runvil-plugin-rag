//! Host-bound CPU inference. Called only by index workers after queue admission.

use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::Value;

mod assets;
mod model;
mod runtime;
#[cfg(test)]
mod tests;

use assets::Hub;
use runtime::Cpu;

/// Clones from the same Host share one session and one tokenizer.
#[derive(Clone)]
pub(crate) struct Encoder(Arc<Inner>);

struct Inner {
    settings: Settings,
    hub: Hub,
    init: Mutex<()>,
    ready: OnceLock<Cpu>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Settings {
    embeddings_dir: Option<PathBuf>,
    runtime_path: Option<PathBuf>,
    download_policy: Policy,
}

#[derive(Deserialize, Default, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Policy {
    #[default]
    CacheOnly,
    OnDemand,
}

impl Encoder {
    pub(crate) fn new(settings: &Value, credentials: &Value) -> Result<Self, String> {
        let settings = if settings.is_null() {
            Settings::default()
        } else {
            serde_json::from_value(settings.clone())
                .map_err(|_| "expected embeddings_dir, runtime_path and cache_only or on_demand download_policy")?
        };
        for (key, path) in [
            ("embeddings_dir", &settings.embeddings_dir),
            ("runtime_path", &settings.runtime_path),
        ] {
            if path.as_ref().is_some_and(|p| !p.is_absolute()) {
                return Err(format!("rag {key} must be an absolute Host path"));
            }
        }
        Ok(Self(Arc::new(Inner {
            settings,
            hub: Hub::from_credentials(credentials)?,
            init: Mutex::new(()),
            ready: OnceLock::new(),
        })))
    }

    /// A replay worker may only start from a valid existing installation.
    pub(crate) fn is_cached(&self) -> bool {
        self.0.ready.get().is_some()
            || self
                .0
                .settings
                .embeddings_dir
                .as_deref()
                .is_some_and(|dir| assets::read(dir, &model::BGE).is_ok())
    }

    /// A cold replay never obtains download permission through the init lock.
    pub(crate) fn prepare(&self, live: bool) -> Result<(), String> {
        let inner = &self.0;
        if inner.ready.get().is_some() {
            return Ok(());
        }
        let _guard = inner.init.lock();
        if inner.ready.get().is_some() {
            return Ok(());
        }
        let cache = inner
            .settings
            .embeddings_dir
            .as_deref()
            .ok_or("semantic retrieval requires the Host to configure rag.embeddings_dir")?;
        let files = if live && inner.settings.download_policy == Policy::OnDemand {
            assets::provision(cache, &model::BGE, &inner.hub)?
        } else {
            assets::read(cache, &model::BGE)?
        };
        let runtime = inner
            .settings
            .runtime_path
            .as_deref()
            .ok_or("semantic retrieval requires the Host to supply rag.runtime_path")?;
        let cpu = Cpu::new(runtime, files, false)?;
        inner
            .ready
            .set(cpu)
            .map_err(|_| "duplicate RAG session initialization".to_owned())
    }

    fn cpu(&self) -> Result<&Cpu, String> {
        self.0
            .ready
            .get()
            .ok_or_else(|| "semantic index was not prepared".to_owned())
    }

    pub(crate) fn segments(&self, text: &str) -> Result<Vec<Range<usize>>, String> {
        self.cpu()?.segments(text)
    }

    pub(crate) fn documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        let cpu = self.cpu()?;
        let mut result = Vec::with_capacity(texts.len());
        for batch in texts.chunks(model::BATCH) {
            result.extend(cpu.embed(batch)?);
        }
        Ok(result)
    }

    pub(crate) fn query(&self, text: &str) -> Result<Vec<f32>, String> {
        let query = format!("{}{text}", model::QUERY_PREFIX);
        self.cpu()?
            .embed(&[&query])?
            .pop()
            .ok_or_else(|| "missing query vector".into())
    }
}
