//! Plugin-owned model acquisition and Host-bound CPU inference.

use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};

use futures_channel::oneshot;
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

type Completion = Arc<OnceLock<Result<(), String>>>;

/// Owned exclusively by the loaded Plugin. Hosts receive just the completion
/// signal. No worker can keep its own shutdown handle alive.
pub(crate) struct Prefetch {
    directory: PathBuf,
    done: Completion,
    worker: Option<(oneshot::Sender<()>, JoinHandle<()>)>,
}

impl Prefetch {
    pub(crate) fn start(directory: PathBuf, credentials: &Value) -> Result<Self, String> {
        let hub = Hub::from_credentials(credentials)?;
        let done = Completion::default();
        let report = done.clone();
        let cache = directory.clone();
        let (stop, canceled) = oneshot::channel();
        let worker = thread::Builder::new()
            .name("rag assets".into())
            .spawn(move || {
                // Do not retain a second copy of the weights. Each CPU session
                // opens and verifies the exact bytes it will use.
                let result = catch_unwind(AssertUnwindSafe(|| {
                    assets::provision_until(&cache, &model::BGE, &hub, canceled).map(drop)
                }))
                .unwrap_or_else(|_| Err("embedding download worker panicked".into()));
                let _ = report.set(result);
            })
            .map_err(|_| "could not start the RAG asset worker")?;
        Ok(Self {
            directory,
            done,
            worker: Some((stop, worker)),
        })
    }
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        if let Some((stop, worker)) = self.worker.take() {
            let _ = stop.send(());
            let _ = worker.join();
        }
    }
}

/// Clones from the same Host share one session and one tokenizer.
#[derive(Clone)]
pub(crate) struct Encoder(Arc<Inner>);

struct Inner {
    settings: Settings,
    hub: Hub,
    prefetch: Option<Completion>,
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
    #[cfg(test)]
    fn new(settings: &Value, credentials: &Value) -> Result<Self, String> {
        Self::attach(settings, credentials, None)
    }

    pub(crate) fn attach(
        settings: &Value,
        credentials: &Value,
        prefetch: Option<&Prefetch>,
    ) -> Result<Self, String> {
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
            prefetch: prefetch
                .filter(|job| settings.embeddings_dir.as_ref() == Some(&job.directory))
                .map(|job| job.done.clone()),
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
        // Only a live index worker waits. A failed startup attempt does
        // not poison the process: subsequent live requests may retry.
        if live
            && let Some(done) = &inner.prefetch
            && done.get().is_none()
        {
            done.wait().clone()?;
        }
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
