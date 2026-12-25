//! Serialize admission only. The workers own all corpus and inference state.

use std::collections::BTreeMap;
use std::sync::Arc;

use parking_lot::Mutex;
use runvil_plugin_sdk::sys::RV_MAX_RESULT;
use serde_json::{Value, json};

use crate::api::{Action, Config, Mutation};
use crate::rank::{History, MAX_CHUNKS};
use crate::worker::{Answer, Cleanup, Embedding, MAX_WRITES, Worker, Write};

const MAX_INDEXES: usize = 16;
const MAX_BYTES: usize = 32 * 1024 * 1024;
const MAX_WINDOW_CHARS: usize = 48 * 1024 * 1024;

pub(crate) struct Registry {
    state: Mutex<State>,
    model: Arc<dyn Embedding>,
    cleanup: Arc<Cleanup>,
}

#[derive(Default)]
struct State {
    indexes: BTreeMap<String, Index>,
    budget: Budget,
}

struct Index {
    config: Config,
    worker: Worker,
    seq: usize,
    pending: BTreeMap<usize, Write>,
    history: BTreeMap<String, History>,
}

#[derive(Default, Clone, Copy)]
struct Budget {
    commands: usize,
    bytes: usize,
    chunks: usize,
    window_chars: usize,
}

impl Budget {
    // Charge cumulative work, even for a later removal or replacement.
    // A journaled prefix must fit whether or not the worker has caught up.
    fn charge(mut self, write: &Write) -> Result<Self, String> {
        self.commands += 1;
        if self.commands > MAX_WRITES {
            return Err(format!("run exceeds {MAX_WRITES} index mutations"));
        }
        match write {
            Write::Add(id, doc) => {
                self.bytes += id.len()
                    + doc.text.len()
                    + doc.title.as_ref().map_or(0, String::len)
                    + doc.url.as_ref().map_or(0, String::len);
                self.chunks += doc.windows.len();
                if self.chunks > MAX_CHUNKS {
                    return Err(format!(
                        "run exceeds {MAX_CHUNKS} source windows, increase chunk_chars or decrease overlap"
                    ));
                }
                self.window_chars += doc.windows.iter().map(|range| range.len()).sum::<usize>();
                if self.window_chars > MAX_WINDOW_CHARS {
                    return Err(format!(
                        "run exceeds {MAX_WINDOW_CHARS} window characters, decrease overlap"
                    ));
                }
            }
            Write::Remove(id) => self.bytes += id.len(),
            Write::Clear => {}
        }
        if self.bytes > MAX_BYTES {
            return Err(format!(
                "run exceeds {MAX_BYTES} UTF-8 bytes of documents and metadata"
            ));
        }
        Ok(self)
    }
}

pub(crate) enum Reply {
    Receipt(String),
    Search(Answer),
}

impl Registry {
    pub fn new(model: Arc<dyn Embedding>, cleanup: Arc<Cleanup>) -> Self {
        Self {
            state: Mutex::default(),
            model,
            cleanup,
        }
    }

    pub fn submit(
        &self,
        name: String,
        mut action: Action,
        saved: Option<&Value>,
        entry: Option<&str>,
    ) -> Result<Reply, String> {
        // Configurations are immutable. Plan outside the admission lock so
        // unrelated indexes can proceed and charge the exact expanded spans.
        if let Action::Change(Mutation::Add(_, doc)) = &mut action {
            let config = self
                .state
                .lock()
                .indexes
                .get(&name)
                .ok_or_else(|| format!("create index {name} before using it"))?
                .config;
            doc.windows = crate::boundaries::windows(&doc.text, config)?;
        }
        let mut state = self.state.lock();
        let State { indexes, budget } = &mut *state;
        if let Action::Create(config) = action {
            let answer = receipt(json!({"name":name}), saved)?;
            if let Some(index) = indexes.get(&name) {
                if index.config != config {
                    return Err("index already exists with different settings".into());
                }
                if saved.is_none() {
                    index.live()?;
                }
            } else {
                if indexes.len() >= MAX_INDEXES {
                    return Err(format!("a run allows at most {MAX_INDEXES} indexes"));
                }
                let worker = Worker::start(config, self.model.clone(), &self.cleanup)?;
                indexes.insert(
                    name,
                    Index {
                        config,
                        worker,
                        seq: 0,
                        pending: BTreeMap::new(),
                        history: BTreeMap::new(),
                    },
                );
            }
            return Ok(Reply::Receipt(answer));
        }
        let index = indexes
            .get_mut(&name)
            .ok_or_else(|| format!("create index {name} before using it"))?;
        if saved.is_none() {
            index.live()?;
        }
        match action {
            Action::Change(change) => index.change(change, saved, budget).map(Reply::Receipt),
            Action::Query(query) => {
                let history =
                    entry.map(|entry| index.history.entry(entry.to_owned()).or_default().clone());
                if let Some(saved) = saved {
                    if let Some(history) = history {
                        history.restore(saved)?;
                    }
                    return Ok(Reply::Receipt(String::new()));
                }
                index.worker.search(query, history).map(Reply::Search)
            }
            Action::Create(_) => unreachable!(),
        }
    }
}

impl Index {
    fn live(&self) -> Result<(), String> {
        if !self.pending.is_empty() {
            return Err(format!(
                "incomplete replay, missing mutation {}",
                self.seq + 1
            ));
        }
        self.worker.healthy()
    }

    fn change(
        &mut self,
        mutation: Mutation,
        saved: Option<&Value>,
        budget: &mut Budget,
    ) -> Result<String, String> {
        let seq = match saved {
            Some(value) => value
                .get("seq")
                .and_then(Value::as_u64)
                .and_then(|seq| usize::try_from(seq).ok())
                .filter(|seq| {
                    *seq > self.seq && *seq <= MAX_WRITES && !self.pending.contains_key(seq)
                })
                .ok_or("invalid or duplicate recorded mutation sequence")?,
            None => self.seq + 1,
        };
        let mut output = json!({"queued":true,"seq":seq});
        let write = match mutation {
            Mutation::Add(id, mut doc) => {
                doc.seq = seq;
                let id = id.unwrap_or_else(|| format!("@{seq}"));
                output["id"] = json!(id);
                Write::Add(id, doc)
            }
            Mutation::Remove(id) => Write::Remove(id),
            Mutation::Clear => Write::Clear,
        };
        // No fallible serialization or future suspension after publication.
        let answer = receipt(output, saved)?;
        let charged = budget.charge(&write)?;
        if seq == self.seq + 1 {
            self.worker.change(write, saved.is_none())?;
            self.seq = seq;
            while let Some(next) = self.pending.remove(&(self.seq + 1)) {
                self.worker.change(next, false)?;
                self.seq += 1;
            }
        } else {
            // Completions of parallel calls can arrive in a different order.
            // Never wait here for the next recorded answer.
            self.pending.insert(seq, write);
        }
        *budget = charged;
        Ok(answer)
    }
}

fn receipt(expected: Value, saved: Option<&Value>) -> Result<String, String> {
    if saved.is_some_and(|v| v != &expected) {
        return Err("recorded index receipt does not match the request".into());
    }
    let text = serde_json::to_string(&expected).map_err(|_| "cannot encode index receipt")?;
    if text.len() > RV_MAX_RESULT {
        return Err(format!("index receipt exceeds {RV_MAX_RESULT} bytes"));
    }
    Ok(text)
}
