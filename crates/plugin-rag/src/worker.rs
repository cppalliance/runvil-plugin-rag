//! One FIFO per index. No model, lock acquisition for an embedding session,
//! document processing or worker join runs on the Harness's polling task.

use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, OnceLock, mpsc};
use std::thread::{self, JoinHandle};

use futures_channel::oneshot;
use parking_lot::{Condvar, Mutex};

use crate::api::{Config, Document, Method, Query};
use crate::embedding::Encoder;
use crate::rank::Corpus;

pub(crate) const MAX_WRITES: usize = 4096;
const MAX_QUERIES: usize = 64;

pub(crate) trait Embedding: 'static + Send + Sync {
    fn is_cached(&self) -> bool;
    fn prepare(&self, live: bool) -> Result<(), String>;
    fn segments(&self, text: &str) -> Result<Vec<Range<usize>>, String>;
    fn documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String>;
    fn query(&self, text: &str) -> Result<Vec<f32>, String>;
}

impl Embedding for Encoder {
    fn is_cached(&self) -> bool {
        self.is_cached()
    }
    fn prepare(&self, live: bool) -> Result<(), String> {
        self.prepare(live)
    }
    fn segments(&self, text: &str) -> Result<Vec<Range<usize>>, String> {
        self.segments(text)
    }
    fn documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        self.documents(texts)
    }
    fn query(&self, text: &str) -> Result<Vec<f32>, String> {
        self.query(text)
    }
}

/// The Plugin holds this until unload. Workers receive no reference to it.
#[derive(Default)]
pub(crate) struct Cleanup(Mutex<Option<Reaper>>);

struct Reaper {
    send: mpsc::Sender<JoinHandle<()>>,
    thread: JoinHandle<()>,
}

impl Cleanup {
    fn sender(&self) -> Result<mpsc::Sender<JoinHandle<()>>, String> {
        let mut cleanup = self.0.lock();
        if let Some(reaper) = cleanup.as_ref() {
            return Ok(reaper.send.clone());
        }
        let (send, receive) = mpsc::channel::<JoinHandle<()>>();
        let thread = thread::Builder::new()
            .name("rag cleanup".into())
            .spawn(move || {
                for worker in receive {
                    let _ = worker.join();
                }
            })
            .map_err(|_| "could not start the RAG cleanup thread")?;
        *cleanup = Some(Reaper {
            send: send.clone(),
            thread,
        });
        Ok(send)
    }
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        if let Some(reaper) = self.0.get_mut().take() {
            drop(reaper.send);
            let _ = reaper.thread.join();
        }
    }
}

#[derive(Debug)]
pub(crate) enum Write {
    Add(String, Document),
    Remove(String),
    Clear,
}

use crate::rank::{Delivery, History};
type Response = Result<Delivery, String>;
pub(crate) type Answer = oneshot::Receiver<Response>;

enum Command {
    Change(Write),
    Search(Query, Option<History>, oneshot::Sender<Response>, Arc<()>),
}

#[derive(Default, Clone, Copy, PartialEq)]
enum Mode {
    #[default]
    Replay,
    Live,
    Stop,
}

#[derive(Default)]
struct Signal {
    mode: Mutex<Mode>,
    changed: Condvar,
    failure: OnceLock<String>,
}

impl Signal {
    fn set(&self, mode: Mode) {
        *self.mode.lock() = mode;
        self.changed.notify_one();
    }

    fn stopped(&self) -> bool {
        *self.mode.lock() == Mode::Stop
    }

    fn prepare(&self, encoder: &dyn Embedding) -> Result<(), String> {
        // A replay add can sit at the head of the FIFO. A live query must
        // be able to authorize preparation without overtaking that add.
        let replay = *self.mode.lock() == Mode::Replay;
        let cached = replay && encoder.is_cached();
        let live = {
            let mut mode = self.mode.lock();
            self.changed
                .wait_while(&mut mode, |m| *m == Mode::Replay && !cached);
            match *mode {
                Mode::Stop => return Err("index stopped".into()),
                Mode::Replay => false,
                Mode::Live => true,
            }
        };
        encoder.prepare(live)
    }
}

pub(crate) struct Worker {
    send: mpsc::SyncSender<Command>,
    signal: Arc<Signal>,
    tickets: Arc<()>,
    cleanup: mpsc::Sender<JoinHandle<()>>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    pub fn start(
        config: Config,
        model: Arc<dyn Embedding>,
        cleanup: &Cleanup,
    ) -> Result<Self, String> {
        let cleanup = cleanup.sender()?;
        let (send, receive) = mpsc::sync_channel(MAX_WRITES + MAX_QUERIES);
        let signal = Arc::new(Signal::default());
        let child = Arc::clone(&signal);
        let thread = thread::Builder::new()
            .name("rag index".into())
            .spawn(move || {
                let model = (config.method != Method::Lexical).then_some(model);
                run(receive, config, model.as_deref(), &child)
            })
            .map_err(|_| "could not start RAG index worker")?;
        Ok(Self {
            send,
            signal,
            tickets: Arc::new(()),
            cleanup,
            thread: Some(thread),
        })
    }

    pub fn healthy(&self) -> Result<(), String> {
        match self.signal.failure.get() {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    pub fn change(&self, write: Write, live: bool) -> Result<(), String> {
        let authorize = live && matches!(&write, Write::Add(..));
        self.send
            .try_send(Command::Change(write))
            .map_err(|_| "index worker cannot accept a mutation")?;
        if authorize {
            self.signal.set(Mode::Live);
        }
        Ok(())
    }

    pub fn search(&self, query: Query, history: Option<History>) -> Result<Answer, String> {
        self.healthy()?;
        // Admission is serialized. Exactly one ticket belongs to the sender
        // and one to each queued or active query, including canceled waits.
        if Arc::strong_count(&self.tickets) > MAX_QUERIES {
            return Err(format!(
                "at most {MAX_QUERIES} outstanding queries per index"
            ));
        }
        let (send, receive) = oneshot::channel();
        self.send
            .try_send(Command::Search(query, history, send, self.tickets.clone()))
            .map_err(|_| "index worker cannot accept a query")?;
        self.signal.set(Mode::Live);
        Ok(receive)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.signal.set(Mode::Stop);
        if let Some(worker) = self.thread.take() {
            // The Plugin keeps the receiving thread alive through every Pack.
            let _ = self.cleanup.send(worker);
        }
    }
}

fn run(
    receiver: mpsc::Receiver<Command>,
    config: Config,
    model: Option<&dyn Embedding>,
    signal: &Signal,
) {
    let mut corpus = Corpus::default();
    let mut ready = false;
    while let Ok(command) = receiver.recv() {
        if signal.stopped() {
            break;
        }
        if let Some(error) = signal.failure.get() {
            if let Command::Search(_, _, reply, _) = command {
                let _ = reply.send(Err(error.clone()));
            }
            continue;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            if !ready
                && let Some(encoder) = model
                && matches!(
                    &command,
                    Command::Change(Write::Add(..)) | Command::Search(..)
                )
            {
                if let Err(error) = signal.prepare(encoder) {
                    let _ = signal.failure.set(error.clone());
                    if let Command::Search(_, _, reply, _) = command {
                        let _ = reply.send(Err(error));
                    }
                    return;
                }
                ready = true;
            }
            if signal.stopped() {
                return;
            }
            match command {
                Command::Change(Write::Add(id, doc)) => {
                    if let Err(error) = corpus.add(id, doc, model, || signal.stopped()) {
                        let _ = signal.failure.set(error);
                    }
                }
                Command::Change(Write::Remove(id)) => corpus.remove(&id),
                Command::Change(Write::Clear) => corpus.clear(),
                Command::Search(query, history, reply, _ticket) => {
                    if !reply.is_canceled() {
                        let _ = reply.send(corpus.search(query, config.method, model, history));
                    }
                }
            }
        }));
        if result.is_err() {
            let _ = signal.failure.set("index worker panicked".into());
        }
    }
}
