use std::ops::Range;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use futures_executor::block_on;
use parking_lot::Mutex;
use runvil_plugin_sdk::{
    Caller, Pack, ReplayCall, ReplayOutcome, ToolErrorKind,
    testing::{self, PackRun},
};
use serde_json::{Value, json};

use super::{
    PACK, Rag, Registry, api,
    registry::Reply,
    worker::{Cleanup, Embedding},
};

fn live(pack: &PackRun<'_>, tool: &str, args: Value) -> Value {
    let output = pack
        .start(tool, &args.to_string())
        .with_caller(Caller::Script)
        .run()
        .unwrap()
        .unwrap();
    assert!(output.is_trusted());
    serde_json::from_str(output.text()).unwrap()
}

fn record<'a>(tool: &'a str, arguments: &'a str, text: &'a str) -> ReplayCall<'a> {
    ReplayCall {
        tool,
        arguments,
        caller: Caller::Script,
        section: "Collect",
        entry: "0.0",
        model: "",
        outcome: ReplayOutcome::Success {
            text,
            trusted: true,
        },
    }
}

#[test]
fn help_and_schemas_load_without_a_runtime_or_model() {
    let loaded = testing::load::<Rag>().unwrap();
    let pack = loaded.new_pack(PACK).unwrap();
    assert_eq!(loaded.pack_tools(PACK).unwrap(), pack.tools());
    assert_eq!(pack.tools().len(), 5);
    for tool in pack.tools() {
        assert!(tool.structured_output);
        assert!(tool.observe_replay);
        assert!(!tool.changes_files);
        assert!(loaded.tool_help(PACK, &tool.name).unwrap().starts_with('#'));
    }
    assert!(loaded.pack_help(PACK).unwrap().contains("rag.context"));
    assert!(loaded.packs()[0].lua_prelude.contains("rag/query"));
}

#[test]
fn sdk_orders_replacements_filters_sources_and_preserves_exact_unicode_coordinates() {
    let loaded = testing::load::<Rag>().unwrap();
    let host = loaded.attach_host().unwrap();
    let pack = host.begin_run().unwrap().new_pack(PACK).unwrap();
    let create = json!({"index":"a","method":"lexical","chunk_chars":7,"overlap":2});
    live(&pack, "create", create.clone());
    assert_eq!(live(&pack, "create", create), json!({"name":"a"}));
    let args = json!({"index":"a","text":"🧭 éé café!","id":"doc","url":"u","title":"source"});
    assert_eq!(
        live(&pack, "add", args),
        json!({"queued":true,"seq":1,"id":"doc"})
    );
    let query = json!({"index":"a","query":"CAFÉ","id":"doc","url":"u"});
    let hits = live(&pack, "query", query.clone());
    assert_eq!(hits[0]["text"], "🧭 éé café!");
    assert_eq!(hits[0]["title"], "source");
    assert_eq!(hits[0]["chunk"], 1);
    assert_eq!(hits[0]["start_char"], 1);
    assert_eq!(hits[0]["end_char"], 10);
    assert!(
        !pack
            .call("query", &query.to_string())
            .unwrap()
            .unwrap()
            .is_trusted()
    );
    live(&pack, "add", json!({"index":"a","id":"doc","text":"other"}));
    assert_eq!(
        live(&pack, "query", json!({"index":"a","query":"café"})),
        json!([])
    );
    let generated = live(&pack, "add", json!({"index":"a","text":"other","url":"u"}));
    assert_eq!(generated["id"], "@3");
    assert_eq!(
        live(
            &pack,
            "query",
            json!({"index":"a","query":"other","id":"doc","url":"u"})
        ),
        json!([])
    );
    live(&pack, "remove", json!({"index":"a","id":"@3"}));
    live(&pack, "clear", json!({"index":"a"}));
    assert_eq!(
        live(&pack, "query", json!({"index":"a","query":"other"})),
        json!([])
    );
    assert_eq!(
        live(&pack, "add", json!({"index":"a","text":"other"}))["id"],
        "@6"
    );
    let other = host.begin_run().unwrap().new_pack(PACK).unwrap();
    assert!(other.call("query", &query.to_string()).unwrap().is_err());
}

#[test]
fn rejected_inputs_do_not_publish_or_consume_sequences() {
    let loaded = testing::load::<Rag>().unwrap();
    let pack = loaded.new_pack(PACK).unwrap();
    live(
        &pack,
        "create",
        json!({"index":"x","method":"lexical","chunk_chars":1,"overlap":0}),
    );
    for (tool, args) in [
        ("create", json!({"index":"x","method":"hybrid"})),
        ("create", json!({"index":"bad name"})),
        ("create", json!({"index":"y","chunk_chars":10,"overlap":10})),
        ("add", json!({"index":"x","id":"@1","text":"a"})),
        ("add", json!({"index":"x","text":" "})),
        ("add", json!({"index":"x","text":"A. ".repeat(32769)})),
        ("add", json!({"index":"x","text":"a","id":"x".repeat(257)})),
        ("add", json!({"index":"x","text":"a","unknown":true})),
        ("query", json!({"index":"x","query":"a","top_k":0})),
    ] {
        assert!(pack.call(tool, &args.to_string()).unwrap().is_err());
    }
    assert_eq!(
        live(&pack, "add", json!({"index":"x","text":"x"}))["seq"],
        1
    );
    assert_eq!(
        live(&pack, "query", json!({"index":"x","query":"a"})),
        json!([])
    );
}

#[test]
fn sdk_replay_restores_only_successes_in_mutation_order_and_fails_closed_on_gaps() {
    let loaded = testing::load::<Rag>().unwrap();
    let pack = loaded.new_pack(PACK).unwrap();
    pack.observe_replay(record(
        "create",
        r#"{"index":"x","method":"lexical"}"#,
        r#"{"name":"x"}"#,
    ))
    .unwrap();
    let args = r#"{"index":"x","text":"evidence"}"#;
    let query = r#"{"index":"x","query":"evidence"}"#;
    let first = record("add", args, r#"{"id":"@1","seq":1,"queued":true}"#);
    let second = record(
        "remove",
        r#"{"index":"x","id":"@1"}"#,
        r#"{"seq":2,"queued":true}"#,
    );
    pack.observe_replay(second).unwrap();
    assert!(pack.call("query", query).unwrap().is_err());
    assert!(pack.observe_replay(second).is_err());
    assert!(
        pack.observe_replay(record(
            "add",
            args,
            r#"{"id":"oops","seq":1,"queued":true}"#
        ))
        .is_err()
    );
    pack.observe_replay(first).unwrap();
    assert!(pack.observe_replay(first).is_err());
    pack.observe_replay(record("query", query, "saved history, not a live query"))
        .unwrap();
    pack.observe_replay(ReplayCall {
        outcome: ReplayOutcome::Dropped,
        ..first
    })
    .unwrap();
    pack.observe_replay(ReplayCall {
        outcome: ReplayOutcome::Error {
            kind: ToolErrorKind::Backend,
            message: "no",
        },
        ..first
    })
    .unwrap();
    assert_eq!(pack.call("query", query).unwrap().unwrap().text(), "[]");
    assert_eq!(
        live(&pack, "add", json!({"index":"x","text":"hello"}))["id"],
        "@3"
    );
}

#[test]
fn missing_assets_leave_replay_usable_and_a_live_query_diagnoses_the_problem() {
    let loaded = testing::load::<Rag>().unwrap();
    let pack = loaded.new_pack(PACK).unwrap();
    for name in ["a", "b"] {
        pack.observe_replay(record(
            "create",
            &json!({"index":name}).to_string(),
            &json!({"name":name}).to_string(),
        ))
        .unwrap();
        pack.observe_replay(record(
            "add",
            &json!({"index":name,"text":"bytes"}).to_string(),
            r#"{"id":"@1","seq":1,"queued":true}"#,
        ))
        .unwrap();
    }
    assert!(
        pack.call("query", r#"{"index":"a","query":"bytes"}"#)
            .unwrap()
            .unwrap_err()
            .message()
            .contains("embeddings_dir")
    );
    assert!(pack.call("clear", r#"{"index":"a"}"#).unwrap().is_err());
    // b has no live suffix. A blocked worker must still join on unload.
    drop(pack);
    assert_eq!(loaded.unload(), runvil_plugin_sdk::sys::RV_OK);
}

#[derive(Default)]
struct Probe {
    batches: Mutex<Vec<Vec<String>>>,
    parked: Option<mpsc::Sender<()>>,
    panic: bool,
}

fn vector(text: &str) -> Vec<f32> {
    let mut v = vec![0.; 384];
    v[usize::from(!text.contains("board") && !text.contains("directors"))] = 1.;
    v
}

impl Embedding for Probe {
    fn is_cached(&self) -> bool {
        if let Some(sender) = &self.parked {
            sender.send(()).unwrap();
        }
        false
    }
    fn prepare(&self, live: bool) -> Result<(), String> {
        assert!(live);
        Ok(())
    }
    fn segments(&self, text: &str) -> Result<Vec<Range<usize>>, String> {
        Ok(std::iter::once(0..text.len()).collect())
    }
    fn documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        assert!(!self.panic, "injected worker panic");
        self.batches
            .lock()
            .push(texts.iter().map(|s| (*s).to_owned()).collect());
        Ok(texts.iter().map(|s| vector(s)).collect())
    }
    fn query(&self, text: &str) -> Result<Vec<f32>, String> {
        Ok(vector(text))
    }
}

fn submit(pack: &Registry, tool: &str, args: Value) -> Reply {
    let (name, action) = api::parse(tool, &args.to_string()).unwrap();
    pack.submit(name, action, None, None).unwrap()
}

fn search(pack: &Registry, index: &str, question: &str) -> Result<Value, String> {
    let Reply::Search(rx) = submit(pack, "query", json!({"index":index,"query":question})) else {
        panic!()
    };
    let output = block_on(rx).unwrap()?.deliver();
    Ok(serde_json::from_str(&output).unwrap())
}

#[test]
fn parked_replay_does_not_block_other_indexes_and_live_queries_wake_the_fifo() {
    let (tx, rx) = mpsc::channel();
    let probe = Arc::new(Probe {
        parked: Some(tx),
        ..Probe::default()
    });
    let pack = Registry::new(probe.clone(), Arc::new(Cleanup::default()));
    submit(&pack, "create", json!({"index":"a"}));
    pack.observe_replay(record(
        "add",
        r#"{"index":"a","text":"board"}"#,
        r#"{"id":"@1","seq":1,"queued":true}"#,
    ))
    .unwrap();
    rx.recv_timeout(Duration::from_secs(5)).unwrap();
    submit(&pack, "create", json!({"index":"b","method":"lexical"}));
    submit(&pack, "add", json!({"index":"b","text":"other"}));
    assert_eq!(search(&pack, "b", "other").unwrap()[0]["text"], "other");
    assert!(probe.batches.lock().is_empty());
    let hits = search(&pack, "a", "directors").unwrap();
    assert_eq!(hits[0]["id"], "@1");
    assert_eq!(hits[0]["score"], 0.01639344);
    submit(&pack, "add", json!({"index":"a","text":"another"}));
    assert_eq!(search(&pack, "a", "directors").unwrap()[0]["text"], "board");
    assert_eq!(*probe.batches.lock(), vec![vec!["board"], vec!["another"]]);
}

#[test]
fn worker_panic_wakes_waiters_and_blocks_further_access() {
    let pack = Registry::new(
        Arc::new(Probe {
            panic: true,
            ..Probe::default()
        }),
        Arc::default(),
    );
    submit(&pack, "create", json!({"index":"a","method":"semantic"}));
    submit(&pack, "add", json!({"index":"a","text":"word"}));
    let next = || {
        let (index, action) = api::parse("query", r#"{"index":"a","query":"word"}"#).unwrap();
        match pack.submit(index, action, None, None) {
            Ok(Reply::Search(rx)) => block_on(rx).unwrap().unwrap_err(),
            Err(e) => e,
            _ => panic!(),
        }
    };
    assert!(next().contains("panicked"));
    assert!(next().contains("panicked"));
}

#[test]
#[ignore = "requires the pinned local BGE cache and ONNX Runtime"]
fn native_smoke_sdk_retrieves_a_paraphrase_and_restores_an_index() {
    let settings = json!({
        "runvil/rag": {
            "runtime_path":std::env::var("RUNVIL_TEST_RUNTIME").unwrap(),
            "embeddings_dir":std::env::var("RUNVIL_TEST_CACHE").unwrap(),
            "download_policy":"cache_only"
        }
    });
    let loaded = testing::load::<Rag>().unwrap();
    let host = loaded.attach_with(&settings.to_string()).unwrap();
    let run = host.begin_run().unwrap().new_pack(PACK).unwrap();
    let fork = host.begin_run().unwrap().new_pack(PACK).unwrap();
    for (tool, args) in [
        ("create", json!({"index":"sources","method":"semantic"})),
        (
            "add",
            json!({"index":"sources","id":"a","text":"Apples ripen in late summer."}),
        ),
        (
            "add",
            json!({"index":"sources","id":"b","text":"The board of directors can dismiss the chief executive."}),
        ),
    ] {
        let receipt = live(&run, tool, args.clone());
        fork.observe_replay(record(tool, &args.to_string(), &receipt.to_string()))
            .unwrap();
    }
    let args = json!({"index":"sources","query":"Who can fire the CEO?"});
    for pack in [&run, &fork] {
        let hits = live(pack, "query", args.clone());
        assert_eq!(hits[0]["id"], "b");
    }
}

#[test]
fn sentence_windows_expand_and_keep_complete_overlap_and_offsets() {
    use crate::boundaries::{midpoint, windows};
    let config = api::Config {
        method: api::Method::Lexical,
        chunk_chars: 9,
        overlap: 6,
    };
    let text = "Café 3.5. Next. Last sentence.";
    let slices: Vec<_> = windows(text, config)
        .unwrap()
        .into_iter()
        .map(|range| {
            text.chars()
                .skip(range.start)
                .take(range.len())
                .collect::<String>()
        })
        .collect();
    assert_eq!(slices, ["Café 3.5. ", "Next. Last sentence."]);
    let text = "First. Next. Last sentence.";
    assert_eq!(windows(text, config).unwrap(), [0..13, 7..27]);
    let text = "First. A long second sentence.";
    assert_eq!(midpoint(text).unwrap(), 7);
    assert_eq!(midpoint("very lengthy words").unwrap(), 12);
    let long = "café ".repeat(2100);
    let spans = windows(&long, config).unwrap();
    assert!(spans.iter().all(|r| r.len() <= 4096 && r.end % 5 == 0));
    assert_eq!(spans.last().unwrap().end, long.chars().count());
    let word = "é".repeat(4099);
    assert_eq!(windows(&word, config).unwrap(), [0..4096, 4096..4099]);
}

#[test]
fn model_history_is_per_entry_survives_replay_and_distinguishes_replacements() {
    let loaded = testing::load::<Rag>().unwrap();
    let pack = loaded.new_pack(PACK).unwrap();
    let create = json!({"index":"src","method":"lexical","chunk_chars":5,"overlap":0});
    let add = json!({"index":"src","id":"doc","text":"Green apple. Green pear."});
    let created = live(&pack, "create", create.clone());
    let added = live(&pack, "add", add.clone());
    let query = r#"{"index":"src","query":"green","top_k":1}"#;
    let search = |pack: &PackRun<'_>, entry: &str, question: &str| -> Value {
        let reply = pack
            .start("query", question)
            .with_entry(entry)
            .run()
            .unwrap()
            .unwrap();
        serde_json::from_str(reply.text()).unwrap()
    };
    let first = search(&pack, "0.0", query);
    assert_eq!(first[0]["chunk"], 1);
    assert_eq!(search(&pack, "0.1", query), first);
    let second = search(&pack, "0.0", query);
    assert_eq!(second[0]["chunk"], 2);
    assert_eq!(
        search(&pack, "0.0", r#"{"index":"src","query":"apple"}"#),
        json!([])
    );
    assert_eq!(
        live(&pack, "query", json!({"index":"src","query":"green"}))
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let fork = loaded.new_pack(PACK).unwrap();
    for (tool, args, receipt) in [("create", create, created), ("add", add.clone(), added)] {
        fork.observe_replay(record(tool, &args.to_string(), &receipt.to_string()))
            .unwrap();
    }
    fork.observe_replay(ReplayCall {
        caller: Caller::Model,
        ..record("query", query, &first.to_string())
    })
    .unwrap();
    assert_eq!(search(&fork, "0.0", query), second);
    live(&pack, "add", add);
    assert_eq!(search(&pack, "0.0", query)[0]["seq"], 2);
}

#[test]
fn outstanding_calls_reserve_different_hits_and_cancellation_releases_them() {
    let pack = Registry::new(Arc::new(Probe::default()), Arc::new(Cleanup::default()));
    submit(&pack, "create", json!({"index":"src","method":"lexical"}));
    for id in ["a", "b"] {
        submit(&pack, "add", json!({"index":"src","id":id,"text":"green"}));
    }
    let request = || {
        let (index, action) =
            api::parse("query", r#"{"index":"src","query":"green","top_k":1}"#).unwrap();
        let Reply::Search(rx) = pack.submit(index, action, None, Some("0.0")).unwrap() else {
            panic!()
        };
        rx
    };
    let a = request();
    let b = request();
    let read = |rx| -> Value {
        let result: crate::rank::Delivery = block_on::<crate::worker::Answer>(rx).unwrap().unwrap();
        serde_json::from_str(&result.deliver()).unwrap()
    };
    assert_eq!(read(b)[0]["id"], "b");
    drop(a);
    assert_eq!(read(request())[0]["id"], "a");
    assert_eq!(read(request()), json!([]));
}
