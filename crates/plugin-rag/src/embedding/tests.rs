use std::time::Instant;

use serde_json::json;

use super::*;

#[test]
fn plugin_load_starts_once_and_unload_interrupts_a_stalled_transfer() {
    use runvil_plugin_sdk::testing;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::time::Duration;

    let tmp = tempfile::tempdir().unwrap();
    let spec = &model::BGE;
    let stage = tmp
        .path()
        .join(spec.name)
        .join(format!(".{}.partial", spec.revision));
    let checkpoint = stage.join(spec.tokenizer.path);
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let config = json!({
        "runvil/rag": {
            "prefetch_dir": tmp.path(),
            "hub": {"base_url": format!("http://{}", listener.local_addr().unwrap())}
        }
    });
    let load = || testing::load_with::<crate::Rag>(&config.to_string()).unwrap();
    let accept = || {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Ok((stream, _)) = listener.accept() {
                stream.set_nonblocking(false).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let headers: Vec<_> = BufReader::new(&stream)
                    .lines()
                    .map_while(Result::ok)
                    .take_while(|line| !line.is_empty())
                    .collect();
                return (stream, headers.join("\n").to_lowercase());
            }
            assert!(Instant::now() < deadline, "no startup request");
            thread::sleep(Duration::from_millis(5));
        }
    };
    let plugin = load();
    let (mut stream, headers) = accept();
    assert!(headers.contains("tokenizer.json"));
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\nabc",
        spec.tokenizer.bytes
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while std::fs::metadata(&checkpoint).map(|m| m.len()).ok() != Some(3) {
        assert!(Instant::now() < deadline, "no checkpoint");
        thread::sleep(Duration::from_millis(5));
    }
    let settings = json!({
        "runvil/rag": {
            "embeddings_dir": tmp.path(),
            "download_policy": "on_demand"
        }
    })
    .to_string();
    let a = plugin.attach_with(&settings).unwrap();
    let b = plugin.attach_with(&settings).unwrap();
    drop((a, b));
    drop(plugin);
    assert_eq!(std::fs::read(&checkpoint).unwrap(), b"abc");
    assert!(assets::read(tmp.path(), spec).is_err());
    let reloaded = load();
    let (_stream, headers) = accept();
    assert!(headers.contains("range: bytes=3-"));
    drop(reloaded);
}

#[test]
fn narrower_attachment_cannot_inherit_load_hub_credentials() {
    use runvil_plugin_sdk::testing;
    use std::net::TcpListener;
    use std::time::Duration;

    let tmp = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let startup = json!({
        "runvil/rag": {
            "hub": {"base_url": format!("http://{}", listener.local_addr().unwrap()), "token": "load-only-secret"}
        }
    });
    let loaded = testing::load_with::<crate::Rag>(&startup.to_string()).unwrap();
    let narrow = json!({
        "runvil/rag": {
            "embeddings_dir": tmp.path(),
            "download_policy": "on_demand"
        }
    });
    let host = loaded.attach_with(&narrow.to_string()).unwrap();
    let pack = host.begin_run().unwrap().new_pack(crate::PACK).unwrap();
    let _ = pack.call(
        "create",
        &json!({"index":"s","method":"semantic"}).to_string(),
    );
    let _ = pack.call(
        "add",
        &json!({"index":"s","text":"hello world"}).to_string(),
    );
    let _ = pack.call("query", &json!({"index":"s","query":"hello"}).to_string());
    thread::sleep(Duration::from_millis(50));
    assert!(
        matches!(listener.accept(), Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock),
        "narrow attachment must not contact the load-time Hub endpoint"
    );
}

#[test]
fn only_live_workers_using_the_startup_directory_wait_for_acquisition() {
    use std::sync::mpsc;
    use std::time::Duration;

    let tmp = tempfile::tempdir().unwrap();
    let startup = Prefetch {
        directory: tmp.path().to_owned(),
        done: Completion::default(),
        worker: None,
    };
    let attach = |dir: PathBuf| {
        Encoder::attach(&json!({"embeddings_dir":dir}), &json!({}), Some(&startup)).unwrap()
    };
    assert!(attach(tmp.path().join("other")).prepare(true).is_err());
    assert!(attach(tmp.path().into()).prepare(false).is_err());
    let (tx, rx) = mpsc::channel();
    let workers: Vec<_> = (0..2)
        .map(|_| {
            let encoder = attach(tmp.path().into());
            let tx = tx.clone();
            thread::spawn(move || tx.send(encoder.prepare(true)).unwrap())
        })
        .collect();
    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
    startup.done.set(Err("startup failed".into())).unwrap();
    for worker in workers {
        worker.join().unwrap();
        assert_eq!(rx.recv().unwrap().unwrap_err(), "startup failed");
    }
}

#[test]
fn lazy_init_allows_lexical_operations_and_replay_never_provisions() {
    let empty = json!({});
    let encoder = Encoder::new(&empty, &empty).unwrap();
    assert!(!encoder.is_cached());
    assert!(
        encoder
            .prepare(true)
            .unwrap_err()
            .contains("embeddings_dir")
    );
    assert!(Encoder::new(&json!({"runtime_path": "relative"}), &empty).is_err());
    assert!(Encoder::new(&json!({"embeddings_dir": "relative"}), &empty).is_err());
    assert!(Encoder::new(&json!({"download_policy": "unknown"}), &empty).is_err());
    let tmp = tempfile::tempdir().unwrap();
    for (policy, live) in [("on_demand", false), ("cache_only", true)] {
        let encoder = Encoder::new(
            &json!({"embeddings_dir": tmp.path(), "download_policy": policy}),
            &empty,
        )
        .unwrap();
        assert!(!encoder.is_cached());
        assert!(encoder.prepare(live).unwrap_err().contains(model::BGE.name));
        assert!(tmp.path().read_dir().unwrap().next().is_none());
    }
}

fn test_paths() -> (PathBuf, PathBuf) {
    let path = |name| {
        PathBuf::from(
            std::env::var_os(name).expect("set RUNVIL_TEST_CACHE and RUNVIL_TEST_RUNTIME"),
        )
    };
    (path("RUNVIL_TEST_CACHE"), path("RUNVIL_TEST_RUNTIME"))
}

fn score(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
#[ignore = "requires pinned native runtime and cache or RUNVIL_TEST_ONLINE=1"]
fn native_smoke() -> Result<(), String> {
    let (cache, runtime) = test_paths();
    let online = std::env::var("RUNVIL_TEST_ONLINE").as_deref() == Ok("1");
    let start = Instant::now();
    let settings = json!({
        "embeddings_dir": cache,
        "runtime_path": runtime,
        "download_policy": if online { "on_demand" } else { "cache_only" }
    });
    let encoder = Encoder::new(&settings, &json!({}))?;
    encoder.prepare(true)?;
    eprintln!("First semantic use took {:?}", start.elapsed());
    assert!(encoder.is_cached());
    encoder.clone().prepare(false)?;

    let query = encoder.query("Who can remove the chief executive?")?;
    let passages = [
        "The board of directors alone can dismiss the CEO before the end of her contract.",
        "The company reported quarterly sales for 2024.",
        "I took my dog out for a long walk yesterday.",
    ];
    let vectors = encoder.documents(&passages)?;
    assert_eq!(vectors.len(), passages.len());
    for vector in vectors.iter().chain([&query]) {
        assert_eq!(vector.len(), model::WIDTH);
        assert!((score(vector, vector) - 1.0).abs() < 0.0001);
    }
    let scores = vectors.iter().map(|v| score(&query, v)).collect::<Vec<_>>();
    eprintln!("CEO dismissal, sales, unrelated text scores {scores:?}");
    assert!(scores[0] > scores[1] && scores[0] > scores[2]);
    // A query or another document never participates in this document's batch.
    let _ = encoder.documents(&["a different batch"])?;
    let _ = encoder.query("What currency is used in Malta?")?;
    assert_eq!(encoder.documents(&passages)?, vectors);

    let text = "🍊 東京. Cloudy morning. ".repeat(250);
    let ranges = encoder.segments(&text)?;
    assert!(ranges.len() > 1);
    let chunks = ranges.into_iter().map(|r| &text[r]).collect::<Vec<_>>();
    assert_eq!(chunks.concat(), text);
    assert_eq!(encoder.documents(&chunks)?.len(), chunks.len());
    assert!(encoder.query(&text).unwrap_err().contains("limit 512"));

    let offline = Encoder::new(
        &json!({"embeddings_dir": cache, "runtime_path": runtime}),
        &json!({}),
    )?;
    offline.prepare(false)?;
    assert_eq!(offline.documents(&passages)?, vectors);
    let isolated = tempfile::tempdir().unwrap();
    let other = Encoder::new(
        &json!({"embeddings_dir": isolated.path(), "runtime_path": runtime}),
        &json!({}),
    )?;
    assert!(!other.is_cached());
    assert!(other.prepare(true).is_err());
    Ok(())
}

#[test]
#[ignore = "manual portable CPU benchmark, requires preinstalled files"]
fn native_benchmark() -> Result<(), String> {
    let (cache, runtime) = test_paths();
    let spin = std::env::var("RUNVIL_TEST_SPIN").as_deref() == Ok("1");
    let start = Instant::now();
    let cpu = Cpu::new(&runtime, assets::read(&cache, &model::BGE)?, spin)?;
    eprintln!(
        "Session initialization {:?}, spinning {spin}",
        start.elapsed()
    );
    let sentence =
        "Class B shares carry ten votes per share and represent 61% of aggregate voting power.";
    let example = sentence.repeat(12);
    let mut samples = Vec::new();
    for _ in 0..25 {
        let now = Instant::now();
        std::hint::black_box(cpu.embed(&[&example[..900]; model::BATCH])?);
        samples.push(now.elapsed());
    }
    samples.sort();
    eprintln!(
        "8 × 900 characters, median {:?}, p95 {:?}",
        samples[12], samples[23]
    );
    Ok(())
}
