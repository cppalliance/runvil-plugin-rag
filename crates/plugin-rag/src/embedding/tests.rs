use std::time::Instant;

use serde_json::json;

use super::*;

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
