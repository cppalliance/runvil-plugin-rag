//! Candidate filtering, Unicode source coordinates, BM25 and exact cosine search.

use std::collections::BTreeMap;
use std::ops::Range;

use serde_json::{Value, json};

use crate::api::{Config, Document, Method, Query};
use crate::worker::Embedding;

pub(crate) const MAX_CHUNKS: usize = 32_768;

#[derive(Default)]
pub(crate) struct Corpus {
    docs: BTreeMap<String, Indexed>,
    processed: usize,
}

struct Indexed {
    document: Document,
    chunks: Vec<Chunk>,
}

struct Chunk {
    bytes: Range<usize>,
    chars: Range<usize>,
    vector: Vec<f32>,
}

impl Corpus {
    pub fn remove(&mut self, id: &str) {
        self.docs.remove(id);
    }

    pub fn clear(&mut self) {
        self.docs.clear();
    }

    pub fn add(
        &mut self,
        id: String,
        doc: Document,
        config: Config,
        model: Option<&dyn Embedding>,
        stopped: impl Fn() -> bool,
    ) -> Result<(), String> {
        let mut chunks = Vec::new();
        let text = &doc.text;
        // The lookup table includes the position just past the final scalar.
        let offsets: Vec<usize> = text
            .char_indices()
            .map(|(at, _)| at)
            .chain([text.len()])
            .collect();
        let len = offsets.len() - 1;
        for start in (0..len).step_by(config.chunk_chars - config.overlap) {
            if stopped() {
                return Ok(());
            }
            let end = len.min(start + config.chunk_chars);
            let base = offsets[start];
            let window = &text[base..offsets[end]];
            let parts = match model {
                Some(model) => model.segments(window)?,
                None => std::iter::once(0..window.len()).collect(),
            };
            let mut cursor = 0;
            for part in parts {
                if self.processed >= MAX_CHUNKS {
                    return Err(format!(
                        "index exceeds {MAX_CHUNKS} chunks after tokenizer splitting"
                    ));
                }
                if part.start != cursor || part.is_empty() || window.get(part.clone()).is_none() {
                    return Err("invalid tokenizer source range".into());
                }
                cursor = part.end;
                let bytes = base + part.start..base + part.end;
                let position = |at| {
                    offsets
                        .binary_search(&at)
                        .map_err(|_| "invalid character boundary")
                };
                let chars = position(bytes.start)?..position(bytes.end)?;
                chunks.push(Chunk {
                    bytes,
                    chars,
                    vector: Vec::new(),
                });
                self.processed += 1;
            }
            if cursor != window.len() {
                return Err("tokenizer left an incomplete source window".into());
            }
            if end == len {
                break;
            }
        }
        // INT8 batches must never include another document or a query.
        if let Some(model) = model {
            for batch in chunks.chunks_mut(8) {
                if stopped() {
                    return Ok(());
                }
                let texts: Vec<_> = batch.iter().map(|part| &text[part.bytes.clone()]).collect();
                let vectors = model.documents(&texts)?;
                if vectors.len() != batch.len() {
                    return Err("embedding count does not match passages".into());
                }
                for (chunk, vector) in batch.iter_mut().zip(vectors) {
                    check_vector(&vector)?;
                    chunk.vector = vector;
                }
            }
        }
        self.docs.insert(
            id,
            Indexed {
                document: doc,
                chunks,
            },
        );
        Ok(())
    }

    pub fn search(
        &self,
        query: Query,
        method: Method,
        model: Option<&dyn Embedding>,
    ) -> Result<String, String> {
        let mut hits = Vec::new();
        for (id, doc) in &self.docs {
            if query.id.as_ref().is_some_and(|wanted| wanted != id)
                || query
                    .url
                    .as_ref()
                    .is_some_and(|url| Some(url) != doc.document.url.as_ref())
            {
                continue;
            }
            for (number, chunk) in doc.chunks.iter().enumerate() {
                hits.push(Passage {
                    id,
                    doc: &doc.document,
                    number: number + 1,
                    chunk,
                });
            }
        }
        if hits.is_empty() {
            return Ok("[]".into());
        }
        let lexical = if method == Method::Semantic {
            Vec::new()
        } else {
            bm25(&hits, &query.text)
        };
        let semantic = if let Some(model) = model {
            let query = model.query(&query.text)?;
            check_vector(&query)?;
            let mut scores: Vec<_> = hits
                .iter()
                .enumerate()
                .map(|(i, hit)| {
                    let score = query
                        .iter()
                        .zip(&hit.chunk.vector)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    (i, score)
                })
                .collect();
            sort(&mut scores, &hits);
            scores
        } else {
            Vec::new()
        };
        let ranked = match method {
            Method::Lexical => lexical,
            Method::Semantic => semantic,
            Method::Hybrid => {
                let mut fused = vec![0.; hits.len()];
                for ranking in [lexical, semantic] {
                    for (i, (index, _)) in ranking.into_iter().enumerate() {
                        fused[index] += 1. / (61. + i as f64);
                    }
                }
                let mut scores: Vec<_> = fused.into_iter().enumerate().collect();
                sort(&mut scores, &hits);
                scores
            }
        };
        let rows: Vec<_> = ranked
            .into_iter()
            .take(query.top_k)
            .map(|(i, score)| hits[i].result(score))
            .collect();
        serde_json::to_string(&rows).map_err(|_| "could not encode query results".into())
    }
}

fn check_vector(vector: &[f32]) -> Result<(), String> {
    if vector.len() == 384 && vector.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err("expected 384 finite embedding components".into())
    }
}

struct Passage<'a> {
    id: &'a str,
    doc: &'a Document,
    number: usize,
    chunk: &'a Chunk,
}

impl Passage<'_> {
    fn text(&self) -> &str {
        &self.doc.text[self.chunk.bytes.clone()]
    }

    fn result(&self, score: f64) -> Value {
        let mut row = json!({
            "id":self.id,
            "chunk":self.number,
            "start_char":self.chunk.chars.start+1,
            "end_char":self.chunk.chars.end,
            "text":self.text(),
            "score":(score * 1e8).round() / 1e8
        });
        if let Some(url) = &self.doc.url {
            row["url"] = json!(url);
        }
        if let Some(title) = &self.doc.title {
            row["title"] = json!(title);
        }
        row
    }
}

type Ranking = Vec<(usize, f64)>;

fn sort(scores: &mut Ranking, hits: &[Passage<'_>]) {
    scores.sort_by(|&(a, s), &(b, t)| {
        t.total_cmp(&s)
            .then_with(|| hits[a].id.cmp(hits[b].id))
            .then_with(|| hits[a].chunk.chars.start.cmp(&hits[b].chunk.chars.start))
            .then(a.cmp(&b))
    });
}

fn tokens(s: &str) -> impl Iterator<Item = String> + '_ {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|term| !term.is_empty())
        .map(str::to_lowercase)
}

// Only retain counts for the question's terms. Compute document frequency
// over the filtered corpus so an unrelated source cannot affect a citation.
fn bm25(hits: &[Passage<'_>], query: &str) -> Ranking {
    let mut terms: BTreeMap<_, usize> = tokens(query).map(|term| (term, 0)).collect();
    let mut total = 0;
    let mut rows = Vec::new();
    for (i, hit) in hits.iter().enumerate() {
        let mut counts = BTreeMap::new();
        let mut length = 0;
        for term in tokens(hit.text()) {
            length += 1;
            if terms.contains_key(&term) {
                *counts.entry(term).or_insert(0usize) += 1;
            }
        }
        total += length;
        if counts.is_empty() {
            continue;
        }
        for key in counts.keys() {
            *terms.get_mut(key).expect("query term") += 1;
        }
        rows.push((i, length, counts));
    }
    let n = hits.len() as f64;
    let avg = total as f64 / n;
    let mut scores = Vec::new();
    for (index, length, counts) in rows {
        let norm = 1.5 * (0.25 + 0.75 * length as f64 / avg);
        let score = counts
            .into_iter()
            .map(|(term, freq)| {
                let df = terms[&term] as f64;
                let idf = ((n - df + 0.5) / (df + 0.5)).ln_1p();
                idf * freq as f64 * 2.5 / (freq as f64 + norm)
            })
            .sum();
        scores.push((index, score));
    }
    sort(&mut scores, hits);
    scores
}
