//! In-process ONNX Runtime. No process environment or loader search path is consulted.

use std::ops::Range;
use std::path::{Path, PathBuf};

use ort::{session::Session, value::Tensor};
use parking_lot::{FairMutex, Mutex};
use tokenizers::{Encoding, Tokenizer};

use super::assets::Files;
use super::model::{WIDTH, WINDOW};

pub(super) struct Cpu {
    tokenizer: Tokenizer,
    session: FairMutex<Session>,
}

fn bind(path: &Path) -> Result<(), String> {
    // ort binds once per process. A second Host must never silently use a
    // different binary from the one its application selected.
    static BOUND: Mutex<Option<PathBuf>> = Mutex::new(None);
    if !path.is_absolute() {
        return Err("ONNX Runtime requires an absolute path".into());
    }
    let path = path
        .canonicalize()
        .map_err(|_| "install ONNX Runtime at the Host's runtime_path")?;
    let mut bound = BOUND.lock();
    if let Some(current) = bound.as_ref() {
        if current != &path {
            return Err("this process already uses a different ONNX Runtime library".into());
        }
        return Ok(());
    }
    let env =
        ort::init_from(&path).map_err(|_| "cannot load CPU ONNX Runtime (API 24 or newer)")?;
    if !env.commit() {
        return Err("ONNX Runtime was initialized outside the RAG Plugin".into());
    }
    *bound = Some(path);
    Ok(())
}

impl Cpu {
    pub fn new(path: &Path, files: Files, spin: bool) -> Result<Self, String> {
        bind(path)?;
        let mut tokenizer =
            Tokenizer::from_bytes(&files.tokenizer).map_err(|_| "cannot load BGE tokenizer")?;
        tokenizer
            .with_padding(None)
            .with_truncation(None)
            .map_err(|_| "cannot disable tokenizer truncation")?;
        let session = Session::builder()
            .map_err(|_| "cannot start ONNX Runtime")?
            .with_intra_threads(4)
            .map_err(|_| "cannot configure intra-op threads")?
            .with_inter_threads(1)
            .map_err(|_| "cannot configure inter-op threads")?
            .with_intra_op_spinning(spin)
            .map_err(|_| "cannot configure intra-op spinning")?
            .with_inter_op_spinning(spin)
            .map_err(|_| "cannot configure inter-op spinning")?
            .commit_from_memory(&files.graph)
            .map_err(|_| "cannot create BGE CPU session")?;
        Ok(Self {
            tokenizer,
            session: FairMutex::new(session),
        })
    }

    fn tokenize(&self, text: &str) -> Result<Encoding, String> {
        self.tokenizer
            .encode(text, true)
            .map_err(|_| "BGE tokenization failed".into())
    }

    pub fn segments(&self, text: &str) -> Result<Vec<Range<usize>>, String> {
        // Retokenize both halves: a word piece at the new boundary can have
        // different tokenization. Preserve all whitespace, even when the
        // tokenizer normalizes the input or omits spaces from token offsets.
        let mut spans = Vec::new();
        let mut pending = Vec::from_iter(std::iter::once(0..text.len()));
        while let Some(span) = pending.pop() {
            let section = &text[span.clone()];
            if self.tokenize(section)?.len() <= WINDOW {
                spans.push(span);
            } else {
                let mid = section
                    .char_indices()
                    .nth(section.chars().count() / 2)
                    .filter(|(offset, _)| *offset > 0)
                    .ok_or("unable to fit a character in the embedding window")?
                    .0;
                pending.push(span.start + mid..span.end);
                pending.push(span.start..span.start + mid);
            }
        }
        Ok(spans)
    }

    pub fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        let batch: Vec<_> = texts
            .iter()
            .map(|text| self.tokenize(text))
            .collect::<Result<_, _>>()?;
        let width = batch.iter().map(Encoding::len).max().ok_or("empty batch")?;
        if !(1..=WINDOW).contains(&width) {
            return Err(format!(
                "BGE input length is {width} tokens, limit {WINDOW} including query prefix and special tokens"
            ));
        }
        let input = |get: fn(&Encoding) -> &[u32]| {
            let mut values = Vec::with_capacity(width * batch.len());
            for row in &batch {
                let end = values.len() + width;
                values.extend(get(row).iter().copied().map(i64::from));
                values.resize(end, 0);
            }
            Tensor::from_array(([batch.len(), width], values))
                .map_err(|_| "cannot create BGE input tensor")
        };
        let inputs = ort::inputs![
            "input_ids" => input(Encoding::get_ids)?,
            "attention_mask" => input(Encoding::get_attention_mask)?,
            "token_type_ids" => input(Encoding::get_type_ids)?
        ];
        let mut session = self.session.lock();
        let outputs = session
            .run(inputs)
            .map_err(|_| "BGE CPU inference failed")?;
        let (shape, states) = outputs
            .get("last_hidden_state")
            .ok_or("missing BGE last_hidden_state")?
            .try_extract_tensor::<f32>()
            .map_err(|_| "expected float32 BGE output")?;
        if shape[..] != [batch.len() as i64, width as i64, WIDTH as i64] {
            return Err("unexpected BGE output dimensions".into());
        }
        states
            .chunks_exact(width * WIDTH)
            .map(|row| normalize(&row[..WIDTH]))
            .collect()
    }
}

fn normalize(cls: &[f32]) -> Result<Vec<f32>, String> {
    let norm = cls.iter().map(|x| x * x).sum::<f32>().sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return Err("invalid BGE embedding norm".into());
    }
    Ok(cls.iter().map(|x| x / norm).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_embeddings_cannot_escape_normalization() {
        assert!(normalize(&[0.0; WIDTH]).is_err());
        assert!(normalize(&[1.0, f32::INFINITY]).is_err());
        assert!(normalize(&[1.0, f32::NAN]).is_err());
        assert_eq!(normalize(&[3.0, 4.0]).unwrap(), vec![0.6, 0.8]);
    }

    #[test]
    fn reject_ambient_or_missing_runtime() {
        assert!(bind(Path::new("not-an-absolute-runtime")).is_err());
        let dir = tempfile::tempdir().unwrap();
        assert!(bind(&dir.path().join("missing-library")).is_err());
    }
}
