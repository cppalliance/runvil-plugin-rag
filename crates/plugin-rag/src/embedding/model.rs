//! Build-time manifest for the English BGE-small v1.5 int8 conversion.
//! Weights and WordPiece tokenizer from Xenova/bge-small-en-v1.5, derived
//! from BAAI/bge-small-en-v1.5 (MIT). See NATIVE.md for the upstream notices.
//! Feed int64 input_ids, attention_mask and token_type_ids. Include special
//! tokens, pad on the right to each batch maximum with zeros and never truncate.
//! Pool the first token of last_hidden_state (CLS) and L2-normalize.

pub(super) const WIDTH: usize = 384;
pub(super) const WINDOW: usize = 512;
pub(super) const BATCH: usize = 8;
pub(super) const QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

pub(super) struct Manifest {
    pub name: &'static str,
    pub repository: &'static str,
    pub revision: &'static str,
    pub graph: Artifact,
    pub tokenizer: Artifact,
}

pub(super) struct Artifact {
    pub path: &'static str,
    pub bytes: usize,
    pub sha256: &'static str,
}

pub(super) const BGE: Manifest = Manifest {
    name: "bge-small-en-v1.5-int8",
    repository: "Xenova/bge-small-en-v1.5",
    revision: "ea104dacec62c0de699686887e3f920caeb4f3e3",
    graph: Artifact {
        path: "onnx/model_quantized.onnx",
        bytes: 34_014_426,
        sha256: "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
    },
    tokenizer: Artifact {
        path: "tokenizer.json",
        bytes: 711_396,
        sha256: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    },
};
