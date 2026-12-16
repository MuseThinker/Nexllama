//! What kind of model does a GGUF file hold?
//!
//! llama.cpp runs chat decoders, embedding encoders and rankers through
//! different code paths, so a launcher that treats them alike hands users a model
//! that cannot do what they asked. This crate reads just enough of the GGUF
//! header to tell the families apart — the KV section, streamed key by key, never
//! the tensors — and leaves anything unrecognised as a generation model, the
//! more useful default.

use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::Path;

/// The families llama.cpp runs through different decoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelClass {
    /// Text generation (vision models too: the projector wraps one of these).
    Llm,
    /// Encoder models meant to produce embeddings (BERT and friends).
    Embedding,
    /// Encoder models with a ranking head.
    Rerank,
    /// Speech synthesis models (Qwen3-TTS and friends).
    ///
    /// These are loaded by `llama-tts`, not by the chat engine: their output is
    /// an audio waveform, and they need an audio projector beside the weights.
    Tts,
}

impl ModelClass {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelClass::Llm => "llm",
            ModelClass::Embedding => "embedding",
            ModelClass::Rerank => "rerank",
            ModelClass::Tts => "tts",
        }
    }
}

/// GGUF metadata value types, numbered as in llama.cpp's `<gguf.h>`.
///
/// Values beyond what the on-disk spec defines abort rather than guessing a
/// layout; that keeps a corrupt header from being read as plausible junk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GgufType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    Array,
    U64,
    I64,
    F64,
}

impl GgufType {
    fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => GgufType::U8,
            1 => GgufType::I8,
            2 => GgufType::U16,
            3 => GgufType::I16,
            4 => GgufType::U32,
            5 => GgufType::I32,
            6 => GgufType::F32,
            7 => GgufType::Bool,
            8 => GgufType::String,
            9 => GgufType::Array,
            10 => GgufType::U64,
            11 => GgufType::I64,
            12 => GgufType::F64,
            _ => return None,
        })
    }

    /// Byte width when every element is the same size, which is what makes
    /// skipping an array a single seek.
    fn scalar_size(self) -> Option<u64> {
        Some(match self {
            GgufType::U8 | GgufType::I8 | GgufType::Bool => 1,
            GgufType::U16 | GgufType::I16 => 2,
            GgufType::U32 | GgufType::I32 | GgufType::F32 => 4,
            GgufType::U64 | GgufType::I64 | GgufType::F64 => 8,
            GgufType::String | GgufType::Array => return None,
        })
    }
}

/// Error from reading a GGUF header.
#[derive(Debug, PartialEq, Eq)]
pub enum ProbeError {
    /// No `GGUF` magic at offset 0.
    NotGguf,
    /// The file cut off before the interesting keys.
    Truncated,
    /// A value type, string length or version this reader cannot make sense of.
    Malformed,
}

impl std::fmt::Display for ProbeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ProbeError::NotGguf => "not a GGUF file",
            ProbeError::Truncated => "GGUF header is truncated",
            ProbeError::Malformed => "GGUF header is malformed",
        })
    }
}

impl std::error::Error for ProbeError {}

impl From<std::io::Error> for ProbeError {
    fn from(_: std::io::Error) -> Self {
        ProbeError::Truncated
    }
}

/// The facts about a GGUF file that decide its family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Probe {
    /// `general.architecture`, e.g. `qwen2` or `bert`.
    pub architecture: Option<String>,
    /// `general.name`, free text, only ever used as a hint.
    pub name: Option<String>,
    /// `<arch>.context_length`, the context the model was trained for.
    ///
    /// The ceiling for an automatic context: asking for more than this spends KV
    /// cache to extend past what the model saw in training.
    pub context_length: Option<u64>,
    /// `rerank.head_count` when present; a ranker writes one, a plain encoder does not.
    pub rerank_heads: Option<u64>,
    /// `pooling_type`, numbered as `llama_pooling_type`. `4` is rank, which is how
    /// a reranker that reuses a generation architecture announces itself.
    pub pooling_type: Option<u64>,
    /// Whether the tensors include llama.cpp's `cls` classification head.
    ///
    /// The decisive signal for the BERT rerankers: bge-reranker-v2-m3 and bge-m3
    /// share an architecture, a name and a KV section, and differ only by the
    /// head, which shows up as `cls.weight` / `cls.output.*` tensors.
    pub cls_head: bool,
    /// `<arch>.nextn_predict_layers`, llama.cpp's `n_layer_nextn`.
    ///
    /// A positive count is how a model with a built-in MTP (NextN) head says so.
    pub nextn_layers: Option<u64>,
    /// Whether any tensor is named `…nextn…`, the fallback signal for a GGUF that
    /// carries the head without the key.
    pub nextn_tensors: bool,
    /// `<arch>.block_count`, the number of transformer layers.
    pub block_count: Option<u64>,
    /// `<arch>.attention.head_count`, the attention heads.
    pub head_count: Option<u64>,
    /// `<arch>.attention.head_count_kv`, the key/value heads.
    ///
    /// Absent on models without grouped-query attention, where the count is the
    /// attention head count.
    pub head_count_kv: Option<u64>,
    /// `<arch>.attention.key_length`, the width of one key (head dimension).
    ///
    /// Absent on most models, which leave it to be derived from the embedding
    /// width and the head count.
    pub key_length: Option<u64>,
    /// `<arch>.embedding_length`, the model's width.
    pub embedding_length: Option<u64>,
    /// `<arch>.full_attention_interval`, for hybrid attention models.
    ///
    /// Qwen3.6 keeps full attention only every N layers; the rest are linear
    /// attention and hold recurrent state instead of a growing KV cache. A KV
    /// estimate that counts every layer would be far too large.
    pub full_attention_interval: Option<u64>,
    /// `<arch>.expert_count`, present on mixture-of-experts models.
    pub expert_count: Option<u64>,
    /// Whether the file is a projector with an audio encoder.
    ///
    /// `clip.audio.*` (projector type, mel shape) or `clip.has_audio_encoder` is
    /// how an mmproj says it can hear. The text checkpoint behind an ASR bundle
    /// is an ordinary LLM, so this is the only header that tells the two apart.
    pub audio_encoder: bool,
    /// Whether the file is a projector with a vision encoder.
    pub vision_encoder: bool,
    /// Bytes of tensors llama.cpp reads lazily through the mmap instead of
    /// loading them into device memory.
    ///
    /// A `per_layer_token_embd.weight` above 4 GiB is flagged `TENSOR_READ_LAZY`
    /// by the architectures that have one (Qwen4's is ~11 GiB) and, with the
    /// default mmap load mode, its rows are prefetched from the file on demand
    /// — it stays in host memory even when every layer is offloaded. The
    /// checkpoint's byte total counts it, so a card-side budget has to subtract
    /// it first: counting it as weights was what made a 35B on a 24 GB card
    /// look like it filled the card and dropped the automatic context to the
    /// floor.
    pub lazy_weights_bytes: u64,
}

impl Probe {
    /// Bytes of KV cache one token of one sequence costs, when the header states
    /// the shape.
    ///
    /// This is what decides whether a context *fits*: the cache is the part of a
    /// load that scales with the context, and a model whose weights already fill
    /// a card has nothing left for it. Counting it beats guessing from the card's
    /// size, which is what let a 27B be handed a 32k cache on a 24 GiB card and
    /// spill onto the CPU.
    ///
    /// Assumes K and V at two bytes each, which is llama.cpp's default cache
    /// type. `None` when the header does not say enough — an encoder, or a
    /// model whose keys this reader does not know — and the caller falls back to
    /// its own estimate rather than treating the answer as zero.
    pub fn kv_bytes_per_token(&self) -> Option<u64> {
        let block_count = self.block_count.filter(|n| *n > 0)?;
        // Hybrid models keep a KV cache only on their full-attention layers.
        // `full_attention_interval = 4` means one full-attention layer every
        // four blocks; a missing key means every block is full attention.
        let interval = self.full_attention_interval.unwrap_or(1).max(1);
        let layers = if interval > 1 {
            block_count / interval + self.nextn_layers.unwrap_or(0)
        } else {
            block_count
        }
        .max(1);
        let kv_heads = self.head_count_kv.or(self.head_count).filter(|n| *n > 0)?;
        let head_dim = match self.key_length.filter(|n| *n > 0) {
            Some(n) => n,
            None => {
                let embd = self.embedding_length.filter(|n| *n > 0)?;
                let heads = self.head_count.filter(|n| *n > 0)?;
                embd / heads
            }
        };
        if head_dim == 0 {
            return None;
        }
        // K and V, two bytes per element each.
        Some(layers * kv_heads * head_dim * 2 * 2)
    }
}

impl Probe {
    /// Whether this model ships a multi-token-prediction head.
    ///
    /// llama.cpp loads it only when asked (`--load-mtp` / `--spec-type draft-mtp`),
    /// so without this the head sits in the file unused.
    pub fn has_mtp(&self) -> bool {
        self.nextn_layers.unwrap_or(0) > 0 || self.nextn_tensors
    }

    /// Whether this is a mixture-of-experts model.
    ///
    /// The expert count is in the header; a dense FFN has no such key. Used to
    /// decide whether moving expert tensors to the CPU is meaningful at all.
    pub fn is_moe(&self) -> bool {
        self.expert_count.unwrap_or(0) > 0
    }
    /// Pick the family, with the rules written down:
    ///
    /// * a ranking head, rank pooling, or a `cls` tensor makes it a reranker
    ///   whatever the architecture says — Qwen3 rerankers keep `qwen3` as their
    ///   architecture and mark themselves with `pooling_type = rank`, while
    ///   BERT rerankers only differ from their embedding siblings by the head;
    /// * known encoder architectures, and any architecture name that mentions
    ///   embeddings (gte lists `pooling_type` but keeps `qwen2` as its
    ///   architecture, so the name is what identifies it), are embedding models;
    /// * everything else generates text — an optimistic default, but the useful
    ///   one, since generation is the only class this app can actually run.
    pub fn classify(&self) -> ModelClass {
        const POOLING_RANK: u64 = 4;
        if self.rerank_heads.unwrap_or(0) > 0
            || self.pooling_type == Some(POOLING_RANK)
            || self.cls_head
        {
            return ModelClass::Rerank;
        }
        if let Some(arch) = self.architecture.as_deref() {
            let arch = arch.to_ascii_lowercase();
            // Speech synthesis has its own loader and its own input/output
            // shape, so it must not be offered to the chat engine. llama.cpp
            // names the Qwen3-TTS architecture `qwen3tts`; the suffix check
            // keeps the next audio family from silently landing in chat too.
            if arch.contains("tts") {
                return ModelClass::Tts;
            }
            if matches!(
                arch.as_str(),
                "bert" | "nomic-bert" | "jina-bert-v2" | "jina-bert-eot" | "t5encoder"
            ) || arch.contains("embed")
            {
                return ModelClass::Embedding;
            }
        }
        ModelClass::Llm
    }
}

/// Read the header facts from a file on disk.
pub fn probe(path: impl AsRef<Path>) -> Result<Probe, ProbeError> {
    let file = std::fs::File::open(path)?;
    read_header(BufReader::new(file))
}

/// Every metadata key in the header, in file order.
///
/// Diagnostic only: when a model lands in the wrong class, this is how you find
/// out what it *does* say about itself.
pub fn keys(path: impl AsRef<Path>) -> Result<Vec<String>, ProbeError> {
    let file = std::fs::File::open(path)?;
    let mut reader = BufReader::new(file);
    let (tensor_count, kv_count) = read_preamble(&mut reader)?;

    let mut keys = Vec::new();
    for _ in 0..kv_count {
        let key = read_string(&mut reader)?;
        let value_type = GgufType::from_u32(read_u32(&mut reader)?).ok_or(ProbeError::Malformed)?;
        keys.push(key);
        skip_value(&mut reader, value_type)?;
    }

    // Tensor descriptors follow the KV section, and the KV section is what the
    // skipping above lands us at the end of.
    let mut names = Vec::new();
    for _ in 0..tensor_count {
        let name = read_string(&mut reader)?;
        let n_dims = read_u32(&mut reader)?;
        for _ in 0..n_dims {
            read_u8x8(&mut reader)?;
        }
        read_u32(&mut reader)?; // ggml type
        read_u8x8(&mut reader)?; // offset
        names.push(format!("tensor {name}"));
    }
    keys.extend(names);
    Ok(keys)
}

/// One-call convenience for callers that only want the family.
///
/// Anything unreadable counts as a generation model — a corrupt GGUF is going to
/// fail loudly in the loader anyway, and `unknown` would give the UI nothing to do.
pub fn probe_class(path: impl AsRef<Path>) -> String {
    probe(path)
        .map(|p| p.classify().as_str().to_string())
        .unwrap_or_else(|_| ModelClass::Llm.as_str().to_string())
}

/// Consume magic, version and the two counts, leaving the reader at the first key.
///
/// Returns `(tensor_count, kv_count)`.
fn read_preamble<R: BufRead>(reader: &mut R) -> Result<(u64, u64), ProbeError> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(ProbeError::NotGguf);
    }
    let version = read_u32(reader)?;
    if version != 2 && version != 3 {
        return Err(ProbeError::Malformed);
    }
    let tensor_count = u64::from_le_bytes(read_u8x8(reader)?);
    let kv_count = u64::from_le_bytes(read_u8x8(reader)?);
    Ok((tensor_count, kv_count))
}

/// Stream the KV section, keeping only the keys this family decision needs.
///
/// The interesting keys sit near the front, and the tokenizer takes megabytes
/// later in the same list, so array values are seeked past instead of read.
fn read_header<R: BufRead + Seek>(mut reader: R) -> Result<Probe, ProbeError> {
    let (tensor_count, kv_count) = read_preamble(&mut reader)?;

    let mut found = Probe {
        architecture: None,
        name: None,
        context_length: None,
        rerank_heads: None,
        pooling_type: None,
        cls_head: false,
        nextn_layers: None,
        nextn_tensors: false,
        block_count: None,
        head_count: None,
        head_count_kv: None,
        key_length: None,
        embedding_length: None,
        full_attention_interval: None,
        expert_count: None,
        audio_encoder: false,
        vision_encoder: false,
        lazy_weights_bytes: 0,
    };

    for _ in 0..kv_count {
        let key = read_string(&mut reader)?;
        let value_type = GgufType::from_u32(read_u32(&mut reader)?).ok_or(ProbeError::Malformed)?;

        match (key.as_str(), value_type) {
            ("general.architecture", GgufType::String) => {
                found.architecture = Some(read_string(&mut reader)?);
            }
            ("general.name", GgufType::String) => {
                found.name = Some(read_string(&mut reader)?);
            }
            (key, GgufType::U32) if key.ends_with(".context_length") => {
                found.context_length = Some(u64::from(read_u32(&mut reader)?));
            }
            (key, GgufType::U64) if key.ends_with(".context_length") => {
                found.context_length = Some(u64::from_le_bytes(read_u8x8(&mut reader)?));
            }
            ("rerank.head_count", GgufType::U32) => {
                found.rerank_heads = Some(u64::from(read_u32(&mut reader)?));
            }
            (key, value_type)
                if key.starts_with("clip.audio.") || key == "clip.has_audio_encoder" =>
            {
                found.audio_encoder = true;
                skip_value(&mut reader, value_type)?;
            }
            (key, value_type)
                if key.starts_with("clip.vision.") || key == "clip.has_vision_encoder" =>
            {
                found.vision_encoder = true;
                skip_value(&mut reader, value_type)?;
            }
            ("rerank.head_count", GgufType::U64) => {
                found.rerank_heads = Some(u64::from_le_bytes(read_u8x8(&mut reader)?));
            }
            ("pooling_type", GgufType::U32) => {
                found.pooling_type = Some(u64::from(read_u32(&mut reader)?));
            }
            ("pooling_type", GgufType::U64) => {
                found.pooling_type = Some(u64::from_le_bytes(read_u8x8(&mut reader)?));
            }
            // The key is prefixed with the architecture, so match on the suffix.
            (key, GgufType::U32) if key.ends_with(".nextn_predict_layers") => {
                found.nextn_layers = Some(u64::from(read_u32(&mut reader)?));
            }
            (key, GgufType::U64) if key.ends_with(".nextn_predict_layers") => {
                found.nextn_layers = Some(u64::from_le_bytes(read_u8x8(&mut reader)?));
            }
            // The shape of the KV cache, for callers that have to know whether a
            // context fits. Same suffix trick: the architecture is the prefix.
            (key, GgufType::U32) if key.ends_with(".block_count") => {
                found.block_count = Some(u64::from(read_u32(&mut reader)?));
            }
            (key, GgufType::U64) if key.ends_with(".block_count") => {
                found.block_count = Some(u64::from_le_bytes(read_u8x8(&mut reader)?));
            }
            (key, GgufType::U32) if key.ends_with(".attention.head_count_kv") => {
                found.head_count_kv = Some(u64::from(read_u32(&mut reader)?));
            }
            (key, GgufType::U64) if key.ends_with(".attention.head_count_kv") => {
                found.head_count_kv = Some(u64::from_le_bytes(read_u8x8(&mut reader)?));
            }
            (key, GgufType::U32) if key.ends_with(".attention.head_count") => {
                found.head_count = Some(u64::from(read_u32(&mut reader)?));
            }
            (key, GgufType::U64) if key.ends_with(".attention.head_count") => {
                found.head_count = Some(u64::from_le_bytes(read_u8x8(&mut reader)?));
            }
            (key, GgufType::U32) if key.ends_with(".attention.key_length") => {
                found.key_length = Some(u64::from(read_u32(&mut reader)?));
            }
            (key, GgufType::U64) if key.ends_with(".attention.key_length") => {
                found.key_length = Some(u64::from_le_bytes(read_u8x8(&mut reader)?));
            }
            (key, GgufType::U32) if key.ends_with(".embedding_length") => {
                found.embedding_length = Some(u64::from(read_u32(&mut reader)?));
            }
            (key, GgufType::U64) if key.ends_with(".embedding_length") => {
                found.embedding_length = Some(u64::from_le_bytes(read_u8x8(&mut reader)?));
            }
            (key, GgufType::U32) if key.ends_with(".expert_count") => {
                found.expert_count = Some(u64::from(read_u32(&mut reader)?));
            }
            (key, GgufType::U64) if key.ends_with(".expert_count") => {
                found.expert_count = Some(u64::from_le_bytes(read_u8x8(&mut reader)?));
            }
            (key, GgufType::U32) if key.ends_with(".full_attention_interval") => {
                found.full_attention_interval = Some(u64::from(read_u32(&mut reader)?));
            }
            (key, GgufType::U64) if key.ends_with(".full_attention_interval") => {
                found.full_attention_interval = Some(u64::from_le_bytes(read_u8x8(&mut reader)?));
            }
            (_, value_type) => skip_value(&mut reader, value_type)?,
        }
    }

    let (cls_head, nextn, lazy_bytes) = scan_tensors(&mut reader, tensor_count)?;
    found.cls_head = cls_head;
    found.nextn_tensors = nextn;
    found.lazy_weights_bytes = lazy_bytes;
    Ok(found)
}

/// llama.cpp's threshold for automatic lazy reading (`lazy_read::auto_min_size`).
const LAZY_READ_MIN_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Block size and block byte size of a ggml tensor type, mirroring
/// `ggml_blck_size` / `ggml_type_size`. `None` for a type this reader does not
/// know (removed types, or ones added after it was written).
fn ggml_type_layout(ggml_type: u32) -> Option<(u64, u64)> {
    Some(match ggml_type {
        0 => (1, 4),      // f32
        1 => (1, 2),      // f16
        2 => (32, 18),    // q4_0
        3 => (32, 20),    // q4_1
        6 => (32, 22),    // q5_0
        7 => (32, 24),    // q5_1
        8 => (32, 34),    // q8_0
        9 => (32, 36),    // q8_1
        10 => (256, 84),  // q2_K
        11 => (256, 110), // q3_K
        12 => (256, 144), // q4_K
        13 => (256, 176), // q5_K
        14 => (256, 210), // q6_K
        15 => (256, 292), // q8_K
        16 => (256, 66),  // iq2_xxs
        17 => (256, 74),  // iq2_xs
        18 => (256, 98),  // iq3_xxs
        19 => (256, 50),  // iq1_s
        20 => (32, 18),   // iq4_nl
        21 => (256, 110), // iq3_s
        22 => (256, 82),  // iq2_s
        23 => (256, 136), // iq4_xs
        24 => (1, 1),     // i8
        25 => (1, 2),     // i16
        26 => (1, 4),     // i32
        27 => (1, 8),     // i64
        28 => (1, 8),     // f64
        29 => (256, 56),  // iq1_m
        30 => (1, 2),     // bf16
        34 => (256, 54),  // tq1_0
        35 => (256, 66),  // tq2_0
        39 => (32, 17),   // mxfp4
        40 => (64, 36),   // nvfp4
        41 => (128, 18),  // q1_0
        42 => (64, 18),   // q2_0
        43 => (1, 1),     // f8_e4m3
        _ => return None,
    })
}

/// Byte size of one tensor, the way `ggml_nbytes` computes it: the first row is
/// `ggml_row_size(type, ne[0])` and that is multiplied by the remaining extents.
fn tensor_bytes(ggml_type: u32, dims: &[u64]) -> Option<u64> {
    let (blck, size) = ggml_type_layout(ggml_type)?;
    let first = *dims.first()?;
    if blck == 0 || first % blck != 0 {
        return None;
    }
    let mut total = (first / blck) * size;
    for &d in &dims[1..] {
        total = total.checked_mul(d)?;
    }
    Some(total)
}

/// Walk the tensor descriptors looking for llama.cpp's classification head,
/// the MTP fallback signal, and tensors that will be read lazily.
///
/// The head is what separates a BERT reranker from the embedding model it shares
/// everything else with, and it is not in the KV section, so this is the only
/// place the distinction exists.
fn scan_tensors<R: BufRead + Seek>(
    reader: &mut R,
    tensor_count: u64,
) -> Result<(bool, bool, u64), ProbeError> {
    let mut cls = false;
    let mut nextn = false;
    let mut lazy_bytes = 0u64;
    for _ in 0..tensor_count {
        let name = read_string(reader)?;
        if name == "cls" || name.starts_with("cls.") {
            cls = true;
        }
        // llama.cpp names the MTP head `nextn`; a few converters write `mtp`.
        // Anchored, not a bare substring: "mtp" inside an unrelated tensor name
        // must not read as a built-in head.
        let mtp_head = name.starts_with("mtp.")
            || name.contains(".mtp.")
            || name.ends_with(".mtp")
            || name.contains("nextn");
        if mtp_head {
            nextn = true;
        }
        let n_dims = read_u32(reader)?;
        let mut dims = [0u64; 4];
        for d in 0..n_dims {
            let dim = u64::from_le_bytes(read_u8x8(reader)?);
            if (d as usize) < dims.len() {
                dims[d as usize] = dim;
            }
        }
        let ggml_type = read_u32(reader)?;
        read_u8x8(reader)?; // offset
                            // Only llama.cpp's `TENSOR_READ_LAZY` tensors take the lazy path, and
                            // the only one any architecture marks that way is the per-layer token
                            // embedding; in `LLAMA_LAZY_MODE_AUTO` it is lazy only above 4 GiB.
        if name == "per_layer_token_embd.weight" {
            let used = &dims[..(n_dims as usize).min(dims.len())];
            if let Some(bytes) = tensor_bytes(ggml_type, used) {
                if bytes > LAZY_READ_MIN_BYTES {
                    lazy_bytes = lazy_bytes.saturating_add(bytes);
                }
            }
        }
    }
    Ok((cls, nextn, lazy_bytes))
}

fn read_u32<R: BufRead>(reader: &mut R) -> Result<u32, ProbeError> {
    let mut b = [0u8; 4];
    reader
        .read_exact(&mut b)
        .map_err(|_| ProbeError::Truncated)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u8x8<R: BufRead>(reader: &mut R) -> Result<[u8; 8], ProbeError> {
    let mut b = [0u8; 8];
    reader
        .read_exact(&mut b)
        .map_err(|_| ProbeError::Truncated)?;
    Ok(b)
}

/// A header string with a length prefix, rejected when absurdly long.
fn read_string<R: BufRead>(reader: &mut R) -> Result<String, ProbeError> {
    let len = u64::from_le_bytes(read_u8x8(reader)?);
    // No GGUF header string is ever a megabyte; refusing here keeps a corrupt
    // length from making this crate allocate absurdly.
    if len > 1 << 16 {
        return Err(ProbeError::Malformed);
    }
    let mut bytes = vec![0u8; len as usize];
    reader
        .read_exact(&mut bytes)
        .map_err(|_| ProbeError::Truncated)?;
    String::from_utf8(bytes).map_err(|_| ProbeError::Malformed)
}

fn skip_value<R: BufRead + Seek>(reader: &mut R, value_type: GgufType) -> Result<(), ProbeError> {
    // Reborrow once so nested calls pass `&mut R` itself, not a new layer of it —
    // `&mut &mut R` also satisfies the bounds and would recurse types forever.
    let reader = &mut *reader;
    match value_type {
        GgufType::String => {
            read_string(reader)?;
        }
        GgufType::Array => {
            let elem_type = GgufType::from_u32(read_u32(reader)?).ok_or(ProbeError::Malformed)?;
            let count = u64::from_le_bytes(read_u8x8(reader)?);
            if let Some(width) = elem_type.scalar_size() {
                let bytes = count
                    .checked_mul(width)
                    .filter(|b| *b <= i64::MAX as u64)
                    .ok_or(ProbeError::Malformed)?;
                reader
                    .seek(SeekFrom::Current(bytes as i64))
                    .map_err(|_| ProbeError::Truncated)?;
            } else {
                for _ in 0..count {
                    skip_value(reader, elem_type)?;
                }
            }
        }
        scalar => {
            let width = scalar
                .scalar_size()
                .expect("matched a non-array, non-string");
            reader
                .seek(SeekFrom::Current(width as i64))
                .map_err(|_| ProbeError::Truncated)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
