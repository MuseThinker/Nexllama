pub mod engine;
pub mod error;
pub mod fit;
pub mod hwprofile;
pub mod promptcache;
pub mod sampler;
pub mod tune;
pub mod types;

pub use engine::{
    audio_projector_beside, AsrOptions, AsrResult, EmbedResult, Engine, EngineHandle, EngineInfo,
    FlashAttn, KvCacheType, LoadConfig, LoadEvent, LoadMode, LoraAdapter, RerankResult,
};
pub use error::{InferError, Result};
pub use fit::{checkpoint_bytes, FitReport, ModelFootprint};
pub use hwprofile::{GpuInfo, HardwareProfile};
pub use sampler::{SamplerParams, MAX_DRAFT, MAX_NGRAM, MAX_TOKENS};
pub use types::{ChatMsg, GenStats};

/// What kind of model a checkpoint is, as the string the API reports.
///
/// Read from the GGUF header, so it costs a metadata pass rather than a load —
/// which is what makes it usable *before* a model is loaded, to decide how it
/// should be treated. A file that cannot be read classifies as a generation
/// model: that is the class a chat route wants, so a wrong guess here costs a
/// routing decision rather than data.
pub fn model_class_of(path: &std::path::Path) -> &'static str {
    gguf_probe::probe(path)
        .map(|probed| probed.classify().as_str())
        .unwrap_or("llm")
}

/// Whether a checkpoint is a mixture-of-experts model.
///
/// Only these have `ffn_*_exps` tensors for the CPU-expert fallback to match.
pub fn is_moe(path: &std::path::Path) -> bool {
    gguf_probe::probe(path)
        .map(|probed| probed.is_moe())
        .unwrap_or(false)
}

/// Whether a checkpoint ships llama.cpp's multi-token-prediction (NextN) head.
pub fn has_mtp(path: &std::path::Path) -> bool {
    gguf_probe::probe(path)
        .map(|probed| probed.has_mtp())
        .unwrap_or(false)
}

/// Whether a projector carries an audio encoder.
///
/// The text checkpoint in an ASR bundle is an ordinary LLM, so the projector is
/// the only file that says the pair can hear. Read from the header, before any
/// load, which is what lets the library group it as speech recognition.
pub fn mmproj_has_audio(path: &std::path::Path) -> bool {
    gguf_probe::probe(path)
        .map(|probed| probed.audio_encoder)
        .unwrap_or(false)
}

/// Whether this projector can see, read from its header.
///
/// The counterpart of [`mmproj_has_audio`]: a bundle is described by the file
/// beside it, not by the model weights, and that is true before any load.
pub fn mmproj_has_vision(path: &std::path::Path) -> bool {
    gguf_probe::probe(path)
        .map(|probed| probed.vision_encoder)
        .unwrap_or(false)
}

/// The class that decides an automatic context size.
///
/// A speech-recognition bundle's text weights are an ordinary LLM; the
/// audio-only projector that travels with them is what makes the pair an ASR
/// model. Sizing it on the LLM ladder would hand a transcription model 32k-64k
/// of KV cache it never fills. Embedding, rerank and TTS keep their own class.
pub fn context_class_of(path: &std::path::Path, mmproj: Option<&std::path::Path>) -> &'static str {
    let class = model_class_of(path);
    if class != "llm" {
        return class;
    }
    let audio_only = match mmproj {
        Some(projector) => mmproj_has_audio(projector) && !mmproj_has_vision(projector),
        None => audio_projector_beside(path)
            .as_deref()
            .is_some_and(|projector| mmproj_has_audio(projector) && !mmproj_has_vision(projector)),
    };
    if audio_only {
        "asr"
    } else {
        "llm"
    }
}

/// Transformer layer count, when the GGUF header states it.
pub fn layer_count(path: &std::path::Path) -> Option<u32> {
    gguf_probe::probe(path)
        .ok()
        .and_then(|probed| probed.block_count)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n > 0)
}

/// Bytes of KV cache one token costs, when the header states the shape.
pub fn kv_bytes_per_token(path: &std::path::Path) -> Option<u64> {
    gguf_probe::probe(path)
        .ok()
        .and_then(|probed| probed.kv_bytes_per_token())
}

/// The micro-batch an encoder context is built with.
///
/// An encoder decodes a whole sequence in one batch, so the micro-batch has to
/// be able to hold it: llama.cpp asserts rather than splitting, and a failing
/// assertion takes the process with it. `n_ubatch` therefore never sits below
/// `n_ctx` here, and is never raised above a value the caller already chose.
pub fn encoder_ubatch(n_ubatch: u32, n_ctx: u32) -> u32 {
    n_ubatch.max(n_ctx)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An encoder is fed whole sequences, and llama.cpp asserts
    /// `n_ubatch >= n_tokens` instead of splitting one. The generation default
    /// of 512 is smaller than a 512-token context, so an encoder loaded with
    /// those defaults died on the first embed with a ggml assertion — the
    /// process went with it, and the caller saw the service vanish.
    #[test]
    fn an_encoder_micro_batch_never_undercuts_its_context() {
        assert_eq!(encoder_ubatch(512, 512), 512);
        assert_eq!(encoder_ubatch(512, 2048), 2048);
        // A micro-batch already larger than the context is left alone: raising
        // anything would cost memory for no gain.
        assert_eq!(encoder_ubatch(1024, 512), 1024);
        assert_eq!(encoder_ubatch(0, 0), 0);
    }

    #[test]
    fn draft_is_clamped_by_context_and_batch() {
        // Plenty of room: the drafter's own limit wins.
        assert_eq!(engine::draft_len(8, 100, 8, 2048), 8);
        // The context only has room for the anchor plus two drafts.
        assert_eq!(engine::draft_len(8, 2, 8, 2048), 2);
        // A batch of one cannot hold the anchor and a draft at all.
        assert_eq!(engine::draft_len(8, 100, 8, 1), 0);
        // Never more than the drafter produced.
        assert_eq!(engine::draft_len(3, 100, 8, 2048), 3);
    }

    #[test]
    fn draft_acceptance_is_none_without_drafts() {
        let stats = GenStats {
            draft_tokens: 0,
            accepted_draft_tokens: 0,
            ..Default::default()
        };
        assert_eq!(stats.draft_acceptance(), None);

        let stats = GenStats {
            draft_tokens: 8,
            accepted_draft_tokens: 6,
            ..Default::default()
        };
        assert_eq!(stats.draft_acceptance(), Some(0.75));
    }

    #[test]
    fn speculative_params_default_off() {
        let p = SamplerParams::default();
        assert!(!p.speculative, "speculative decoding must be opt-in");
        assert_eq!((p.ngram_n, p.ngram_m), (4, 8));
    }

    #[test]
    fn ngram_model_drafts_what_it_learned() {
        use engine::NgramModel;
        use llama_cpp_4::token::LlamaToken;

        let toks = |v: &[i32]| -> Vec<LlamaToken> { v.iter().copied().map(LlamaToken).collect() };

        let mut model = NgramModel::default();
        // 1 2 3 4 1 2 3 4, three times over, so the counts are unambiguous.
        model.learn(&toks(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]), 2);

        assert_eq!(
            model.draft(&toks(&[9, 1, 2]), 2),
            toks(&[3, 4]),
            "should continue the learned pattern"
        );
        assert_eq!(
            model.draft(&toks(&[9, 1, 2]), 4),
            toks(&[3, 4, 1, 2]),
            "the draft keeps extending while the pattern holds"
        );
        assert!(
            model.draft(&toks(&[7, 7]), 4).is_empty(),
            "an unknown context must not be guessed at"
        );
        assert!(
            model.draft(&toks(&[1]), 4).is_empty(),
            "history shorter than the order cannot be looked up"
        );
    }

    #[test]
    fn ngram_model_picks_the_usual_continuation() {
        use engine::NgramModel;
        use llama_cpp_4::token::LlamaToken;

        let toks = |v: &[i32]| -> Vec<LlamaToken> { v.iter().copied().map(LlamaToken).collect() };

        let mut model = NgramModel::default();
        // "1 -> 2" happens twice, "1 -> 9" once.
        model.learn(&toks(&[1, 2, 5, 1, 2, 6, 1, 9]), 1);
        assert_eq!(model.draft(&toks(&[1]), 1), toks(&[2]));
    }

    #[test]
    fn changing_the_order_invalidates_the_table() {
        use engine::NgramModel;
        use llama_cpp_4::token::LlamaToken;

        let toks = |v: &[i32]| -> Vec<LlamaToken> { v.iter().copied().map(LlamaToken).collect() };

        let mut model = NgramModel::default();
        model.learn(&toks(&[1, 2, 3, 4]), 2);
        assert!(model.contexts() > 0);
        model.learn(&toks(&[1, 2, 3, 4]), 3);
        assert_eq!(model.order, 3);
        assert!(model.draft(&toks(&[1, 2]), 2).is_empty());
    }

    #[test]
    fn draft_cache_survives_a_reload() {
        use engine::DraftCache;
        use llama_cpp_4::token::LlamaToken;

        let toks = |v: &[i32]| -> Vec<LlamaToken> { v.iter().copied().map(LlamaToken).collect() };
        let dir = std::env::temp_dir().join("nexllama-cache-test");
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("ngram.json");

        let mut first = DraftCache::load(Some(path.clone()));
        assert!(
            first.draft(&toks(&[1, 2]), 2, 4).is_empty(),
            "nothing has been learned yet"
        );
        first.learn(&toks(&[1, 2, 3, 4, 1, 2, 3, 4]), 2);
        assert!(first.contexts() > 0, "learning should record n-grams");
        assert!(path.exists(), "the table should be written to disk");
        let learned = first.contexts();
        drop(first);

        let second = DraftCache::load(Some(path.clone()));
        assert_eq!(
            second.contexts(),
            learned,
            "a reload should recover the table"
        );
        assert_eq!(
            second.draft(&toks(&[8, 1, 2]), 2, 2),
            toks(&[3, 4]),
            "a reloaded table should still draft"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_corrupt_cache_file_is_ignored() {
        use engine::DraftCache;

        let dir = std::env::temp_dir().join("nexllama-cache-corrupt");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ngram.json");
        std::fs::write(&path, b"{not json").unwrap();

        let cache = DraftCache::load(Some(path));
        assert_eq!(
            cache.contexts(),
            0,
            "a bad file should start empty, not fail"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
