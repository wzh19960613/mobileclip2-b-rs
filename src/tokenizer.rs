//! CLIP BPE tokenizer wrapper.
//!
//! The MobileCLIP2 text encoder consumes already-tokenized ids. The tokenizer
//! itself is not shipped inside `mobileclip2_b.ts`, so this module loads a
//! standard CLIP BPE `tokenizer.json` (HF format) via the `tokenizers` crate
//! and pads/truncates each sequence to the encoder's context length.

use candle_core::Tensor;

use crate::Result;
use crate::config::Config;

/// Standard Ultralytics `get_text_pe` prompt template for MobileCLIP2.
pub const DEFAULT_PROMPT_TEMPLATE: &str = "a photo of a {}, a type of object";

/// CLIP BPE tokenizer bound to a fixed context length.
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    context_length: usize,
}

impl Tokenizer {
    /// Loads a CLIP BPE `tokenizer.json` from `path` and configures padding
    /// and truncation to the encoder's context length.
    pub fn from_file(path: impl AsRef<std::path::Path>, config: &Config) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path.as_ref())?;
        Self::new(inner, config)
    }

    /// Builds a [`Tokenizer`] from the raw bytes of a `tokenizer.json` file
    /// (HF format), configuring padding/truncation to the encoder's context
    /// length.
    ///
    /// This is the in-memory counterpart to [`Self::from_file`]: useful when the
    /// tokenizer is already loaded into memory (e.g. embedded with
    /// `include_bytes!`, fetched over the network, or decompressed from an
    /// archive) and avoids the extra file read.
    pub fn from_bytes(bytes: impl AsRef<[u8]>, config: &Config) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_bytes(bytes.as_ref())?;
        Self::new(inner, config)
    }

    /// Builds a [`Tokenizer`] from an already-loaded HF `Tokenizer`,
    /// configuring padding/truncation to the encoder's context length.
    pub fn new(mut inner: tokenizers::Tokenizer, config: &Config) -> Result<Self> {
        use tokenizers::{PaddingDirection, PaddingParams, PaddingStrategy, TruncationParams};

        let padding = PaddingParams {
            strategy: PaddingStrategy::Fixed(config.context_length),
            direction: PaddingDirection::Right,
            pad_to_multiple_of: None,
            pad_id: 0,
            pad_token: "<|endoftext|>".to_string(),
            pad_type_id: 0,
        };
        inner.with_truncation(Some(TruncationParams {
            max_length: config.context_length,
            ..Default::default()
        }))?;
        inner.with_padding(Some(padding));
        Ok(Self {
            inner,
            context_length: config.context_length,
        })
    }

    /// Tokenizes a batch of raw strings (no prompt template) into a
    /// `[batch, context_length]` U32 tensor on the CPU.
    pub fn encode_batch(&self, texts: &[&str]) -> Result<Tensor> {
        let inputs = texts.iter().map(|t| t.to_string()).collect::<Vec<_>>();
        let encodings = self.inner.encode_batch(inputs, true)?;
        let flat: Vec<u32> = encodings
            .iter()
            .flat_map(|enc| {
                let ids = enc.get_ids();
                ids.iter().copied()
            })
            .collect();
        Ok(Tensor::from_vec(
            flat,
            (texts.len(), self.context_length),
            &candle_core::Device::Cpu,
        )?)
    }

    /// Applies a prompt template and tokenizes the batch.
    ///
    /// Each input string has its first `{}` substituted with the template
    /// (e.g. `"a photo of {}."`). For raw class-name encoding matching the
    /// official `get_text_pe`, use [`Self::encode_batch`] instead.
    pub fn encode_prompted(&self, texts: &[&str], template: &str) -> Result<Tensor> {
        let prompted = texts
            .iter()
            .map(|t| template.replacen("{}", t, 1))
            .collect::<Vec<_>>();
        let refs = prompted.iter().map(|s| s.as_str()).collect::<Vec<_>>();
        self.encode_batch(&refs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_prompted_substitutes_first_placeholder() {
        // Smoke test: building a Tokenizer requires a tokenizer.json file, so
        // this only exercises the string substitution path it relies on.
        let prompted: Vec<String> = ["person", "car"]
            .iter()
            .map(|t| "a photo of a {}, a type of object".replacen("{}", t, 1))
            .collect();
        assert_eq!(prompted[0], "a photo of a person, a type of object");
        assert_eq!(prompted[1], "a photo of a car, a type of object");
    }

    /// Verifies `from_bytes` loads the same tokenizer as `from_file`.
    ///
    /// Marked `#[ignore]` because it needs `tokenizer.min.json` on disk; run
    /// explicitly with `cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn from_bytes_matches_from_file() {
        let path = "tokenizer.min.json";
        let bytes = std::fs::read(path).expect("tokenizer.min.json must be present");

        let config = Config::default();
        let from_file = Tokenizer::from_file(path, &config).expect("from_file");
        let from_bytes = Tokenizer::from_bytes(&bytes, &config).expect("from_bytes");

        let texts = ["person", "a photo of a car"];
        let ids_file = from_file
            .encode_batch(&texts)
            .expect("encode_batch via from_file")
            .flatten_all()
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        let ids_bytes = from_bytes
            .encode_batch(&texts)
            .expect("encode_batch via from_bytes")
            .flatten_all()
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(ids_file, ids_bytes, "from_bytes must match from_file");

        // CLIP BOS / person / EOS = [49406, 2533, 49407, ...pad...]
        assert_eq!(ids_bytes[0], 49406, "BOS token id");
        assert_eq!(ids_bytes[1], 2533, "person token id");
        assert_eq!(ids_bytes[2], 49407, "EOS token id");
    }
}
