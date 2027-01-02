//! FastEmbed-based cross-encoder reranker (ms-marco-MiniLM-L-6-v2).
//!
//! Loads a local ONNX model + tokenizer bundle via the `fastembed` crate and
//! produces relevance scores for query-document pairs. This implementation never
//! downloads model assets; it expects the model files to be present on disk and
//! returns a clear error when they are missing.
//!
//! Requires the `fastembed-reranker` feature flag.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use fastembed::{RerankInitOptionsUserDefined, TextRerank, UserDefinedRerankingModel};
use frankensearch_core::{RerankDocument, RerankScore, SearchError, SearchResult, SyncRerank};

const MODEL_ID: &str = "ms-marco-minilm-l6-v2";
const MODEL_DIR_NAME: &str = "ms-marco-MiniLM-L-6-v2";
const RERANKER_ID: &str = "ms-marco-minilm-l6-v2";

const MODEL_FILE: &str = "model.onnx";
const TOKENIZER_JSON: &str = "tokenizer.json";
const CONFIG_JSON: &str = "config.json";
const SPECIAL_TOKENS_JSON: &str = "special_tokens_map.json";
const TOKENIZER_CONFIG_JSON: &str = "tokenizer_config.json";

/// FastEmbed-backed cross-encoder reranker using ms-marco-MiniLM-L-6-v2.
///
/// This reranker uses a cross-encoder model that processes query-document pairs
/// simultaneously, providing more accurate relevance scores than bi-encoder similarity.
/// The MiniLM-L-6-v2 model is optimized for fast inference on CPU.
pub struct FastEmbedReranker {
    model: Mutex<TextRerank>,
    id: String,
    model_id: String,
}

impl FastEmbedReranker {
    /// Stable reranker identifier for ms-marco-MiniLM-L-6-v2.
    #[must_use]
    pub fn reranker_id_static() -> &'static str {
        RERANKER_ID
    }

    /// Stable model identifier for ms-marco-MiniLM-L-6-v2.
    #[must_use]
    pub fn model_id_static() -> &'static str {
        MODEL_ID
    }

    /// Required model files for the reranker (must all exist locally).
    #[must_use]
    pub fn required_model_files() -> &'static [&'static str] {
        &[
            MODEL_FILE,
            TOKENIZER_JSON,
            CONFIG_JSON,
            SPECIAL_TOKENS_JSON,
            TOKENIZER_CONFIG_JSON,
        ]
    }

    /// Default model directory relative to a data directory.
    #[must_use]
    pub fn default_model_dir(data_dir: &Path) -> PathBuf {
        data_dir.join("models").join(MODEL_DIR_NAME)
    }

    /// Load the reranker model + tokenizer from a local directory.
    ///
    /// This never downloads; it returns an error if any required file is missing.
    ///
    /// # Errors
    ///
    /// Returns [`SearchError::RerankFailed`] when the directory or a required
    /// model file is missing, unreadable, or rejected by `fastembed`.
    pub fn load_from_dir(model_dir: &Path) -> SearchResult<Self> {
        if !model_dir.is_dir() {
            return Err(SearchError::RerankFailed {
                model: RERANKER_ID.to_string(),
                source: format!(
                    "reranker model directory not found: {}",
                    model_dir.display()
                )
                .into(),
            });
        }

        let required = Self::required_model_files();
        let mut missing = Vec::new();
        for name in required {
            let path = model_dir.join(name);
            if !path.is_file() {
                missing.push(*name);
            }
        }
        if !missing.is_empty() {
            return Err(SearchError::RerankFailed {
                model: RERANKER_ID.to_string(),
                source: format!(
                    "reranker model files missing in {}: {}",
                    model_dir.display(),
                    missing.join(", ")
                )
                .into(),
            });
        }

        let model_file = Self::read_required(&model_dir.join(MODEL_FILE), MODEL_FILE)?;
        let tokenizer_file = Self::read_required(&model_dir.join(TOKENIZER_JSON), TOKENIZER_JSON)?;
        let config_file = Self::read_required(&model_dir.join(CONFIG_JSON), CONFIG_JSON)?;
        let special_tokens_map_file =
            Self::read_required(&model_dir.join(SPECIAL_TOKENS_JSON), SPECIAL_TOKENS_JSON)?;
        let tokenizer_config_file = Self::read_required(
            &model_dir.join(TOKENIZER_CONFIG_JSON),
            TOKENIZER_CONFIG_JSON,
        )?;

        let tokenizer_files = fastembed::TokenizerFiles {
            tokenizer_file,
            config_file,
            special_tokens_map_file,
            tokenizer_config_file,
        };

        let model = UserDefinedRerankingModel::new(model_file, tokenizer_files);
        let init_options = RerankInitOptionsUserDefined::default();

        let model = TextRerank::try_new_from_user_defined(model, init_options).map_err(|e| {
            SearchError::RerankFailed {
                model: RERANKER_ID.to_string(),
                source: format!("fastembed reranker init failed: {e}").into(),
            }
        })?;

        Ok(Self {
            model: Mutex::new(model),
            id: RERANKER_ID.to_string(),
            model_id: MODEL_ID.to_string(),
        })
    }

    /// Stable model identifier for compatibility checks.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    fn read_required(path: &Path, label: &str) -> SearchResult<Vec<u8>> {
        fs::read(path).map_err(|e| SearchError::RerankFailed {
            model: RERANKER_ID.to_string(),
            source: format!("unable to read {label} at {}: {e}", path.display()).into(),
        })
    }
}

impl SyncRerank for FastEmbedReranker {
    fn rerank_sync(
        &self,
        query: &str,
        documents: &[RerankDocument],
    ) -> SearchResult<Vec<RerankScore>> {
        if query.is_empty() {
            return Err(SearchError::RerankFailed {
                model: self.id.clone(),
                source: "empty query".into(),
            });
        }
        if documents.is_empty() {
            return Err(SearchError::RerankFailed {
                model: self.id.clone(),
                source: "empty documents list".into(),
            });
        }
        for (i, doc) in documents.iter().enumerate() {
            if doc.text.is_empty() {
                return Err(SearchError::RerankFailed {
                    model: self.id.clone(),
                    source: format!("empty document at index {i}").into(),
                });
            }
        }

        #[allow(unused_mut)]
        let mut model = self.model.lock().map_err(|_| SearchError::RerankFailed {
            model: self.id.clone(),
            source: "fastembed reranker lock poisoned".into(),
        })?;

        // Convert to Vec<String> for fastembed API
        let doc_strings: Vec<String> = documents.iter().map(|d| d.text.clone()).collect();

        // FastEmbed's rerank returns Vec<RerankResult> with index and score
        let rerank_results = model
            .rerank(query.to_string(), doc_strings, false, None)
            .map_err(|e| SearchError::RerankFailed {
                model: self.id.clone(),
                source: format!("fastembed rerank failed: {e}").into(),
            })?;
        drop(model);

        validate_rerank_results(
            &self.id,
            documents,
            rerank_results
                .into_iter()
                .map(|result| (result.index, result.score)),
        )
    }

    fn id(&self) -> &str {
        &self.id
    }

    fn model_name(&self) -> &str {
        &self.model_id
    }

    fn is_available(&self) -> bool {
        true // If we got this far, the model is loaded
    }
}

fn validate_rerank_results(
    model_id: &str,
    documents: &[RerankDocument],
    results: impl ExactSizeIterator<Item = (usize, f32)>,
) -> SearchResult<Vec<RerankScore>> {
    let invalid = |reason: String| SearchError::RerankFailed {
        model: model_id.to_owned(),
        source: reason.into(),
    };
    if results.len() != documents.len() {
        return Err(invalid(format!(
            "fastembed returned {} scores for {} documents",
            results.len(),
            documents.len()
        )));
    }
    let mut scores: Vec<RerankScore> = documents
        .iter()
        .enumerate()
        .map(|(index, doc)| RerankScore {
            doc_id: doc.doc_id.clone(),
            score: 0.0,
            original_rank: index,
            raw_logit: None,
        })
        .collect();
    let mut seen = vec![false; documents.len()];
    for (index, score) in results {
        if index >= scores.len() {
            return Err(invalid(format!(
                "fastembed returned out-of-range index {index}"
            )));
        }
        if seen[index] {
            return Err(invalid(format!(
                "fastembed returned duplicate index {index}"
            )));
        }
        if !score.is_finite() {
            return Err(invalid(format!(
                "fastembed returned non-finite score at index {index}"
            )));
        }
        seen[index] = true;
        scores[index].score = score;
    }
    if seen.iter().any(|&present| !present) {
        return Err(invalid("fastembed omitted a document score".to_owned()));
    }
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn documents() -> [RerankDocument; 2] {
        [
            RerankDocument {
                doc_id: "first".to_owned(),
                text: "first text".to_owned(),
            },
            RerankDocument {
                doc_id: "second".to_owned(),
                text: "second text".to_owned(),
            },
        ]
    }

    #[test]
    fn fastembed_scores_require_a_complete_finite_permutation() {
        for results in [
            vec![(0, 0.5)],
            vec![(0, 0.5), (1, 0.3), (0, 0.2)],
            vec![(0, 0.5), (0, 0.3)],
            vec![(0, 0.5), (2, 0.3)],
            vec![(0, f32::NAN), (1, 0.3)],
            vec![(0, 0.5), (1, f32::INFINITY)],
            vec![(0, f32::NEG_INFINITY), (1, 0.3)],
        ] {
            assert!(matches!(
                validate_rerank_results(RERANKER_ID, &documents(), results.into_iter()),
                Err(SearchError::RerankFailed { .. })
            ));
        }
    }

    #[test]
    fn fastembed_scores_restore_original_document_order() {
        let scores = validate_rerank_results(
            RERANKER_ID,
            &documents(),
            [(1, 0.75), (0, 0.25)].into_iter(),
        )
        .expect("complete out-of-order scores");
        assert_eq!(scores[0].doc_id, "first");
        assert_eq!(scores[0].original_rank, 0);
        assert_eq!(scores[0].score.to_bits(), 0.25_f32.to_bits());
        assert_eq!(scores[1].doc_id, "second");
        assert_eq!(scores[1].original_rank, 1);
        assert_eq!(scores[1].score.to_bits(), 0.75_f32.to_bits());
    }

    #[test]
    fn reranker_missing_files_returns_error() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let result = FastEmbedReranker::load_from_dir(tmp.path());
        assert!(matches!(
            result,
            Err(SearchError::RerankFailed { model, source })
                if model == RERANKER_ID && source.to_string().contains("model files missing")
        ));
    }

    #[test]
    fn reranker_required_files() {
        let files = FastEmbedReranker::required_model_files();
        assert!(files.contains(&"model.onnx"));
        assert!(files.contains(&"tokenizer.json"));
        assert!(files.contains(&"config.json"));
    }
}

#[cfg(test)]
mod n96_index_validation_tests {
    use super::*;

    #[test]
    fn n96_fs_085_first_out_of_range_index_is_a_typed_failure() {
        let docs = [RerankDocument {
            doc_id: "one".into(),
            text: "example".into(),
        }];
        let result = std::panic::catch_unwind(|| {
            validate_rerank_results(RERANKER_ID, &docs, [(1, 0.5)].into_iter())
        })
        .expect("backend response validation must not index beyond the score array");
        assert!(matches!(result, Err(SearchError::RerankFailed { .. })));
    }
}
