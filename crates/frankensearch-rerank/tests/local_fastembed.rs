#![cfg(feature = "fastembed-reranker")]

use std::path::PathBuf;

use frankensearch_core::{RerankDocument, SyncRerank};
use frankensearch_rerank::FastEmbedReranker;

#[test]
#[ignore = "requires a verified local cross-encoder MiniLM ONNX/tokenizer bundle"]
fn local_fastembed_scores_preserve_input_identity_and_relevance() {
    let model_dir = PathBuf::from(
        std::env::var_os("FRANKENSEARCH_FASTEMBED_RERANK_MODEL_DIR")
            .expect("local model directory is required for this integration test"),
    );
    let reranker = FastEmbedReranker::load_from_dir(&model_dir).expect("load local model bundle");
    let documents = [
        RerankDocument {
            doc_id: "unrelated".to_owned(),
            text: "A sourdough starter is a mixture of flour and water.".to_owned(),
        },
        RerankDocument {
            doc_id: "relevant".to_owned(),
            text: "Mars is the planet known as the Red Planet.".to_owned(),
        },
        RerankDocument {
            doc_id: "related".to_owned(),
            text: "Jupiter is the largest planet in the Solar System.".to_owned(),
        },
    ];
    let query = "Which planet is known as the Red Planet?";

    for input in [
        documents.clone(),
        [
            documents[2].clone(),
            documents[0].clone(),
            documents[1].clone(),
        ],
    ] {
        let scores = reranker
            .rerank_sync(query, &input)
            .expect("run actual local ONNX inference");
        assert_eq!(scores.len(), input.len());
        for (i, (score, document)) in scores.iter().zip(&input).enumerate() {
            assert_eq!(score.doc_id, document.doc_id);
            assert_eq!(score.original_rank, i);
            assert!(
                score.score.is_finite(),
                "non-finite score for {}",
                score.doc_id
            );
        }
        let best = scores
            .iter()
            .max_by(|a, b| a.score.total_cmp(&b.score))
            .expect("nonempty scored input");
        assert_eq!(best.doc_id, "relevant");
    }
}
