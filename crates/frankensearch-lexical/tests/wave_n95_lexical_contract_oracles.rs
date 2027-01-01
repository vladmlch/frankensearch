//! Wave N.9.5 WP-FS-04: Lexical Crate Version & Tokenizer Determinism Oracles.
use frankensearch_lexical::FRANKENSEARCH_LEXICAL_CRATE_VERSION;
use tantivy::tokenizer::{LowerCaser, SimpleTokenizer, TextAnalyzer};

#[test]
fn wp_fs_04_lexical_version_and_tokenizer_determinism() {
    assert!(!FRANKENSEARCH_LEXICAL_CRATE_VERSION.is_empty());
    let mut tok = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(LowerCaser)
        .build();
    let collect = |tok: &mut TextAnalyzer, text: &str| -> Vec<String> {
        let mut stream = tok.token_stream(text);
        let mut out = Vec::new();
        while stream.advance() {
            out.push(stream.token().text.clone());
        }
        out
    };
    let t1 = collect(&mut tok, "FrankenSearch Hybrid-BM25 & RRF!");
    let t2 = collect(&mut tok, "frankensearch hybrid-bm25 & rrf!");
    assert!(!t1.is_empty());
    assert_eq!(t1, t2, "tokenizer must be case-normalized and deterministic");
    assert!(collect(&mut tok, "   !!!   ").is_empty());
}
