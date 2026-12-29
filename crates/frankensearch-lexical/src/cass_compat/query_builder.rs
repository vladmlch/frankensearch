use frankensearch_core::error::{SearchError, SearchResult};
use tantivy::Term;
use tantivy::query::{
    AllQuery, BooleanQuery, Occur, PhrasePrefixQuery, PhraseQuery, Query, RangeQuery, RegexQuery,
    TermQuery,
};
use tantivy::schema::{Field, IndexRecordOption};
use tracing::warn;

#[cfg(any(test, feature = "bench-internals"))]
use super::query::cass_tokens_have_boolean_operators;
use super::query::{
    CassQueryFilters, CassQueryToken, CassSourceFilter, CassWildcardPattern,
    cass_has_boolean_operators, cass_parse_boolean_query, cass_regex_query_cached,
    cass_sanitize_query,
};
use super::schema::CassFields;
use super::tokenizer::{
    cass_prefix_analyzer, is_cass_tokenizer_cjk, is_cass_tokenizer_word, is_cjk,
};

/// Normalize a term into tokenizer-aligned parts (preserving `*` for wildcards).
#[must_use]
fn cass_normalize_term_parts(raw: &str) -> Vec<String> {
    cass_operand_parts(raw)
}

/// Normalize phrase text into tokenizer-aligned terms (lowercased, no wildcards).
#[must_use]
fn cass_normalize_phrase_terms(raw: &str) -> Vec<String> {
    cass_sanitize_query(raw)
        .split_whitespace()
        .map(|s| s.trim_matches('*').to_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

/// The complement of `query`: Tantivy reads a query of `MustNot` clauses
/// alone as match-none, so exclusions are anchored on `AllQuery`.
fn cass_wrap_negated_clause(query: Box<dyn Query>) -> Box<dyn Query> {
    Box::new(BooleanQuery::new(vec![
        (Occur::Must, Box::new(AllQuery)),
        (Occur::MustNot, query),
    ]))
}

/// A lowered CASS operand and whether it stands negated.
struct CassOracleNode {
    expr: CassOracleExpr,
    negative: bool,
}

/// Conjunctions keep their clause list, so a conjunction at the root is
/// emitted as flat top-level clauses: the query tree, and so the score, of
/// every query the pre-grouping builder read the same way is unchanged.
enum CassOracleExpr {
    Leaf(Box<dyn Query>),
    /// `Must`/`MustNot` clauses, anchored on `AllQuery` when all are negative.
    And(Vec<(Occur, Box<dyn Query>)>),
    /// Disjunction operands, negative ones already complemented.
    Or(Vec<Box<dyn Query>>),
}

impl CassOracleExpr {
    fn into_query(self) -> Box<dyn Query> {
        match self {
            Self::Leaf(query) => query,
            Self::And(clauses) => Box::new(BooleanQuery::new(clauses)),
            Self::Or(operands) => Box::new(BooleanQuery::new(
                operands
                    .into_iter()
                    .map(|query| (Occur::Should, query))
                    .collect(),
            )),
        }
    }
}

/// Disjunction of `operands`. A negative operand denotes its complement, so
/// it is wrapped in `All + MustNot` before joining the disjunction.
fn cass_combine_or(mut operands: Vec<CassOracleNode>) -> Option<CassOracleNode> {
    if operands.len() <= 1 {
        return operands.pop();
    }
    let operands = operands
        .into_iter()
        .map(|node| {
            let query = node.expr.into_query();
            if node.negative {
                cass_wrap_negated_clause(query)
            } else {
                query
            }
        })
        .collect();
    Some(CassOracleNode {
        expr: CassOracleExpr::Or(operands),
        negative: false,
    })
}

/// Conjunction of `operands`: positives are `Must`, negatives `MustNot`. A
/// conjunction of negatives alone is anchored on `AllQuery`, since
/// exclusions need a universe to exclude from.
fn cass_combine_and(mut operands: Vec<CassOracleNode>) -> Option<CassOracleNode> {
    if operands.len() <= 1 {
        return operands.pop();
    }
    let mut clauses = operands
        .into_iter()
        .map(|node| {
            let occur = if node.negative {
                Occur::MustNot
            } else {
                Occur::Must
            };
            (occur, node.expr.into_query())
        })
        .collect::<Vec<_>>();
    if clauses.iter().all(|(occur, _)| *occur == Occur::MustNot) {
        clauses.insert(0, (Occur::Must, Box::new(AllQuery)));
    }
    Some(CassOracleNode {
        expr: CassOracleExpr::And(clauses),
        negative: false,
    })
}

/// Recursive-descent CASS grammar, the one Quill's `CassQueryParser` parses:
///
/// ```text
/// or      := and (OR and)*
/// and     := unary ([AND] unary)*      adjacent operands are an implied AND
/// unary   := NOT* primary              an odd count of NOTs negates
/// primary := TERM | PHRASE | '(' or ')'
/// ```
///
/// Malformed input is recovered the way Quill recovers it: an unclosed `(`
/// closes at the end, and an empty group, a dangling operator, a NOT with no
/// operand and an operand that lowers to nothing are skipped. This adapter
/// has no diagnostic channel, so the recovery is silent.
struct CassOracleGrammar<'a> {
    tokens: &'a [CassQueryToken],
    position: usize,
    /// Parentheses entered and not yet closed.
    open_groups: usize,
    fields: &'a CassFields,
    regex_query_factory: CassRegexQueryFactory,
}

impl CassOracleGrammar<'_> {
    fn peek(&self) -> Option<&CassQueryToken> {
        self.tokens.get(self.position)
    }

    fn parse_or(&mut self) -> SearchResult<Option<CassOracleNode>> {
        let mut operands = Vec::new();
        loop {
            match self.peek() {
                None => break,
                Some(CassQueryToken::RParen) if self.open_groups > 0 => break,
                // The lexer emits `)` only inside a group; any other is skipped.
                Some(CassQueryToken::Or | CassQueryToken::RParen) => {
                    self.position += 1;
                    continue;
                }
                Some(_) => {}
            }
            if let Some(node) = self.parse_and()? {
                operands.push(node);
            }
        }
        Ok(cass_combine_or(operands))
    }

    fn parse_and(&mut self) -> SearchResult<Option<CassOracleNode>> {
        let mut operands = Vec::new();
        loop {
            match self.peek() {
                None | Some(CassQueryToken::Or | CassQueryToken::RParen) => break,
                Some(CassQueryToken::And) => {
                    self.position += 1;
                    continue;
                }
                Some(_) => {}
            }
            if let Some(node) = self.parse_unary()? {
                operands.push(node);
            }
        }
        Ok(cass_combine_and(operands))
    }

    fn parse_unary(&mut self) -> SearchResult<Option<CassOracleNode>> {
        let mut negated = false;
        while matches!(self.peek(), Some(CassQueryToken::Not)) {
            negated = !negated;
            self.position += 1;
        }
        if !matches!(
            self.peek(),
            Some(CassQueryToken::Term(_) | CassQueryToken::Phrase(_) | CassQueryToken::LParen)
        ) {
            return Ok(None);
        }
        Ok(self.parse_primary()?.map(|mut node| {
            node.negative ^= negated;
            node
        }))
    }

    fn parse_primary(&mut self) -> SearchResult<Option<CassOracleNode>> {
        let Some(token) = self.tokens.get(self.position) else {
            return Ok(None);
        };
        self.position += 1;
        let query = match token {
            CassQueryToken::Term(term) => Some(
                cass_build_compound_term_query(
                    &cass_normalize_term_parts(term),
                    self.fields,
                    self.regex_query_factory,
                )?
                .ok_or_else(|| cass_normalization_error("operand has no searchable terms"))?,
            ),
            CassQueryToken::Phrase(phrase) => Some(
                cass_build_phrase_query(
                    phrase,
                    &cass_normalize_phrase_terms(phrase),
                    self.fields,
                    self.regex_query_factory,
                )?
                .ok_or_else(|| cass_normalization_error("phrase has no searchable terms"))?,
            ),
            CassQueryToken::LParen => {
                self.open_groups += 1;
                let inner = self.parse_or()?;
                self.open_groups -= 1;
                if matches!(self.peek(), Some(CassQueryToken::RParen)) {
                    self.position += 1;
                }
                return Ok(inner);
            }
            // Operators never reach here: parse_unary admits only operands.
            CassQueryToken::And
            | CassQueryToken::Or
            | CassQueryToken::Not
            | CassQueryToken::RParen => None,
        };
        Ok(query.map(|query| CassOracleNode {
            expr: CassOracleExpr::Leaf(query),
            negative: false,
        }))
    }
}

/// Returns `true` when the string contains at least one CJK character.
#[inline]
fn contains_cjk(s: &str) -> bool {
    s.chars().any(is_cjk)
}

/// Decompose a CJK string into character bigrams (matching `CjkBigramDecompose`).
/// For a single CJK character, returns the character itself as a unigram.
fn cjk_bigrams(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().filter(|c| is_cjk(*c)).collect();
    if chars.len() <= 1 {
        return chars.iter().map(|c| c.to_string()).collect();
    }
    (0..chars.len() - 1)
        .map(|i| {
            let mut b = String::with_capacity(8);
            b.push(chars[i]);
            b.push(chars[i + 1]);
            b
        })
        .collect()
}

/// Build a query that requires ALL bigrams to match in at least one field.
/// This mirrors how the tokenizer indexes CJK text.
#[inline]
fn cass_term_query_fields(fields: &CassFields) -> [(Field, IndexRecordOption); 4] {
    [
        (fields.title, IndexRecordOption::WithFreqsAndPositions),
        (fields.content, IndexRecordOption::WithFreqsAndPositions),
        (fields.title_prefix, IndexRecordOption::Basic),
        (fields.content_prefix, IndexRecordOption::Basic),
    ]
}

fn cass_build_cjk_term_query(bigrams: &[String], fields: &CassFields) -> Option<Box<dyn Query>> {
    if bigrams.is_empty() {
        return None;
    }

    // For each bigram, require it to appear in at least one searchable field.
    let mut bigram_musts: Vec<(Occur, Box<dyn Query>)> = Vec::new();
    for bigram in bigrams {
        let mut field_shoulds: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        for (field, index_record_option) in cass_term_query_fields(fields) {
            field_shoulds.push((
                Occur::Should,
                Box::new(TermQuery::new(
                    Term::from_field_text(field, bigram),
                    index_record_option,
                )),
            ));
        }
        bigram_musts.push((Occur::Must, Box::new(BooleanQuery::new(field_shoulds))));
    }

    match bigram_musts.len() {
        0 => None,
        1 => bigram_musts.pop().map(|(_, q)| q),
        _ => Some(Box::new(BooleanQuery::new(bigram_musts))),
    }
}

pub(super) type CassRegexQueryFactory = fn(Field, &str) -> SearchResult<RegexQuery>;

/// Build query clauses for a single term based on its wildcard pattern.
fn cass_build_term_query_clauses(
    pattern: &CassWildcardPattern,
    fields: &CassFields,
    regex_query_factory: CassRegexQueryFactory,
) -> SearchResult<Vec<(Occur, Box<dyn Query>)>> {
    let mut shoulds: Vec<(Occur, Box<dyn Query>)> = Vec::new();

    match pattern {
        CassWildcardPattern::Exact(term) | CassWildcardPattern::Prefix(term) => {
            if term.is_empty() {
                return Ok(shoulds);
            }
            // CJK terms must be decomposed into bigrams to match the indexed tokens.
            if contains_cjk(term) {
                let bigrams = cjk_bigrams(term);
                if let Some(q) = cass_build_cjk_term_query(&bigrams, fields) {
                    shoulds.push((Occur::Should, q));
                }
                return Ok(shoulds);
            }
            for (field, index_record_option) in cass_term_query_fields(fields) {
                shoulds.push((
                    Occur::Should,
                    Box::new(TermQuery::new(
                        Term::from_field_text(field, term),
                        index_record_option,
                    )),
                ));
            }
        }
        CassWildcardPattern::Suffix(_)
        | CassWildcardPattern::Substring(_)
        | CassWildcardPattern::Complex(_) => {
            if let Some(regex_pattern) = pattern.to_regex() {
                let content_query = regex_query_factory(fields.content, &regex_pattern)?;
                let title_query = regex_query_factory(fields.title, &regex_pattern)?;
                shoulds.push((Occur::Should, Box::new(content_query)));
                shoulds.push((Occur::Should, Box::new(title_query)));
            }
        }
    }

    Ok(shoulds)
}

/// Build a compound query that requires all term parts to match (implicit AND).
fn cass_build_compound_term_query(
    parts: &[String],
    fields: &CassFields,
    regex_query_factory: CassRegexQueryFactory,
) -> SearchResult<Option<Box<dyn Query>>> {
    let mut subqueries: Vec<Box<dyn Query>> = Vec::new();
    for part in parts {
        let pattern = CassWildcardPattern::parse(part);
        let core = part.trim_matches('*');
        if cass_ascii_operand_admitted(core) {
            let term_shoulds =
                cass_build_term_query_clauses(&pattern, fields, regex_query_factory)?;
            subqueries.push(Box::new(BooleanQuery::new(term_shoulds)));
            continue;
        }
        let fragments = cass_analyzed_fragments(core)?;
        if fragments.terms.is_empty() {
            return Err(cass_normalization_error("operand has no searchable terms"));
        }
        if cass_needs_indexed_fragments(part) || cass_has_mixed_ascii_cjk(part) {
            let prefix = match pattern {
                CassWildcardPattern::Exact(_) => (2..=20).contains(&core.chars().take(21).count()),
                CassWildcardPattern::Prefix(_) => true,
                CassWildcardPattern::Suffix(_)
                | CassWildcardPattern::Substring(_)
                | CassWildcardPattern::Complex(_) => {
                    if !cass_word_glob_is_admitted(part) {
                        return Err(cass_normalization_error(
                            "wildcards cannot span separate tokenizer runs",
                        ));
                    }
                    let term_shoulds =
                        cass_build_term_query_clauses(&pattern, fields, regex_query_factory)?;
                    subqueries.push(Box::new(BooleanQuery::new(term_shoulds)));
                    continue;
                }
            } && fragments.ends_with_token
                && fragments
                    .terms
                    .last()
                    .is_some_and(|term| !term.chars().any(is_cass_tokenizer_cjk));
            subqueries.push(cass_build_indexed_fragments_query(
                &fragments, prefix, fields,
            ));
            continue;
        }
        let term_shoulds = cass_build_term_query_clauses(&pattern, fields, regex_query_factory)?;
        if term_shoulds.is_empty() {
            return Err(cass_normalization_error("operand has no searchable terms"));
        }
        subqueries.push(Box::new(BooleanQuery::new(term_shoulds)));
    }

    Ok(match subqueries.len() {
        0 => None,
        1 => subqueries.pop(),
        _ => {
            let musts = subqueries.into_iter().map(|q| (Occur::Must, q)).collect();
            Some(Box::new(BooleanQuery::new(musts)))
        }
    })
}

/// Keep an affected operand adjacent, ordered and inside one logical field.
/// CJK bigrams share positions but are all required, so they retain same-field
/// conjunction. Prefixes use the complete positional fields, including text
/// beyond the stored edge-prefix window.
fn cass_build_indexed_fragments_query(
    fragments: &CassIndexedFragments,
    prefix: bool,
    fields: &CassFields,
) -> Box<dyn Query> {
    if fragments.terms.is_empty() {
        return cass_match_none_query();
    }
    let positional = !fragments.terms.iter().any(|term| contains_cjk(term));
    let mut field_queries: Vec<(Occur, Box<dyn Query>)> = Vec::with_capacity(2);
    for field in [fields.title, fields.content] {
        if positional && (prefix || fragments.terms.len() > 1) {
            let terms = fragments
                .terms
                .iter()
                .zip(&fragments.positions)
                .map(|(term, position)| (*position, Term::from_field_text(field, term)))
                .collect();
            let query: Box<dyn Query> = if prefix {
                Box::new(PhrasePrefixQuery::new_with_offset(terms))
            } else {
                Box::new(PhraseQuery::new_with_offset(terms))
            };
            field_queries.push((Occur::Should, query));
            continue;
        }
        if positional && fragments.terms.len() == 1 {
            field_queries.push((
                Occur::Should,
                Box::new(TermQuery::new(
                    Term::from_field_text(field, &fragments.terms[0]),
                    IndexRecordOption::WithFreqsAndPositions,
                )),
            ));
            continue;
        }
        let mut musts: Vec<(Occur, Box<dyn Query>)> = Vec::with_capacity(fragments.terms.len());
        for (index, fragment) in fragments.terms.iter().enumerate() {
            let query = if prefix && index + 1 == fragments.terms.len() {
                Box::new(PhrasePrefixQuery::new_with_offset(vec![(
                    fragments.positions[index],
                    Term::from_field_text(field, fragment),
                )])) as Box<dyn Query>
            } else {
                Box::new(TermQuery::new(
                    Term::from_field_text(field, fragment),
                    IndexRecordOption::WithFreqsAndPositions,
                )) as Box<dyn Query>
            };
            musts.push((Occur::Must, query));
        }
        field_queries.push((Occur::Should, Box::new(BooleanQuery::new(musts))));
    }
    Box::new(BooleanQuery::new(field_queries))
}

/// Build a phrase query (exact order) across title/content fields.
fn cass_build_phrase_query(
    raw: &str,
    terms: &[String],
    fields: &CassFields,
    regex_query_factory: CassRegexQueryFactory,
) -> SearchResult<Option<Box<dyn Query>>> {
    if terms.is_empty() {
        return Ok(None);
    }
    if terms.len() == 1 {
        return cass_build_compound_term_query(terms, fields, regex_query_factory);
    }

    if cass_needs_indexed_fragments(raw) {
        let fragments = cass_analyzed_fragments(&terms.join(" "))?;
        return Ok(Some(cass_build_indexed_fragments_query(
            &fragments, false, fields,
        )));
    }

    // If any term contains CJK, fall back to compound term query (AND of bigrams)
    // because PhraseQuery expects exact indexed tokens and CJK is bigram-indexed.
    if terms.iter().any(|t| contains_cjk(t)) {
        return cass_build_compound_term_query(terms, fields, regex_query_factory);
    }

    let mut shoulds: Vec<(Occur, Box<dyn Query>)> = Vec::new();
    for field in [fields.title, fields.content] {
        let phrase_terms = terms
            .iter()
            .map(|t| Term::from_field_text(field, t))
            .collect::<Vec<_>>();
        shoulds.push((Occur::Should, Box::new(PhraseQuery::new(phrase_terms))));
    }
    Ok(Some(Box::new(BooleanQuery::new(shoulds))))
}

struct CassIndexedFragments {
    terms: Vec<String>,
    positions: Vec<usize>,
    ends_with_token: bool,
}

/// Analyze original source with the complete registered prefix pipeline.
/// It retains compound tokens and positional CJK bigrams without adding
/// hyphen alternatives that would broaden an exact compound. Retain positions
/// and refuse filtered required runs instead of compacting a phrase or
/// weakening an expression under OR/NOT.
fn cass_analyzed_fragments(raw: &str) -> SearchResult<CassIndexedFragments> {
    let mut analyzer = cass_prefix_analyzer();
    let mut stream = analyzer.token_stream(raw);
    let mut terms = Vec::new();
    let mut positions = Vec::new();
    let mut covered_to = 0;
    let mut filtered = false;
    while stream.advance() {
        let token = stream.token();
        if token.offset_from > covered_to {
            filtered |= raw[covered_to..token.offset_from]
                .chars()
                .any(char::is_alphanumeric);
        }
        covered_to = covered_to.max(token.offset_to);
        if terms.len() == CASS_MAX_QUERY_FRAGMENTS {
            return Err(cass_normalization_error(
                "operand has too many indexed fragments",
            ));
        }
        terms.push(token.text.clone());
        positions.push(token.position);
    }
    filtered |= raw[covered_to..].chars().any(char::is_alphanumeric);
    if filtered {
        return Err(cass_normalization_error(
            "an indexed fragment exceeds 256 bytes",
        ));
    }
    Ok(CassIndexedFragments {
        terms,
        positions,
        ends_with_token: covered_to == raw.len(),
    })
}

const CASS_MAX_QUERY_FRAGMENTS: usize = 256;

fn cass_needs_indexed_fragments(raw: &str) -> bool {
    raw.chars()
        .any(|ch| !ch.is_ascii() && !is_cass_tokenizer_cjk(ch))
}

/// A glob can address one Unicode word without crossing a CJK run or a
/// separator. Analyze its fragments separately for the token byte limit.
fn cass_word_glob_is_admitted(raw: &str) -> bool {
    raw.chars().any(is_cass_tokenizer_word)
        && raw
            .chars()
            .all(|ch| is_cass_tokenizer_word(ch) || matches!(ch, '-' | '*'))
}

/// Keep ASCII words and CJK runs separate instead of inventing bigrams across
/// an intervening word in a mixed operand such as `東京abc大阪`.
fn cass_has_mixed_ascii_cjk(raw: &str) -> bool {
    raw.chars().any(is_cass_tokenizer_cjk) && raw.bytes().any(|byte| byte.is_ascii_alphanumeric())
}

/// Preserve combining marks and original case inside affected operands.
/// ASCII punctuation still separates independent unquoted operands; repeated
/// hyphens remain separators while a single compound hyphen is retained.
fn cass_operand_parts(raw: &str) -> Vec<String> {
    if !cass_needs_indexed_fragments(raw) {
        return cass_sanitize_query(raw)
            .split_whitespace()
            .map(str::to_owned)
            .collect();
    }
    raw.split("--")
        .flat_map(|part| {
            part.split(|ch: char| {
                ch.is_whitespace()
                    || (ch.is_ascii() && !ch.is_ascii_alphanumeric() && !matches!(ch, '*' | '-'))
            })
        })
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect()
}

/// A short ASCII operand containing a letter or digit necessarily contributes
/// an admitted token. Avoid analyzer allocations on the existing ASCII path.
fn cass_ascii_operand_admitted(raw: &str) -> bool {
    raw.len() <= 256 && raw.is_ascii() && raw.bytes().any(|byte| byte.is_ascii_alphanumeric())
}

fn cass_normalization_error(reason: &str) -> SearchError {
    SearchError::InvalidConfig {
        field: "cass_query.normalization".to_owned(),
        value: "query rejected".to_owned(),
        reason: reason.to_owned(),
    }
}

/// Build Tantivy query clauses from boolean tokens.
///
/// Standard precedence, as cass documents it and Quill parses it: NOT binds
/// tightest, then AND (explicit, `&&`, or implied between adjacent operands),
/// then OR (`OR`, `||`); parentheses group; negation is parity-based.
fn cass_build_boolean_query_clauses(
    tokens: &[CassQueryToken],
    fields: &CassFields,
    regex_query_factory: CassRegexQueryFactory,
) -> SearchResult<Vec<(Occur, Box<dyn Query>)>> {
    let mut grammar = CassOracleGrammar {
        tokens,
        position: 0,
        open_groups: 0,
        fields,
        regex_query_factory,
    };
    let Some(root) = grammar.parse_or()? else {
        return Ok(Vec::new());
    };
    Ok(match root {
        // A negative root denotes the complement of its operand.
        CassOracleNode {
            expr,
            negative: true,
        } => vec![
            (Occur::Must, Box::new(AllQuery)),
            (Occur::MustNot, expr.into_query()),
        ],
        // Flat, so a positive conjunction such as `auth AND NOT deprecated`
        // stays unanchored and gains no AllQuery score.
        CassOracleNode {
            expr: CassOracleExpr::And(clauses),
            negative: false,
        } => clauses,
        CassOracleNode {
            expr,
            negative: false,
        } => vec![(Occur::Must, expr.into_query())],
    })
}

fn cass_match_none_query() -> Box<dyn Query> {
    Box::new(BooleanQuery::new(vec![
        (Occur::Must, Box::new(AllQuery)),
        (Occur::MustNot, Box::new(AllQuery)),
    ]))
}

pub(super) fn cass_fail_closed_tantivy_query(
    raw_query: &str,
    result: SearchResult<Box<dyn Query>>,
) -> Box<dyn Query> {
    result.unwrap_or_else(|error| {
        warn!(
            query_bytes = raw_query.len(),
            error = %error,
            "CASS query construction failed; returning an explicit match-none query"
        );
        cass_match_none_query()
    })
}

/// Build a cass-compatible Tantivy query for `raw_query`, applying filters.
///
/// Returns an `AllQuery` when the query is empty.
/// Regex construction errors are logged and converted to an explicit
/// match-none query because this compatibility API predates fallible returns.
#[must_use]
pub fn cass_build_tantivy_query(
    raw_query: &str,
    filters: &CassQueryFilters,
    fields: &CassFields,
) -> Box<dyn Query> {
    let tokens = cass_parse_boolean_query(raw_query);
    let has_boolean_operators = !tokens.is_empty() && cass_has_boolean_operators(raw_query);
    cass_fail_closed_tantivy_query(
        raw_query,
        cass_try_build_tantivy_query_from_tokens(
            tokens,
            has_boolean_operators,
            filters,
            fields,
            cass_regex_query_cached,
        ),
    )
}

/// Single-parse candidate retained for same-binary performance and query-tree
/// parity checks. Production remains on [`cass_build_tantivy_query`] because
/// the candidate did not clear the paired A/A null floor.
#[cfg(any(test, feature = "bench-internals"))]
#[doc(hidden)]
#[must_use]
pub fn cass_build_tantivy_query_single_parse(
    raw_query: &str,
    filters: &CassQueryFilters,
    fields: &CassFields,
) -> Box<dyn Query> {
    let tokens = cass_parse_boolean_query(raw_query);
    let has_boolean_operators = cass_tokens_have_boolean_operators(&tokens);
    cass_fail_closed_tantivy_query(
        raw_query,
        cass_try_build_tantivy_query_from_tokens(
            tokens,
            has_boolean_operators,
            filters,
            fields,
            cass_regex_query_cached,
        ),
    )
}

pub(super) fn cass_try_build_tantivy_query_from_tokens(
    tokens: Vec<CassQueryToken>,
    has_boolean_operators: bool,
    filters: &CassQueryFilters,
    fields: &CassFields,
    regex_query_factory: CassRegexQueryFactory,
) -> SearchResult<Box<dyn Query>> {
    let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();

    if tokens.is_empty() {
        clauses.push((Occur::Must, Box::new(AllQuery)));
    } else if has_boolean_operators {
        clauses.extend(cass_build_boolean_query_clauses(
            &tokens,
            fields,
            regex_query_factory,
        )?);
    } else {
        for token in tokens {
            if let CassQueryToken::Term(term_str) = token {
                let parts = cass_normalize_term_parts(&term_str);
                if let Some(term_query) =
                    cass_build_compound_term_query(&parts, fields, regex_query_factory)?
                {
                    clauses.push((Occur::Must, term_query));
                }
            }
        }
    }

    if !filters.agents.is_empty() {
        let terms = filters
            .agents
            .iter()
            .map(|agent| {
                (
                    Occur::Should,
                    Box::new(TermQuery::new(
                        Term::from_field_text(fields.agent, agent),
                        IndexRecordOption::Basic,
                    )) as Box<dyn Query>,
                )
            })
            .collect();
        clauses.push((Occur::Must, Box::new(BooleanQuery::new(terms))));
    }

    if !filters.workspaces.is_empty() {
        let terms = filters
            .workspaces
            .iter()
            .map(|ws| {
                (
                    Occur::Should,
                    Box::new(TermQuery::new(
                        Term::from_field_text(fields.workspace, ws),
                        IndexRecordOption::Basic,
                    )) as Box<dyn Query>,
                )
            })
            .collect();
        clauses.push((Occur::Must, Box::new(BooleanQuery::new(terms))));
    }

    if filters.created_from.is_some() || filters.created_to.is_some() {
        use std::ops::Bound::{Included, Unbounded};
        let lower = filters.created_from.map_or(Unbounded, |v| {
            Included(Term::from_field_i64(fields.created_at, v))
        });
        let upper = filters.created_to.map_or(Unbounded, |v| {
            Included(Term::from_field_i64(fields.created_at, v))
        });
        let range = RangeQuery::new(lower, upper);
        clauses.push((Occur::Must, Box::new(range)));
    }

    match &filters.source_filter {
        CassSourceFilter::All => {}
        CassSourceFilter::Local => {
            let term = Term::from_field_text(fields.origin_kind, "local");
            clauses.push((
                Occur::Must,
                Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
            ));
        }
        CassSourceFilter::Remote => {
            let term = Term::from_field_text(fields.origin_kind, "ssh");
            clauses.push((
                Occur::Must,
                Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
            ));
        }
        CassSourceFilter::SourceId(source_id) => {
            let term = Term::from_field_text(fields.source_id, source_id);
            clauses.push((
                Occur::Must,
                Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
            ));
        }
    }

    Ok(match clauses.len() {
        0 => Box::new(AllQuery),
        1 => {
            if let Some((occur, query_box)) = clauses.pop() {
                match occur {
                    Occur::Must => query_box,
                    _ => Box::new(BooleanQuery::new(vec![(occur, query_box)])),
                }
            } else {
                Box::new(AllQuery)
            }
        }
        _ => Box::new(BooleanQuery::new(clauses)),
    })
}


#[cfg(test)]
mod n93_a04_012_tests {
    use super::*;

    #[test]
    fn mixed_ascii_cjk_true_when_both_present() {
        assert!(cass_has_mixed_ascii_cjk("東京abc大阪"));
        assert!(cass_has_mixed_ascii_cjk("a東京"));
        assert!(cass_has_mixed_ascii_cjk("東京9"));
    }

    #[test]
    fn mixed_ascii_cjk_false_for_ascii_only_kills_bool_and_or() {
        assert!(!cass_has_mixed_ascii_cjk("hello"));
        assert!(!cass_has_mixed_ascii_cjk("12345"));
        assert!(!cass_has_mixed_ascii_cjk("foo_bar"));
    }

    #[test]
    fn mixed_ascii_cjk_false_for_cjk_only_or_punctuation_kills_bool_and_or() {
        assert!(!cass_has_mixed_ascii_cjk("東京"));
        assert!(!cass_has_mixed_ascii_cjk("大阪"));
        assert!(!cass_has_mixed_ascii_cjk(""));
        assert!(!cass_has_mixed_ascii_cjk("---"));
    }

    #[test]
    fn ascii_operand_admitted_accepts_exact_length_256_kills_rel_le_lt() {
        let exact_256 = "a".repeat(256);
        assert_eq!(exact_256.len(), 256);
        assert!(cass_ascii_operand_admitted(&exact_256));
        assert!(cass_ascii_operand_admitted("a"));
        assert!(cass_ascii_operand_admitted("0"));
    }

    #[test]
    fn ascii_operand_admitted_rejects_length_257() {
        let over_256 = "a".repeat(257);
        assert_eq!(over_256.len(), 257);
        assert!(!cass_ascii_operand_admitted(&over_256));
    }

    #[test]
    fn ascii_operand_admitted_rejects_empty_non_alnum_and_non_ascii() {
        assert!(!cass_ascii_operand_admitted(""));
        assert!(!cass_ascii_operand_admitted(&"-".repeat(256)));
        assert!(!cass_ascii_operand_admitted("é"));
        assert!(!cass_ascii_operand_admitted("東京"));
    }
}
