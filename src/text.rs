use ahash::AHashSet;
use regex::Regex;
use std::sync::LazyLock;

static WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?u)[^\W\d_]+").unwrap());

static STOP_WORDS: LazyLock<AHashSet<&'static str>> = LazyLock::new(|| {
    let mut s = AHashSet::new();
    let words = [
        "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is", "are", "be",
        "this", "that", "it", "as", "by", "at", "from", "into", "i", "oraz", "lub", "do", "na",
        "w", "we", "z", "ze", "o", "po", "przez", "dla", "aby", "jest", "sa", "to", "ten", "ta",
        "te", "jako", "gdy", "sie",
    ];
    for w in words {
        s.insert(w);
    }
    s
});

pub fn extract_tokens(text: &str) -> AHashSet<String> {
    WORD_RE
        .find_iter(text)
        .map(|m| m.as_str().to_lowercase())
        .filter(|w| w.len() > 2 && !STOP_WORDS.contains(w.as_str()))
        .collect()
}

pub fn extract_trigrams(text: &str) -> AHashSet<String> {
    let cleaned = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let chars: Vec<char> = cleaned.chars().collect();
    if chars.len() < 3 {
        let mut set = AHashSet::new();
        if !chars.is_empty() {
            set.insert(cleaned);
        }
        return set;
    }
    let mut set = AHashSet::with_capacity(chars.len() - 2);
    for window in chars.windows(3) {
        set.insert(window.iter().collect::<String>());
    }
    set
}

#[inline]
pub fn jaccard(a: &AHashSet<String>, b: &AHashSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let (smaller, larger) = if a.len() < b.len() { (a, b) } else { (b, a) };
    let intersection_count = smaller.iter().filter(|x| larger.contains(*x)).count();
    let union_count = a.len() + b.len() - intersection_count;
    if union_count == 0 {
        0.0
    } else {
        intersection_count as f64 / union_count as f64
    }
}

pub fn lexical_similarity(
    tokens_a: &AHashSet<String>,
    trigrams_a: &AHashSet<String>,
    tokens_b: &AHashSet<String>,
    trigrams_b: &AHashSet<String>,
) -> f64 {
    let tok = jaccard(tokens_a, tokens_b);
    let tri = jaccard(trigrams_a, trigrams_b);
    ((0.7 * tok + 0.3 * tri) * 10000.0).round() / 10000.0
}
