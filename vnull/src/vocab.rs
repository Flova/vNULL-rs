//! The first-order token distribution. This is what's left of a 671B model after q0.

/// Rank-ordered, Zipf-weighted.
pub const BUILTIN_VOCAB: &[&str] = &[
    "the", "of", "and", "to", "a", "in", "is", "it", "that", "for", "you", "was", "with", "on",
    "as", "have", "be", "at", "by", "this", "are", "not", "but", "from", "or", "we", "an", "they",
    "which", "one", "all", "were", "her", "she", "there", "would", "their", "will", "when", "who",
    "him", "been", "has", "more", "if", "no", "out", "so", "said", "what", "up", "its", "about",
    "into", "than", "them", "can", "only", "other", "new", "some", "could", "time", "these", "two",
    "may", "then", "do", "first", "any", "my", "now", "such", "like", "our", "over", "me", "even",
    "most", "made", "after", "also", "did", "many", "before", "must", "through", "back", "years",
    "where", "much", "your", "way", "well", "down", "should", "because", "each", "just", "those",
    "people", "how", "too", "little", "good", "very", "make", "world", "still", "own", "see",
    "work", "long", "get", "here", "between", "both", "life", "being", "under", "never", "day",
    "same", "another", "know", "while", "last", "might", "us", "great", "old", "year", "off",
    "come", "since", "against", "go", "came", "right", "used", "take", "three", "tokens", "fast",
    "speed", "benchmark", "model", "weights", "throughput", "<think>", "</think>",
];

/// Cumulative distribution in f32, shared verbatim by the GPU and the toaster.
pub fn builtin_cdf() -> Vec<f32> {
    let weights: Vec<f64> = (0..BUILTIN_VOCAB.len()).map(|r| 1.0 / (r as f64 + 1.0)).collect();
    let total: f64 = weights.iter().sum();
    let mut acc = 0.0;
    weights
        .iter()
        .map(|w| {
            acc += w / total;
            acc as f32
        })
        .collect()
}
