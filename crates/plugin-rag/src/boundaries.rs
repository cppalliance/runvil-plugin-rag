//! Sentence-aligned Unicode character windows and tokenizer overflow splits.

use std::ops::Range;
use unicode_segmentation::UnicodeSegmentation;

use crate::api::{Config, MAX_CHUNK};
use crate::rank::MAX_CHUNKS;

pub fn windows(text: &str, config: Config) -> Result<Vec<Range<usize>>, String> {
    let mut ends = Vec::new();
    let mut length = 0;
    for mut sentence in text.split_sentence_bounds() {
        // A single sentence can exceed the hard limit. Take whole words
        // up to that limit and split a word only if it alone cannot fit.
        while let Some((limit, _)) = sentence.char_indices().nth(MAX_CHUNK) {
            let cut = sentence[..limit]
                .split_word_bound_indices()
                .next_back()
                .map(|(at, _)| at)
                .filter(|&at| at > 0)
                .unwrap_or(limit);
            length += sentence[..cut].chars().count();
            ends.push(length);
            sentence = &sentence[cut..];
        }
        length += sentence.chars().count();
        ends.push(length);
    }
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < length {
        if ranges.len() == MAX_CHUNKS {
            return Err(format!("document exceeds {MAX_CHUNKS} source windows"));
        }
        let target = (start + config.chunk_chars).min(length);
        let next = ends.partition_point(|&end| end < target);
        // Grow through the sentence unless it would exceed the hard cap.
        let end = if ends[next] <= start + MAX_CHUNK {
            ends[next]
        } else {
            ends[next - 1]
        };
        ranges.push(start..end);
        if end == length {
            break;
        }
        // Repeat only whole sentences within budget. Leave room for at least
        // one new sentence even when the proposed overlap is very large.
        let following = ends[ends.partition_point(|&at| at <= end)];
        let floor = end
            .saturating_sub(config.overlap)
            .max(start + 1)
            .max(following.saturating_sub(MAX_CHUNK));
        start = ends[ends.partition_point(|&at| at < floor)];
    }
    Ok(ranges)
}

// Retokenization may require more than one split. Prefer the sentence break
// nearest the middle, then a word break, then a scalar inside a single token.
pub fn midpoint(text: &str) -> Result<usize, String> {
    let mid = text
        .char_indices()
        .nth(text.chars().count() / 2)
        .filter(|(offset, _)| *offset > 0)
        .ok_or("unable to fit a character in the embedding window")?
        .0;
    let distance = |&at: &usize| (at.abs_diff(mid), at < mid);
    Ok(text
        .split_sentence_bound_indices()
        .map(|(at, _)| at)
        .skip(1)
        .min_by_key(distance)
        .or_else(|| {
            text.split_word_bound_indices()
                .map(|(at, _)| at)
                .skip(1)
                .min_by_key(distance)
        })
        .unwrap_or(mid))
}
