# planfile-semantic

Ultra-fast text similarity, n-grams, Jaccard and duplicate detection for planfile written in Rust with PyO3 bindings.

## Features

- **Parallel Similarity Matrix**: Computes $N \times N$ pairwise similarities with `rayon` across all CPU cores.
- **Fast Lexical Tokenization & Trigrams**: Fast Unicode regex tokenization with Polish & English stop words.
- **Fast Jaccard Distance**: O(min(A, B)) intersection using `ahash::AHashSet`.
- **Duplicate Detection**: Instant filtering of duplicate pairs above threshold.
