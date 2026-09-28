use rayon::prelude::*;
use crate::text::{extract_tokens, extract_trigrams, lexical_similarity};

pub fn compute_similarity_matrix_parallel(texts: &[String]) -> Vec<Vec<f64>> {
    let n = texts.len();
    if n == 0 {
        return Vec::new();
    }

    // 1. Ekstrakcja cech (tokeny, trigramy) równolegle z Rayon
    let features: Vec<_> = texts
        .par_iter()
        .map(|t| (extract_tokens(t), extract_trigrams(t)))
        .collect();

    // 2. Obliczenie wierszy w puli wątków Rayon
    let rows: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut row = vec![0.0; n];
            let (tok_a, tri_a) = &features[i];
            for j in 0..n {
                if i == j {
                    row[j] = 1.0;
                } else if j > i {
                    let (tok_b, tri_b) = &features[j];
                    row[j] = lexical_similarity(tok_a, tri_a, tok_b, tri_b);
                }
            }
            row
        })
        .collect();

    // 3. Symetryzacja macierzy
    let mut matrix = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i <= j {
                matrix[i][j] = rows[i][j];
            } else {
                matrix[i][j] = rows[j][i];
            }
        }
    }

    matrix
}
