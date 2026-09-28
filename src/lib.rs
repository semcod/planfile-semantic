use pyo3::prelude::*;

mod matrix;
mod text;

#[pyfunction]
fn similarity_matrix(texts: Vec<String>) -> Vec<Vec<f64>> {
    matrix::compute_similarity_matrix_parallel(&texts)
}

#[pyfunction]
fn lexical_similarity(a: &str, b: &str) -> f64 {
    let tok_a = text::extract_tokens(a);
    let tri_a = text::extract_trigrams(a);
    let tok_b = text::extract_tokens(b);
    let tri_b = text::extract_trigrams(b);
    text::lexical_similarity(&tok_a, &tri_a, &tok_b, &tri_b)
}

#[pyfunction]
fn find_duplicate_pairs(
    ids: Vec<String>,
    texts: Vec<String>,
    threshold: f64,
) -> Vec<(String, String, f64)> {
    let n = ids.len();
    if n != texts.len() || n == 0 {
        return Vec::new();
    }
    let mat = matrix::compute_similarity_matrix_parallel(&texts);
    let mut duplicates = Vec::new();

    for i in 0..n {
        for j in (i + 1)..n {
            let score = mat[i][j];
            if score >= threshold {
                duplicates.push((ids[i].clone(), ids[j].clone(), score));
            }
        }
    }
    duplicates.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    duplicates
}

#[pymodule]
fn planfile_semantic_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(similarity_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(lexical_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(find_duplicate_pairs, m)?)?;
    Ok(())
}
