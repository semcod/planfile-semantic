from planfile_semantic import (
    similarity_matrix,
    lexical_similarity,
    find_duplicate_pairs,
    HAS_RUST_SEMANTIC,
)


def test_has_rust_semantic():
    assert HAS_RUST_SEMANTIC is True


def test_lexical_similarity():
    s1 = "Fix authentication bug in login endpoint"
    s2 = "Bug in authentication login endpoint needs fix"
    s3 = "Completely unrelated task about database migration"

    sim_high = lexical_similarity(s1, s2)
    sim_low = lexical_similarity(s1, s3)

    assert sim_high > 0.6
    assert sim_low < 0.2


def test_similarity_matrix_parallel():
    texts = [
        "Optimize SQL database query performance",
        "Improve database query latency and speed",
        "Create documentation for API endpoints",
        "Write documentation and swagger specs for REST API",
    ]
    matrix = similarity_matrix(texts)
    assert len(matrix) == 4
    assert len(matrix[0]) == 4

    # Przekątna zawsze = 1.0
    for i in range(4):
        assert abs(matrix[i][i] - 1.0) < 1e-4

    # Symetria
    assert matrix[0][1] == matrix[1][0]
    assert matrix[2][3] == matrix[3][2]

    # Podobieństwo semantyczne
    assert matrix[0][1] > matrix[0][2]
    assert matrix[2][3] > matrix[1][2]


def test_find_duplicate_pairs():
    ids = ["T-1", "T-2", "T-3"]
    texts = [
        "Fix broken button in checkout view",
        "Checkout view button is broken fix needed",
        "Add support for dark mode theme in settings",
    ]
    dups = find_duplicate_pairs(ids, texts, threshold=0.6)
    assert len(dups) == 1
    t1, t2, score = dups[0]
    assert set([t1, t2]) == {"T-1", "T-2"}
    assert score >= 0.6
