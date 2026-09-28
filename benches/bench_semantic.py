import time
import random
from planfile_semantic import similarity_matrix as rs_similarity_matrix, HAS_RUST_SEMANTIC


def py_tokens(text: str) -> set[str]:
    import re
    _WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
    _STOP = {
        "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is", "are", "be",
        "this", "that", "it", "as", "by", "at", "from", "into",
        "i", "oraz", "lub", "do", "na", "w", "we", "z", "ze", "o", "po", "przez", "dla", "aby",
        "jest", "sa", "to", "ten", "ta", "te", "jako", "gdy", "sie",
    }
    return {w for w in (m.group(0).lower() for m in _WORD_RE.finditer(text or "")) if w not in _STOP and len(w) > 2}


def py_trigrams(text: str) -> set[str]:
    import re
    s = re.sub(r"\s+", " ", (text or "").lower()).strip()
    return {s[i:i + 3] for i in range(len(s) - 2)} if len(s) >= 3 else {s}


def py_jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def py_lexical_similarity(a: str, b: str) -> float:
    tok = py_jaccard(py_tokens(a), py_tokens(b))
    tri = py_jaccard(py_trigrams(a), py_trigrams(b))
    return round(0.7 * tok + 0.3 * tri, 4)


def py_similarity_matrix(texts: list[str]) -> list[list[float]]:
    n = len(texts)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            score = py_lexical_similarity(texts[i], texts[j])
            matrix[i][j] = matrix[j][i] = score
    return matrix


def run_benchmark():
    num_samples = 300
    pairs_count = (num_samples * (num_samples - 1)) // 2
    print("=" * 70)
    print(f"BENCHMARK: planfile-semantic (Rust Rayon) vs Pure Python")
    print(f"Generating {num_samples} ticket texts -> {pairs_count:,} pairwise Jaccard comparisons")
    print("=" * 70)

    verbs = ["Implement", "Refactor", "Optimize", "Fix bug in", "Upgrade", "Document", "Audit"]
    components = ["auth controller", "database query planner", "fastio mirror cache", "REST API handler", "docker container build", "websocket pipeline"]
    details = ["improving throughput and reducing CPU bottlenecks", "handling edge cases and race conditions", "adding integration tests and CI coverage", "ensuring backward compatibility"]

    texts = []
    for i in range(num_samples):
        v = random.choice(verbs)
        c = random.choice(components)
        d = random.choice(details)
        texts.append(f"{v} {c} {d} for ticket number {i}")

    # 1. Pure Python baseline
    print("Running Pure Python similarity matrix...")
    t0 = time.perf_counter()
    py_matrix = py_similarity_matrix(texts)
    py_time = (time.perf_counter() - t0) * 1000

    # 2. Rust parallel execution
    print("Running planfile-semantic Rust parallel similarity matrix...")
    rust_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        rs_matrix = rs_similarity_matrix(texts)
        rust_times.append((time.perf_counter() - t0) * 1000)
    rs_time = sum(rust_times) / len(rust_times)

    speedup = py_time / rs_time

    print("\n" + "=" * 70)
    print(f"{'Metoda obliczeniowa':<42} | {'Czas [ms]':<12} | {'Przyspieszenie':<14}")
    print("-" * 72)
    print(f"{'Pure Python (single thread Jaccard set loop)':<42} | {py_time:>9.2f} ms | {'1.0x (baza)':<14}")
    print(f"{'planfile-semantic Rust (Rayon parallel + ahash)':<42} | {rs_time:>9.2f} ms | {speedup:>10.1f}x")
    print("=" * 72)
    print(f"Liczba porównanych par: {pairs_count:,}")
    print(f"Zysk czasowy: z {py_time:.1f} ms do {rs_time:.2f} ms (ponad {speedup:.0f}x szybciej!)")


if __name__ == "__main__":
    run_benchmark()
