import random

import pytest

from samuel_python_cosine_sim import cosine_similarity, top_k_similar


def make_vector(dim: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(0, 1) for _ in range(dim)]


def make_corpus(n_docs: int, dim: int, seed: int = 0) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n_docs)]


VECTOR_384 = make_vector(384, seed=1)
CORPUS_5000_384 = make_corpus(5_000, 384)


@pytest.mark.parametrize("dim", [128, 384])
def test_cosine_similarity(benchmark, dim: int) -> None:
    vector = VECTOR_384[:dim]
    result = benchmark(cosine_similarity, vector, vector)
    assert result == pytest.approx(1.0)


def test_top_k_similar_large_corpus(benchmark) -> None:
    result = benchmark(top_k_similar, VECTOR_384, CORPUS_5000_384, k=10)
    assert len(result) == 10
    assert result == sorted(result, key=lambda pair: pair[1], reverse=True)
