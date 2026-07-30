import random

import pytest

from samuel_python_cosine_sim import cosine_similarity, dot, norm, top_k_similar


def make_vector(dim: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(0, 1) for _ in range(dim)]


def make_corpus(n_docs: int, dim: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n_docs)]


VECTOR_A = make_vector(384, seed=1)
VECTOR_B = make_vector(384, seed=2)
SEARCH_CASES = {
    "100-docs-128-dim": make_corpus(100, 128, seed=3),
    "1000-docs-384-dim": make_corpus(1_000, 384, seed=4),
}


def test_dot_384_dimensions(benchmark):
    result = benchmark(dot, VECTOR_A, VECTOR_B)
    assert isinstance(result, float)


def test_norm_384_dimensions(benchmark):
    result = benchmark(norm, VECTOR_A)
    assert result > 0


def test_cosine_similarity_384_dimensions(benchmark):
    result = benchmark(cosine_similarity, VECTOR_A, VECTOR_B)
    assert -1 <= result <= 1


@pytest.mark.parametrize("docs", SEARCH_CASES.values(), ids=SEARCH_CASES.keys())
def test_top_k_similarity_search(benchmark, docs):
    result = benchmark(top_k_similar, docs[0], docs, 10)
    assert len(result) == 10
    assert result[0][0] == 0
