import random

import pytest

from samuel_python_cosine_sim.search import (
    cosine_similarity,
    dot,
    norm,
    top_k_similar,
)


def make_vector(dim: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(0, 1) for _ in range(dim)]


@pytest.fixture(scope="module")
def vectors() -> tuple[list[float], list[float]]:
    return make_vector(384, 0), make_vector(384, 1)


@pytest.fixture(scope="module")
def corpus() -> tuple[list[float], list[list[float]]]:
    rng = random.Random(0)
    docs = [[rng.gauss(0, 1) for _ in range(384)] for _ in range(5_000)]
    return docs[0], docs


def test_dot_384_dimensions(benchmark, vectors):
    first, second = vectors
    result = benchmark(dot, first, second)
    assert isinstance(result, float)


def test_norm_384_dimensions(benchmark, vectors):
    result = benchmark(norm, vectors[0])
    assert result > 0


def test_cosine_similarity_384_dimensions(benchmark, vectors):
    first, second = vectors
    result = benchmark(cosine_similarity, first, second)
    assert -1 <= result <= 1


def test_top_k_similar_5k_documents(benchmark, corpus):
    query, docs = corpus
    result = benchmark(top_k_similar, query, docs, 10)
    assert len(result) == 10
    assert result[0][0] == 0
