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
def vectors() -> tuple[list[float], list[float], list[list[float]]]:
    query = make_vector(384, seed=0)
    other = make_vector(384, seed=1)
    corpus = [make_vector(384, seed=i) for i in range(500)]
    return query, other, corpus


def test_benchmark_dot(benchmark, vectors):
    query, other, _ = vectors
    result = benchmark(dot, query, other)
    assert result != 0


def test_benchmark_norm(benchmark, vectors):
    query, _, _ = vectors
    result = benchmark(norm, query)
    assert result > 0


def test_benchmark_cosine_similarity(benchmark, vectors):
    query, other, _ = vectors
    result = benchmark(cosine_similarity, query, other)
    assert -1 <= result <= 1


def test_benchmark_top_k_small_corpus(benchmark, vectors):
    query, _, corpus = vectors
    result = benchmark(top_k_similar, query, corpus[:50], 10)
    assert len(result) == 10


def test_benchmark_top_k_large_corpus(benchmark, vectors):
    query, _, corpus = vectors
    result = benchmark(top_k_similar, query, corpus, 10)
    assert len(result) == 10
