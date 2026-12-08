"""Phase 5 config: collections per variant and the retrieval/rerank/gate invariants.

Every test builds Settings(...) with kwargs. Kwargs have the highest precedence and are
deep-merged with configs/settings.yaml, so each test sets only the keys it is about and is
not affected by LEXSC_* variables in your shell (e.g. LEXSC_QDRANT__URL for the server run).
"""

import pytest
from pydantic import ValidationError

from lexsc.config import Settings


def make(**sections) -> Settings:
    return Settings(**sections)


# ------------------------------------------------------------------ collections / variant


def test_collection_name_from_prefix_and_variant():
    s = make(qdrant={"collection_prefix": "lexsc_judgments", "variant": "paragraph"})
    assert s.qdrant.collection_name == "lexsc_judgments_paragraph"


def test_hyphenated_variant_becomes_underscore():
    s = make(qdrant={"collection_prefix": "lexsc_judgments", "variant": "paragraph-noheader"})
    assert s.qdrant.collection_name == "lexsc_judgments_paragraph_noheader"


def test_collection_for_other_variant():
    s = make(qdrant={"collection_prefix": "lexsc_judgments", "variant": "paragraph"})
    assert s.qdrant.collection_for("fixed") == "lexsc_judgments_fixed"


def test_unknown_variant_rejected():
    with pytest.raises(ValidationError, match="variant"):
        make(qdrant={"variant": "sentences"})


def test_old_collection_key_rejected():
    # The key was renamed to collection_prefix; extra="forbid" turns a stale key into an error.
    with pytest.raises(ValidationError, match="collection"):
        make(qdrant={"collection": "lexsc_judgments"})


def test_collection_prefix_charset():
    with pytest.raises(ValidationError, match="collection_prefix"):
        make(qdrant={"collection_prefix": "lexsc judgments"})


def test_vector_names_must_differ():
    with pytest.raises(ValidationError, match="must differ"):
        make(qdrant={"dense_vector_name": "v", "sparse_vector_name": "v"})


def test_variant_env_override(monkeypatch):
    # The ablation workflow: one env var switches the collection (and the input dir).
    monkeypatch.setenv("LEXSC_QDRANT__VARIANT", "fixed")
    s = make(qdrant={"collection_prefix": "lexsc_judgments"})
    assert s.qdrant.collection_name == "lexsc_judgments_fixed"


def test_qdrant_path_is_absolute():
    assert make().qdrant.path.is_absolute()


# ------------------------------------------------------------------ embedding knobs


def test_parallel_zero_allowed_negative_rejected():
    assert make(embedding={"parallel": 0}).embedding.parallel == 0
    with pytest.raises(ValidationError, match="parallel"):
        make(embedding={"parallel": -1})


def test_threads_must_be_positive():
    with pytest.raises(ValidationError, match="threads"):
        make(embedding={"threads": 0})


# ------------------------------------------------------------------ retrieval / rerank / gate


def test_top_k_must_fit_prefetch():
    with pytest.raises(ValidationError, match="prefetch_limit"):
        make(retrieval={"prefetch_limit": 20, "top_k": 30})


def test_top_n_must_fit_top_k():
    with pytest.raises(ValidationError, match="top_n"):
        make(retrieval={"prefetch_limit": 50, "top_k": 5}, rerank={"top_n": 6})


@pytest.mark.parametrize("score", [-0.1, 1.5, 3])
def test_gate_score_on_sigmoid_scale(score):
    with pytest.raises(ValidationError, match="min_rerank_score"):
        make(gate={"min_rerank_score": score})


def test_min_sources_must_fit_top_n():
    with pytest.raises(ValidationError, match="min_sources"):
        make(rerank={"top_n": 3}, gate={"min_sources": 4})


def test_yaml_defaults_are_consistent():
    # The shipped settings.yaml itself must pass every invariant.
    s = make()
    assert s.retrieval.top_k <= s.retrieval.prefetch_limit
    assert s.gate.min_sources <= s.rerank.top_n <= s.retrieval.top_k
    assert 0 <= s.gate.min_rerank_score <= 1


def test_embeddings_dir_absolute_and_cuda_off_by_default():
    s = make(embedding={"cuda": False})
    assert s.data.embeddings_dir.is_absolute()
    assert s.data.embeddings_dir.name == "embeddings"
    assert s.embedding.cuda is False


def test_rerank_candidates_bounds():
    with pytest.raises(ValidationError, match="candidates"):
        make(rerank={"candidates": 4, "top_n": 6})
    with pytest.raises(ValidationError, match="candidates"):
        make(retrieval={"prefetch_limit": 50, "top_k": 10}, rerank={"candidates": 20})


def test_rerank_max_length_key_removed():
    # fastembed fixes truncation at 512; the old key must not silently linger in a YAML.
    with pytest.raises(ValidationError, match="max_length"):
        make(rerank={"max_length": 512})
