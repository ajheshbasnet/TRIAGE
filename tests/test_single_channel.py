"""Single-channel vs 3-channel HCAD representation (HCAD_SINGLE_CHANNEL).

The single-channel arm must change ONLY the representation: the query and
every candidate become one unified 1 x d full-text vector instead of the
decoupled [E; R; M] matrix. Candidate pool, hybrid weighting, filter and
gate stay the same, and the toggle is scoped per call so one shared
retriever can serve both arms. All tests run offline with stubs.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_hybrid_retrieval import _make_retriever

QUERY = "Is Metformin contraindicated in renal failure?"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("HCAD_SINGLE_CHANNEL", raising=False)


def _spy_decoupling(r):
    calls = {"decouple": 0, "decouple_batch": 0}
    dec = r._decoupler
    orig_one, orig_batch = dec.decouple, dec.decouple_batch

    def one(*a, **kw):
        calls["decouple"] += 1
        return orig_one(*a, **kw)

    def batch(*a, **kw):
        calls["decouple_batch"] += 1
        return orig_batch(*a, **kw)

    dec.decouple, dec.decouple_batch = one, batch
    return calls


def _single_channel_retriever(monkeypatch):
    r, gold = _make_retriever(monkeypatch, gold_dense=0.95)
    # the real encoder gives the same query vector to encode_texts() and to
    # the dense channel's model.encode(); make the stub agree
    r._decoupler._dense[QUERY] = r._decoupler._model.encode([QUERY])[0]
    return r, gold


# ---------------------------------------------------------------------------
# Config / arm registry
# ---------------------------------------------------------------------------

def test_toggle_and_arm_registry(monkeypatch):
    from src.config import (ABLATION_ARMS, ABLATION_ENV, ARM_LABELS, ARM_SHORT_LABELS,
                            HCAD_VARIANT_ARMS, single_channel_enabled)
    from src.evaluation.run_base_paper_benchmark import resolve_arms

    assert not single_channel_enabled()
    for key, value in ABLATION_ENV["hcad_single_channel"].items():
        monkeypatch.setenv(key, value)
    assert single_channel_enabled()

    assert "hcad_single_channel" in ARM_LABELS and "hcad_single_channel" in ARM_SHORT_LABELS
    assert "hcad_single_channel" in HCAD_VARIANT_ARMS
    # explicit opt-in: --ablations keeps its existing composition and cost
    assert "hcad_single_channel" not in ABLATION_ARMS
    assert "hcad_single_channel" not in resolve_arms(["closed_book", "hcad"], include_ablations=True)
    assert resolve_arms(["hcad", "hcad_single_channel"]) == ["hcad", "hcad_single_channel"]
    # hcad_no_decoupling keeps its legacy meaning (w_d = 1)
    assert ABLATION_ENV["hcad_no_decoupling"] == {"HCAD_DENSE_WEIGHT": "1.0"}


def test_config_fingerprint_unchanged_unless_single_channel(monkeypatch):
    from src.evaluation.run_base_paper_benchmark import _hcad_config_id

    default_id = _hcad_config_id()
    assert "1ch" not in default_id, "existing checkpoints must keep resuming"
    monkeypatch.setenv("HCAD_SINGLE_CHANNEL", "1")
    assert _hcad_config_id() == default_id + "|1ch=1"


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

def test_single_channel_uses_unified_vector(monkeypatch):
    r, _ = _single_channel_retriever(monkeypatch)
    calls = _spy_decoupling(r)
    monkeypatch.setenv("HCAD_SINGLE_CHANNEL", "1")
    r.retrieve(QUERY)

    assert calls == {"decouple": 0, "decouple_batch": 0}, "no [E; R; M] decoupling"
    assert np.asarray(r._last_query_presence).all()
    assert np.asarray(r._last_candidate_presence).all()

    q = r._decoupler.encode_texts([QUERY])[0]
    pool = r._last_candidate_pool
    docs = r._decoupler.encode_texts([c["document"] for c in pool])
    # all three rows identical -> masked channel score == plain cosine
    assert np.allclose(r._last_channel_sims, r._last_channel_sims[:, :1], atol=1e-6)
    assert np.allclose([c["phi_struct"] for c in pool], docs @ q, atol=1e-5)
    # the hybrid weighting is untouched (structured half keeps 1 - w_d)
    assert r._last_dense_weight == pytest.approx(0.5)


def test_single_channel_keeps_candidate_pool_and_scoring_path(monkeypatch):
    r, _ = _single_channel_retriever(monkeypatch)
    r.retrieve(QUERY)
    three_channel_pool = [c["document"] for c in r._last_candidate_pool]
    three_channel_dense = np.array(r._last_dense_sims)

    monkeypatch.setenv("HCAD_SINGLE_CHANNEL", "1")
    r.retrieve(QUERY)
    assert [c["document"] for c in r._last_candidate_pool] == three_channel_pool
    assert np.allclose(r._last_dense_sims, three_channel_dense)


def test_toggle_is_scoped_per_call_on_a_shared_retriever(monkeypatch):
    from src.config import ABLATION_ENV
    from src.evaluation.run_base_paper_benchmark import _env_overrides

    r, _ = _single_channel_retriever(monkeypatch)
    calls = _spy_decoupling(r)
    with _env_overrides(ABLATION_ENV["hcad_single_channel"]):
        r.retrieve(QUERY)
    assert calls["decouple"] == 0
    assert "HCAD_SINGLE_CHANNEL" not in os.environ
    r.retrieve(QUERY)
    assert calls == {"decouple": 1, "decouple_batch": 1}, "3-channel path restored"


def test_constructor_flag_still_selects_single_channel(monkeypatch):
    r, _ = _single_channel_retriever(monkeypatch)
    r.enable_decoupling = False
    calls = _spy_decoupling(r)
    r.retrieve(QUERY)
    assert calls == {"decouple": 0, "decouple_batch": 0}


# ---------------------------------------------------------------------------
# Benchmark wiring (polarity corpus + NevIR/ExcluIR pair scorers)
# ---------------------------------------------------------------------------

class _EnvRecordingHCAD:
    """Stub retriever: scores depend on HCAD_SINGLE_CHANNEL, calls are logged."""

    def __init__(self):
        self.seen = []
        self._last_candidate_pool = None
        self._last_phi_scores = None
        self._cross_encoder = None

    def _get_candidate_contexts(self, *a, **kw):
        return []

    def retrieve(self, query):
        single = os.environ.get("HCAD_SINGLE_CHANNEL") == "1"
        self.seen.append(single)
        pool = self._get_candidate_contexts()
        self._last_candidate_pool = pool
        n = len(pool)
        # single-channel reverses the order so the two arms differ
        self._last_phi_scores = np.arange(n, dtype=np.float32)[::-1 if single else 1]
        return []


def test_pair_scorer_runs_single_channel_under_override():
    from src.evaluation.external_benchmarks import _make_pair_scorers

    hcad = _EnvRecordingHCAD()
    scorers = _make_pair_scorers(["hcad", "hcad_single_channel"], hcad_retriever=hcad)
    a3, b3 = scorers["hcad"]("q", "doc a", "doc b")
    a1, b1 = scorers["hcad_single_channel"]("q", "doc a", "doc b")
    assert hcad.seen == [False, True]
    assert (a3, b3) == (0.0, 1.0) and (a1, b1) == (1.0, 0.0)
    assert "HCAD_SINGLE_CHANNEL" not in os.environ


def test_polarity_corpus_runs_both_representations(tmp_path):
    from src.evaluation.polarity_benchmark import run_polarity_benchmark

    hcad = _EnvRecordingHCAD()
    payload = run_polarity_benchmark(
        arms=["hcad", "hcad_single_channel"], hcad_retriever=hcad,
        output_path=tmp_path / "polarity_1ch.json")
    assert set(payload["arms"]) == {"hcad", "hcad_single_channel"}
    assert "hcad_vs_hcad_single_channel" in payload["significance_mcnemar_polarity_error"]
    n = payload["n_queries"]
    assert hcad.seen == [False] * n + [True] * n
    assert "HCAD_SINGLE_CHANNEL" not in os.environ
    assert (tmp_path / "polarity_1ch.json").exists()


def test_store_polarity_reports_paired_significance(monkeypatch, tmp_path):
    import src.core.hcad_retriever as hr
    from src.evaluation import polarity_benchmark as pb

    seen = []

    class _StoreHCAD:
        def __init__(self, **_):
            pass

        def retrieve(self, q):
            seen.append(os.environ.get("HCAD_SINGLE_CHANNEL") == "1")
            return []

    monkeypatch.setattr(hr, "HCADRetriever", _StoreHCAD)
    payload = pb.run_store_polarity_benchmark(
        arms=("hcad", "hcad_single_channel"), output_path=tmp_path / "store.json")
    assert "hcad_vs_hcad_single_channel" in payload["significance_mcnemar_polarity_error"]
    n = payload["n_queries"]
    assert seen == [False] * n + [True] * n
