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


# ---------------------------------------------------------------------------
# Notebook cell 9e, end to end: `base-paper --arms hcad,hcad_single_channel
# --plot` must finish (the reduced-arm figures used to crash in the core-arm
# gate AFTER the whole benchmark had run).
# ---------------------------------------------------------------------------

def _two_arm_cli(monkeypatch, tmp_path, argv):
    import src.config as cfg
    import src.evaluation.base_paper_evaluator as bpe
    import src.evaluation.run_base_paper_benchmark as runner
    import src.wandb_tracking as wt
    from src.config import ARM_LABELS
    from src.main import build_parser
    from tests.test_review_fixes import _scripted_judge

    msgs = lambda q, ctx: [{"role": "user", "content": q}]
    retr = lambda q: [{"id": "d1", "text": f"evidence for {q}", "document": f"evidence for {q}"}]

    def fake_build(arm_ids):
        return {a: runner.BenchmarkArm(a, ARM_LABELS[a], retr, msgs) for a in arm_ids}

    def fake_generate(arm, q, contexts):
        calls["generated"].append(arm.arm_id)
        text = ("HCADANS " if arm.arm_id == "hcad" else "other ") + q + " [Doc 1]"
        return text, {"t_generation": 1.0, "prompt_tokens": 10, "completion_tokens": 5,
                      "prefill_s": 0.1, "decode_s": 0.5, "tokens_per_second": 10.0}

    calls = {"questions": 0, "generated": []}

    def fake_questions(n, pool="test"):
        calls["questions"] += 1
        return [{"question": f"Clinical question number {i}?", "reference": f"ref {i}",
                 "source": "paper_protocol", "difficulty_tier": 1 + i % 3, "pool": pool,
                 "source_chunk_id": str(i)} for i in range(n)]

    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    for name, sub in (("RESULTS_DIR", ""), ("FIGURES_DIR", "figures"), ("TABLES_DIR", "tables")):
        monkeypatch.setattr(cfg, name, tmp_path / sub if sub else tmp_path)
    monkeypatch.setattr(wt, "WANDB_MODE", "disabled")
    monkeypatch.setenv("WANDB_CHECKPOINT_EVERY", "0")
    monkeypatch.delenv("HCAD_EXPECTED_GATE_MODE", raising=False)
    monkeypatch.setattr(runner, "build_arms", fake_build)
    monkeypatch.setattr(runner, "generate_answer", fake_generate)
    monkeypatch.setattr(runner, "generate_paper_protocol_questions", fake_questions)
    monkeypatch.setattr(bpe.MultiJudgeEvaluator, "from_config",
                        classmethod(lambda cls: _scripted_judge()))
    args = build_parser().parse_args(argv)
    args.func(args)
    return calls


def test_two_arm_single_channel_cli_run_with_plot(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCHMARK_CHECKPOINT", "base_paper_checkpoint_single_channel.jsonl")
    monkeypatch.setenv("BENCHMARK_RESULTS_FILE",
                       "base_paper_benchmark_results_single_channel.json")
    _two_arm_cli(monkeypatch, tmp_path, [
        "base-paper", "--samples", "4", "--arms", "hcad,hcad_single_channel", "--plot"])
    stem = "base_paper_benchmark_results_single_channel"
    assert (tmp_path / f"{stem}.json").exists()
    assert (tmp_path / "latency_breakdown_single_channel.json").exists()
    for fig in ("dimension_scores.png", "difficulty_tiers.png", "win_rates.png",
                "latency_performance.png", "latency_breakdown.png"):
        assert (tmp_path / "figures" / stem / fig).exists(), fig
    assert (tmp_path / "tables" / stem / "table3_scores.csv").exists()


def test_reduced_arm_plot_on_main_results_fails_before_the_run(tmp_path, monkeypatch):
    monkeypatch.delenv("BENCHMARK_RESULTS_FILE", raising=False)
    monkeypatch.delenv("BENCHMARK_CHECKPOINT", raising=False)
    calls = {"questions": 0, "generated": []}
    with pytest.raises(SystemExit, match="closed_book, dense and hcad"):
        calls = _two_arm_cli(monkeypatch, tmp_path, [
            "base-paper", "--samples", "4", "--arms", "hcad,hcad_single_channel", "--plot"])
    assert calls["questions"] == 0
    assert not (tmp_path / "base_paper_checkpoint.jsonl").exists()


# ---------------------------------------------------------------------------
# Single-channel ONLY (cell 9e): the 3-channel HCAD-RAG arm is not re-run, its
# per-question results come from the main benchmark's checkpoint.
# ---------------------------------------------------------------------------

_SC_ENV = {"BENCHMARK_CHECKPOINT": "base_paper_checkpoint_single_channel.jsonl",
           "BENCHMARK_RESULTS_FILE": "base_paper_benchmark_results_single_channel.json"}
_SC_ARGV = ["base-paper", "--samples", "4", "--arms", "hcad_single_channel",
            "--reuse-hcad-from", "base_paper_checkpoint.jsonl", "--plot"]


def _run_main_benchmark(monkeypatch, tmp_path):
    monkeypatch.delenv("BENCHMARK_RESULTS_FILE", raising=False)
    monkeypatch.delenv("BENCHMARK_CHECKPOINT", raising=False)
    _two_arm_cli(monkeypatch, tmp_path, [
        "base-paper", "--samples", "4", "--arms", "closed_book,dense,hcad"])
    assert (tmp_path / "base_paper_checkpoint.jsonl").exists()


def test_single_channel_only_reuses_hcad_from_main_checkpoint(tmp_path, monkeypatch):
    import json

    from src.config import ARM_LABELS

    _run_main_benchmark(monkeypatch, tmp_path)
    main_ckpt = (tmp_path / "base_paper_checkpoint.jsonl").read_text(encoding="utf-8")
    for key, value in _SC_ENV.items():
        monkeypatch.setenv(key, value)
    calls = _two_arm_cli(monkeypatch, tmp_path, _SC_ARGV)

    # only the single-channel arm was generated; the main checkpoint is untouched
    assert calls["generated"] == ["hcad_single_channel"] * 4
    assert (tmp_path / "base_paper_checkpoint.jsonl").read_text(encoding="utf-8") == main_ckpt
    rows = [json.loads(line) for line in
            (tmp_path / _SC_ENV["BENCHMARK_CHECKPOINT"]).read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4
    assert all(set(r["arms"]) == {"hcad_single_channel"} and not r["selection"] for r in rows)

    res = json.loads((tmp_path / _SC_ENV["BENCHMARK_RESULTS_FILE"]).read_text(encoding="utf-8"))
    hcad, single = ARM_LABELS["hcad"], ARM_LABELS["hcad_single_channel"]
    assert set(res["scoring_based_assessment"]) == {hcad, single}
    assert res["scoring_based_assessment"][hcad]["overall_score"] > \
        res["scoring_based_assessment"][single]["overall_score"]
    comp = res["statistical_tests"]["comparisons"]["hcad_vs_hcad_single_channel"]
    assert comp["consensus"]["n_paired"] == 4
    assert comp["consensus"]["paired_difference_ci"]["mean_difference"] > 0
    assert res["selection_based_assessment"] == {}
    manifest = res["run_manifest"]
    assert manifest["hcad_reused_from"] == "base_paper_checkpoint.jsonl"
    assert manifest["arms_run_in_this_session"] == ["hcad_single_channel"]
    stem = "base_paper_benchmark_results_single_channel"
    assert (tmp_path / "figures" / stem / "dimension_scores.png").exists()

    # re-running resumes: nothing is generated again
    calls = _two_arm_cli(monkeypatch, tmp_path, _SC_ARGV)
    assert calls["generated"] == []


def test_single_channel_only_fails_before_the_run_without_main_results(tmp_path, monkeypatch):
    for key, value in _SC_ENV.items():
        monkeypatch.setenv(key, value)
    calls = {"generated": []}
    with pytest.raises(RuntimeError, match="Cannot reuse HCAD-RAG results"):
        calls = _two_arm_cli(monkeypatch, tmp_path, _SC_ARGV)
    assert calls["generated"] == []
    assert not (tmp_path / _SC_ENV["BENCHMARK_CHECKPOINT"]).exists()


def test_reuse_refuses_to_append_to_the_reference_checkpoint(tmp_path, monkeypatch):
    _run_main_benchmark(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="own checkpoint"):
        _two_arm_cli(monkeypatch, tmp_path, [
            "base-paper", "--samples", "4", "--arms", "hcad_single_channel",
            "--reuse-hcad-from", "base_paper_checkpoint.jsonl"])


def test_existing_two_arm_checkpoint_keeps_its_head_to_head(tmp_path, monkeypatch):
    """A checkpoint written by the old 2-arm cell still resumes and keeps the
    pairwise verdicts it already paid for."""
    import json

    _run_main_benchmark(monkeypatch, tmp_path)
    for key, value in _SC_ENV.items():
        monkeypatch.setenv(key, value)
    _two_arm_cli(monkeypatch, tmp_path, [
        "base-paper", "--samples", "4", "--arms", "hcad,hcad_single_channel"])
    calls = _two_arm_cli(monkeypatch, tmp_path, _SC_ARGV)
    assert calls["generated"] == []
    res = json.loads((tmp_path / _SC_ENV["BENCHMARK_RESULTS_FILE"]).read_text(encoding="utf-8"))
    assert res["selection_based_assessment"]["hcad_vs_hcad_single_channel"]["n"] == 4
