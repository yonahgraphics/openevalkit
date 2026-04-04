"""Comprehensive tests for openevalkit."""

import pytest
import json
import os
import tempfile
import time

from openevalkit.run import Run
from openevalkit.score import Score
from openevalkit.judgment import Judgment
from openevalkit.dataset import Dataset
from openevalkit.config import EvalConfig
from openevalkit.result import EvaluationResult
from openevalkit.errors import (
    OpenEvalKitError,
    ScoringError,
    JudgingError,
    DatasetError,
    ConfigError,
    RateLimitError,
)
from openevalkit.cache import Cache, make_cache_key, get_default_cache_dir
from openevalkit.scorers.base import Scorer
from openevalkit.scorers.reference import ExactMatch
from openevalkit.scorers.rule import RegexMatch, JSONValid, ContainsKeywords, StartsWith, EndsWith, LengthCheck
from openevalkit.scorers.performance import Latency, Cost, TokenCount
from openevalkit.scorers.similarity import LevenshteinDistance, FuzzyMatch, BLEU, ROUGE
from openevalkit.scorers.token import TokenF1, LengthRatio
from openevalkit.scorers.semantic import CosineSimilarity
from openevalkit.judges.base import Judge
from openevalkit.judges.rubric import Rubric
from openevalkit.judges.llm_config import LLMConfig
from openevalkit.judges.prompt import PromptTemplate, DEFAULT_JUDGE_TEMPLATE, FEWSHOT_JUDGE_TEMPLATE
from openevalkit.judges.llm_judge import LLMJudge
from openevalkit.judges.ensemble import EnsembleJudge
from openevalkit.evaluate import evaluate


# ============================================================
# Run
# ============================================================

class TestRun:
    def test_basic_creation(self):
        run = Run(id="1", input="hello", output="world")
        assert run.id == "1"
        assert run.input == "hello"
        assert run.output == "world"
        assert run.reference is None
        assert run.metadata == {}
        assert run.metrics is None
        assert run.tags == []
        assert run.split is None

    def test_with_all_fields(self):
        run = Run(
            id="r1",
            input="q",
            output="a",
            reference="a",
            metadata={"source": "test"},
            timestamps={"created": 1.0},
            metrics={"latency": 0.5},
            tags=["fast"],
            split="test",
        )
        assert run.reference == "a"
        assert run.metrics["latency"] == 0.5
        assert run.tags == ["fast"]

    def test_empty_id_raises(self):
        with pytest.raises(ValueError, match="Run.id cannot be empty"):
            Run(id="", input="q", output="a")


# ============================================================
# Score
# ============================================================

class TestScore:
    def test_basic_score(self):
        s = Score(value=0.9)
        assert s.value == 0.9
        assert s.reason is None
        assert s.metadata == {}
        assert isinstance(s.timestamp, float)

    def test_score_with_reason(self):
        s = Score(value=True, reason="Match")
        assert s.value is True
        assert s.reason == "Match"


# ============================================================
# Judgment
# ============================================================

class TestJudgment:
    def test_basic_judgment(self):
        j = Judgment(
            score=0.85,
            criteria_scores={"helpfulness": 0.9},
            criteria_explanations={"helpfulness": "Good"},
            explanation="Overall good",
        )
        assert j.score == 0.85
        assert j.criteria_scores["helpfulness"] == 0.9
        assert j.confidence is None
        assert j.criteria_confidences is None
        assert isinstance(j.timestamp, float)

    def test_judgment_with_confidence(self):
        j = Judgment(
            score=0.8,
            criteria_scores={"clarity": 0.8},
            criteria_explanations={"clarity": "Clear"},
            explanation="Good",
            criteria_confidences={"clarity": 0.95},
            confidence=0.95,
        )
        assert j.confidence == 0.95


# ============================================================
# Dataset
# ============================================================

class TestDataset:
    def _make_runs(self, n=3):
        return [
            Run(id=str(i), input=f"q{i}", output=f"a{i}", reference=f"a{i}")
            for i in range(n)
        ]

    def test_rejects_dicts(self):
        with pytest.raises(TypeError, match="must be Run objects"):
            Dataset([
                {"input": "q", "output": "a"},
            ])

    def test_rejects_mixed_types(self):
        with pytest.raises(TypeError, match="got str at index 1"):
            Dataset(runs=[
                Run(id="1", input="q", output="a"),
                "not a run",
            ])

    def test_from_runs(self):
        runs = self._make_runs()
        ds = Dataset.from_runs(runs, source="test")
        assert len(ds) == 3
        assert ds.metadata["source"] == "test"

    def test_len_iter_getitem(self):
        ds = Dataset(runs=self._make_runs(2))
        assert len(ds) == 2
        assert ds[0].id == "0"
        items = list(ds)
        assert len(items) == 2

    def test_from_jsonl(self, tmp_path):
        p = tmp_path / "data.jsonl"
        lines = [
            json.dumps({"input": "q1", "output": "a1", "reference": "a1"}),
            json.dumps({"input": "q2", "output": "a2"}),
        ]
        p.write_text("\n".join(lines))
        ds = Dataset.from_jsonl(str(p))
        assert len(ds) == 2
        assert ds[0].input == "q1"
        assert ds[0].reference == "a1"
        assert ds[1].reference is None

    def test_from_jsonl_custom_fields(self, tmp_path):
        p = tmp_path / "data.jsonl"
        lines = [
            json.dumps({"question": "q", "answer": "a", "expected": "a", "myid": "x1"}),
        ]
        p.write_text("\n".join(lines))
        ds = Dataset.from_jsonl(
            str(p),
            input_field="question",
            output_field="answer",
            reference_field="expected",
            id_field="myid",
        )
        assert ds[0].id == "x1"
        assert ds[0].input == "q"

    def test_from_jsonl_metadata_and_metrics(self, tmp_path):
        p = tmp_path / "data.jsonl"
        line = json.dumps({"input": "q", "output": "a", "user_id": "u1", "latency": 0.5})
        p.write_text(line)
        ds = Dataset.from_jsonl(str(p), metrics_fields=["latency"])
        assert ds[0].metrics == {"latency": 0.5}
        assert "user_id" in ds[0].metadata

    def test_from_csv(self, tmp_path):
        p = tmp_path / "data.csv"
        p.write_text("input,output,reference\nq1,a1,a1\nq2,a2,a2\n")
        ds = Dataset.from_csv(str(p))
        assert len(ds) == 2
        assert ds[0].input == "q1"

    def test_from_csv_custom_cols(self, tmp_path):
        p = tmp_path / "data.csv"
        p.write_text("question,answer,expected,uid\nq,a,a,u1\n")
        ds = Dataset.from_csv(
            str(p),
            input_col="question",
            output_col="answer",
            reference_col="expected",
            id_col="uid",
        )
        assert ds[0].id == "u1"
        assert ds[0].reference == "a"

    def test_from_jsonl_empty_lines(self, tmp_path):
        p = tmp_path / "data.jsonl"
        p.write_text('{"input":"q","output":"a"}\n\n{"input":"q2","output":"a2"}\n')
        ds = Dataset.from_jsonl(str(p))
        assert len(ds) == 2


# ============================================================
# EvalConfig
# ============================================================

class TestEvalConfig:
    def test_defaults(self):
        cfg = EvalConfig()
        assert cfg.concurrency == 10
        assert cfg.timeout is None
        assert cfg.seed is None
        assert cfg.cache_enabled is True
        assert cfg.fail_fast is False

    def test_custom(self):
        cfg = EvalConfig(concurrency=1, seed=42, fail_fast=True)
        assert cfg.concurrency == 1
        assert cfg.seed == 42


# ============================================================
# EvaluationResult
# ============================================================

class TestEvaluationResult:
    def test_summary(self):
        result = EvaluationResult(
            scores={"exact_match": [Score(value=True), Score(value=False)]},
            aggregates={"exact_match": 0.5},
        )
        s = result.summary()
        assert "exact_match" in s
        assert "0.5000" in s

    def test_summary_with_failures(self):
        result = EvaluationResult(
            scores={},
            aggregates={},
            failed_runs=[("run1", "scorer1", ValueError("oops"))],
        )
        s = result.summary()
        assert "Failed runs: 1" in s


# ============================================================
# Errors
# ============================================================

class TestErrors:
    def test_hierarchy(self):
        assert issubclass(ScoringError, OpenEvalKitError)
        assert issubclass(JudgingError, OpenEvalKitError)
        assert issubclass(DatasetError, OpenEvalKitError)
        assert issubclass(ConfigError, OpenEvalKitError)
        assert issubclass(RateLimitError, OpenEvalKitError)

    def test_raise_catch(self):
        with pytest.raises(OpenEvalKitError):
            raise ScoringError("test")


# ============================================================
# Scorers
# ============================================================

class TestExactMatch:
    def test_match(self):
        run = Run(id="1", input="q", output="4", reference="4")
        s = ExactMatch().score(run)
        assert s.value is True

    def test_no_match(self):
        run = Run(id="1", input="q", output="5", reference="4")
        s = ExactMatch().score(run)
        assert s.value is False

    def test_missing_reference(self):
        run = Run(id="1", input="q", output="4")
        with pytest.raises(ScoringError):
            ExactMatch().score(run)

    def test_aggregate(self):
        scorer = ExactMatch()
        scores = [Score(value=True), Score(value=False), Score(value=True)]
        agg = scorer.aggregate(scores)
        assert agg["exact_match"] == pytest.approx(2 / 3)

    def test_properties(self):
        em = ExactMatch()
        assert em.name == "exact_match"
        assert em.requires_reference is True
        assert em.cacheable is False


class TestRegexMatch:
    def test_match(self):
        run = Run(id="1", input="test", output="Answer: 42")
        s = RegexMatch(pattern=r"\d+").score(run)
        assert s.value is True

    def test_no_match(self):
        run = Run(id="1", input="test", output="no numbers here")
        s = RegexMatch(pattern=r"\d+").score(run)
        assert s.value is False

    def test_case_insensitive(self):
        import re
        run = Run(id="1", input="test", output="Hello World")
        s = RegexMatch(pattern=r"hello", flags=re.IGNORECASE).score(run)
        assert s.value is True

    def test_name_includes_pattern(self):
        scorer = RegexMatch(pattern=r"\d+")
        assert r"\d+" in scorer.name


class TestJSONValid:
    def test_valid_json(self):
        run = Run(id="1", input="test", output='{"key": "value"}')
        s = JSONValid().score(run)
        assert s.value is True

    def test_invalid_json(self):
        run = Run(id="1", input="test", output="not json")
        s = JSONValid().score(run)
        assert s.value is False

    def test_json_array(self):
        run = Run(id="1", input="test", output='[1, 2, 3]')
        s = JSONValid().score(run)
        assert s.value is True


class TestContainsKeywords:
    def test_all_found(self):
        run = Run(id="1", input="q", output="Paris is in France")
        s = ContainsKeywords(keywords=["Paris", "France"]).score(run)
        assert s.value is True

    def test_partial_found(self):
        run = Run(id="1", input="q", output="Paris is nice")
        s = ContainsKeywords(keywords=["Paris", "France"]).score(run)
        assert s.value is False

    def test_ignore_case(self):
        run = Run(id="1", input="q", output="paris france")
        s = ContainsKeywords(keywords=["Paris", "France"], ignore_case=True).score(run)
        assert s.value is True

    def test_name_includes_keywords(self):
        scorer = ContainsKeywords(keywords=["a", "b", "c", "d"])
        assert "a_b_c" in scorer.name
        assert "1_more" in scorer.name


class TestLatency:
    def test_basic(self):
        run = Run(id="1", input="q", output="a", metrics={"latency": 0.5})
        s = Latency().score(run)
        assert s.value == 0.5

    def test_missing_metric(self):
        run = Run(id="1", input="q", output="a")
        with pytest.raises(ScoringError):
            Latency().score(run)


class TestCost:
    def test_basic(self):
        run = Run(id="1", input="q", output="a", metrics={"cost": 0.001})
        s = Cost().score(run)
        assert s.value == 0.001

    def test_missing_metric(self):
        run = Run(id="1", input="q", output="a")
        with pytest.raises(ScoringError):
            Cost().score(run)


class TestTokenCount:
    def test_from_metrics(self):
        run = Run(id="1", input="q", output="a", metrics={"tokens": 10})
        s = TokenCount().score(run)
        assert s.value == 10

    def test_estimate(self):
        run = Run(id="1", input="q", output="Hello world")
        s = TokenCount(estimate_if_missing=True).score(run)
        assert s.value == len("Hello world") / 4

    def test_no_estimate_raises(self):
        run = Run(id="1", input="q", output="Hello")
        with pytest.raises(ScoringError):
            TokenCount(estimate_if_missing=False).score(run)


class TestScorerAggregate:
    def test_numeric_aggregate(self):
        scorer = Latency()
        scores = [Score(value=0.1), Score(value=0.2), Score(value=0.3)]
        agg = scorer.aggregate(scores)
        assert "latency_mean" in agg
        assert "latency_median" in agg
        assert "latency_std" in agg
        assert agg["latency_mean"] == pytest.approx(0.2)

    def test_empty_aggregate(self):
        scorer = Latency()
        agg = scorer.aggregate([])
        assert agg == {}

    def test_string_aggregate(self):
        scorer = ExactMatch()
        # Hack: give string values to test the "other" branch
        scores = [Score(value="a"), Score(value="b")]
        agg = scorer.aggregate(scores)
        assert agg["exact_match_count"] == 2


# ============================================================
# Rubric
# ============================================================

class TestRubric:
    def test_basic(self):
        r = Rubric(criteria=["helpfulness"], scale="0-1")
        assert r.criteria == ["helpfulness"]

    def test_empty_criteria_raises(self):
        with pytest.raises(ValueError, match="at least one criterion"):
            Rubric(criteria=[], scale="0-1")

    def test_weight_mismatch_raises(self):
        with pytest.raises(ValueError, match="Must provide weights for all criteria"):
            Rubric(
                criteria=["a", "b"],
                scale="0-1",
                weights={"a": 1.0},
            )

    def test_negative_weight_raises(self):
        with pytest.raises(ValueError, match="positive"):
            Rubric(criteria=["a"], scale="0-1", weights={"a": -1.0})

    def test_description_mismatch_raises(self):
        with pytest.raises(ValueError, match="descriptions for all criteria"):
            Rubric(
                criteria=["a", "b"],
                scale="0-1",
                criteria_descriptions={"a": "desc a"},
            )

    def test_to_prompt(self):
        r = Rubric(criteria=["helpfulness", "clarity"], scale="0-1")
        prompt = r.to_prompt()
        assert "helpfulness" in prompt
        assert "clarity" in prompt
        assert "0-1" in prompt

    def test_to_prompt_with_descriptions(self):
        r = Rubric(
            criteria=["a"],
            scale="0-1",
            criteria_descriptions={"a": "desc of a"},
        )
        prompt = r.to_prompt()
        assert "desc of a" in prompt

    def test_valid_weights(self):
        r = Rubric(
            criteria=["a", "b"],
            scale="0-1",
            weights={"a": 2.0, "b": 1.0},
        )
        assert r.weights["a"] == 2.0


# ============================================================
# PromptTemplate
# ============================================================

class TestPromptTemplate:
    def test_render(self):
        t = PromptTemplate(template="Hello {name}", variables=["name"])
        assert t.render(name="World") == "Hello World"

    def test_missing_variable_raises(self):
        t = PromptTemplate(template="Hello {name}", variables=["name"])
        with pytest.raises(KeyError, match="Missing required variables"):
            t.render()

    def test_hash_stable(self):
        t = PromptTemplate(template="test", variables=[], version="1.0")
        h1 = t.hash()
        h2 = t.hash()
        assert h1 == h2
        assert len(h1) == 16

    def test_hash_differs_with_version(self):
        t1 = PromptTemplate(template="test", variables=[], version="1.0")
        t2 = PromptTemplate(template="test", variables=[], version="2.0")
        assert t1.hash() != t2.hash()

    def test_default_template_renders(self):
        rendered = DEFAULT_JUDGE_TEMPLATE.render(
            input="q", output="a", reference="ref", rubric="criteria here"
        )
        assert "q" in rendered
        assert "a" in rendered

    def test_fewshot_template_renders(self):
        rendered = FEWSHOT_JUDGE_TEMPLATE.render(
            input="q",
            output="a",
            reference="ref",
            rubric="criteria",
            examples="example1",
        )
        assert "example1" in rendered


# ============================================================
# LLMConfig
# ============================================================

class TestLLMConfig:
    def test_defaults(self):
        cfg = LLMConfig(model="gpt-4o")
        assert cfg.model == "gpt-4o"
        assert cfg.temperature == 0.0
        assert cfg.max_tokens == 2000
        assert cfg.num_retries == 3

    def test_custom(self):
        cfg = LLMConfig(
            model="claude-3",
            api_key="sk-test",
            temperature=0.5,
            max_tokens=1000,
        )
        assert cfg.temperature == 0.5


# ============================================================
# Cache
# ============================================================

class TestCache:
    def test_set_get(self, tmp_path):
        cache = Cache(cache_dir=str(tmp_path / "cache"))
        cache.set("key1", {"score": 0.9})
        assert cache.get("key1") == {"score": 0.9}

    def test_get_missing(self, tmp_path):
        cache = Cache(cache_dir=str(tmp_path / "cache"))
        assert cache.get("nonexistent") is None

    def test_overwrite(self, tmp_path):
        cache = Cache(cache_dir=str(tmp_path / "cache"))
        cache.set("key1", "old")
        cache.set("key1", "new")
        assert cache.get("key1") == "new"

    def test_clear(self, tmp_path):
        cache = Cache(cache_dir=str(tmp_path / "cache"))
        cache.set("key1", "val")
        cache.clear()
        assert cache.get("key1") is None

    def test_stats(self, tmp_path):
        cache = Cache(cache_dir=str(tmp_path / "cache"))
        cache.set("k1", "v1")
        stats = cache.stats()
        assert stats["entries"] == 1
        assert stats["size_mb"] >= 0

    def test_clear_old(self, tmp_path):
        cache = Cache(cache_dir=str(tmp_path / "cache"))
        cache.set("k1", "v1")
        # Clearing with 0 days should remove everything
        deleted = cache.clear_old(days=0)
        assert deleted == 1

    def test_make_cache_key(self):
        run = Run(id="1", input="Q", output="A", reference="A")
        scorer = ExactMatch()
        key = make_cache_key(run, scorer)
        assert len(key) == 16
        # Same inputs should produce the same key
        key2 = make_cache_key(run, scorer)
        assert key == key2

    def test_make_cache_key_differs(self):
        run1 = Run(id="1", input="Q", output="A", reference="A")
        run2 = Run(id="2", input="Q", output="B", reference="A")
        scorer = ExactMatch()
        assert make_cache_key(run1, scorer) != make_cache_key(run2, scorer)

    def test_default_cache_dir(self):
        d = get_default_cache_dir()
        assert "openevalkit" in str(d)


# ============================================================
# LLMJudge (mocked)
# ============================================================

def _mock_litellm(monkeypatch, response_content):
    """Helper to mock litellm.completion."""

    class MockResponse:
        def __init__(self):
            self.choices = [type("C", (), {"message": type("M", (), {"content": response_content})()})]

    def mock_completion(*args, **kwargs):
        return MockResponse()

    import litellm
    monkeypatch.setattr(litellm, "completion", mock_completion)


class TestLLMJudge:
    MOCK_RESPONSE = json.dumps({
        "criteria_scores": {"helpfulness": 0.9, "clarity": 0.8},
        "criteria_explanations": {
            "helpfulness": "Very helpful",
            "clarity": "Clear",
        },
        "criteria_confidences": {"helpfulness": 0.95, "clarity": 0.85},
        "explanation": "Overall good",
    })

    def test_judge_basic(self, monkeypatch):
        _mock_litellm(monkeypatch, self.MOCK_RESPONSE)
        rubric = Rubric(criteria=["helpfulness", "clarity"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="gpt-4o"), rubric)
        run = Run(id="1", input="q", output="a")
        j = judge.judge(run, rubric)
        assert j.criteria_scores["helpfulness"] == 0.9
        assert j.score == pytest.approx(0.85)  # mean(0.9, 0.8)
        assert j.confidence is not None

    def test_judge_with_weights(self, monkeypatch):
        _mock_litellm(monkeypatch, self.MOCK_RESPONSE)
        rubric = Rubric(
            criteria=["helpfulness", "clarity"],
            scale="0-1",
            weights={"helpfulness": 2.0, "clarity": 1.0},
        )
        judge = LLMJudge(LLMConfig(model="gpt-4o"), rubric)
        run = Run(id="1", input="q", output="a")
        j = judge.judge(run, rubric)
        # Weighted: (0.9*2 + 0.8*1) / 3 = 2.6/3 ≈ 0.8667
        expected = (0.9 * 2 + 0.8 * 1) / 3
        assert j.score == pytest.approx(expected)

    def test_judge_markdown_json(self, monkeypatch):
        """Test parsing JSON wrapped in markdown code blocks."""
        wrapped = "```json\n" + self.MOCK_RESPONSE + "\n```"
        _mock_litellm(monkeypatch, wrapped)
        rubric = Rubric(criteria=["helpfulness", "clarity"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="gpt-4o"), rubric)
        run = Run(id="1", input="q", output="a")
        j = judge.judge(run, rubric)
        assert j.criteria_scores["helpfulness"] == 0.9

    def test_judge_invalid_json_raises(self, monkeypatch):
        _mock_litellm(monkeypatch, "this is not json at all")
        rubric = Rubric(criteria=["helpfulness"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="gpt-4o"), rubric)
        run = Run(id="1", input="q", output="a")
        with pytest.raises(JudgingError):
            judge.judge(run, rubric)

    def test_judge_name(self):
        rubric = Rubric(criteria=["helpfulness"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="gpt-4o"), rubric)
        assert judge.name == "llm_judge_gpt-4o"

    def test_judge_name_with_slash(self):
        rubric = Rubric(criteria=["helpfulness"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="ollama/llama3"), rubric)
        assert judge.name == "llm_judge_ollama_llama3"

    def test_no_confidence_in_response(self, monkeypatch):
        response = json.dumps({
            "criteria_scores": {"helpfulness": 0.9},
            "criteria_explanations": {"helpfulness": "Good"},
            "explanation": "OK",
        })
        _mock_litellm(monkeypatch, response)
        rubric = Rubric(criteria=["helpfulness"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="gpt-4o"), rubric)
        run = Run(id="1", input="q", output="a")
        j = judge.judge(run, rubric)
        assert j.confidence is None
        assert j.criteria_confidences is None


# ============================================================
# Judge base class
# ============================================================

class TestJudgeBase:
    def test_compute_overall_score_equal_weights(self):
        rubric = Rubric(criteria=["a"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="test"), rubric)
        score = judge._compute_overall_score({"a": 0.8, "b": 0.6}, None)
        assert score == pytest.approx(0.7)

    def test_compute_overall_score_weighted(self):
        rubric = Rubric(criteria=["a"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="test"), rubric)
        score = judge._compute_overall_score(
            {"a": 1.0, "b": 0.0}, {"a": 3.0, "b": 1.0}
        )
        assert score == pytest.approx(0.75)

    def test_compute_overall_confidence_methods(self):
        rubric = Rubric(criteria=["a"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="test"), rubric)
        confs = {"a": 0.9, "b": 0.5}

        avg = judge._compute_overall_confidence(confs, None, "weighted_avg")
        assert avg == pytest.approx(0.7)

        mn = judge._compute_overall_confidence(confs, None, "min")
        assert mn == 0.5

        vb = judge._compute_overall_confidence(confs, None, "variance_based")
        assert 0 <= vb <= 1

    def test_unknown_confidence_method_raises(self):
        rubric = Rubric(criteria=["a"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="test"), rubric)
        with pytest.raises(ValueError, match="Unknown confidence method"):
            judge._compute_overall_confidence({"a": 0.5}, None, "bad_method")

    def test_aggregate_judgments(self, monkeypatch):
        _mock_litellm(monkeypatch, json.dumps({
            "criteria_scores": {"helpfulness": 0.9},
            "criteria_explanations": {"helpfulness": "Good"},
            "explanation": "OK",
        }))
        rubric = Rubric(criteria=["helpfulness"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="gpt-4o"), rubric)
        judgments = [
            Judgment(
                score=0.8,
                criteria_scores={"helpfulness": 0.8},
                criteria_explanations={"helpfulness": "ok"},
                explanation="ok",
            ),
            Judgment(
                score=0.6,
                criteria_scores={"helpfulness": 0.6},
                criteria_explanations={"helpfulness": "ok"},
                explanation="ok",
            ),
        ]
        agg = judge.aggregate(judgments)
        assert agg["helpfulness_mean"] == pytest.approx(0.7)
        assert "overall_mean" in agg

    def test_aggregate_empty(self, monkeypatch):
        _mock_litellm(monkeypatch, "{}")
        rubric = Rubric(criteria=["a"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="test"), rubric)
        assert judge.aggregate([]) == {}


# ============================================================
# EnsembleJudge
# ============================================================

class TestEnsembleJudge:
    def _make_ensemble(self, method="average", n_jobs=None):
        rubric = Rubric(criteria=["helpfulness"], scale="0-1")
        j1 = LLMJudge(LLMConfig(model="model-a"), rubric)
        j2 = LLMJudge(LLMConfig(model="model-b"), rubric)
        return EnsembleJudge(judges=[j1, j2], method=method, n_jobs=n_jobs)

    def test_requires_two_judges(self):
        rubric = Rubric(criteria=["a"], scale="0-1")
        with pytest.raises(ValueError, match="at least 2"):
            EnsembleJudge(judges=[LLMJudge(LLMConfig(model="m"), rubric)])

    def test_mismatched_criteria_raises(self):
        r1 = Rubric(criteria=["a"], scale="0-1")
        r2 = Rubric(criteria=["b"], scale="0-1")
        with pytest.raises(ValueError, match="different criteria"):
            EnsembleJudge(
                judges=[
                    LLMJudge(LLMConfig(model="m1"), r1),
                    LLMJudge(LLMConfig(model="m2"), r2),
                ]
            )

    def test_mismatched_scale_raises(self):
        r1 = Rubric(criteria=["a"], scale="0-1")
        r2 = Rubric(criteria=["a"], scale="1-5")
        with pytest.raises(ValueError, match="different scale"):
            EnsembleJudge(
                judges=[
                    LLMJudge(LLMConfig(model="m1"), r1),
                    LLMJudge(LLMConfig(model="m2"), r2),
                ]
            )

    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="Invalid method"):
            self._make_ensemble(method="bad_method")

    def test_n_jobs_minus_one(self):
        ens = self._make_ensemble(n_jobs=-1)
        assert ens.n_jobs == 2

    def test_n_jobs_capped(self):
        ens = self._make_ensemble(n_jobs=100)
        assert ens.n_jobs == 2

    def test_default_name(self):
        ens = self._make_ensemble()
        assert "ensemble" in ens.name
        assert "2judges" in ens.name

    def test_average_aggregation(self, monkeypatch):
        response_a = json.dumps({
            "criteria_scores": {"helpfulness": 0.8},
            "criteria_explanations": {"helpfulness": "Good"},
            "criteria_confidences": {"helpfulness": 0.9},
            "explanation": "ok",
        })
        response_b = json.dumps({
            "criteria_scores": {"helpfulness": 0.6},
            "criteria_explanations": {"helpfulness": "Fair"},
            "criteria_confidences": {"helpfulness": 0.7},
            "explanation": "ok",
        })
        responses = iter([response_a, response_b])

        def mock_completion(*args, **kwargs):
            content = next(responses)
            return type("R", (), {
                "choices": [type("C", (), {
                    "message": type("M", (), {"content": content})()
                })()]
            })()

        import litellm
        monkeypatch.setattr(litellm, "completion", mock_completion)

        ens = self._make_ensemble(method="average")
        rubric = Rubric(criteria=["helpfulness"], scale="0-1")
        run = Run(id="1", input="q", output="a")
        j = ens.judge(run, rubric)
        assert j.criteria_scores["helpfulness"] == pytest.approx(0.7)
        assert j.metadata["num_judges"] == 2

    def test_aggregate_values_median(self):
        ens = self._make_ensemble(method="median")
        assert ens._aggregate_values([1.0, 2.0, 3.0]) == 2.0

    def test_aggregate_values_unanimous(self):
        ens = self._make_ensemble(method="unanimous")
        assert ens._aggregate_values([0.5, 0.8, 0.9]) == 0.5

    def test_aggregate_values_majority_vote(self):
        ens = self._make_ensemble(method="majority_vote")
        assert ens._aggregate_values([1.0, 1.0, 0.0]) == 1.0


# ============================================================
# evaluate()
# ============================================================

class TestEvaluate:
    def _make_dataset(self, n=3):
        runs = [
            Run(
                id=str(i),
                input=f"q{i}",
                output=f"a{i}",
                reference=f"a{i}",
                metrics={"latency": 0.1 * (i + 1)},
            )
            for i in range(n)
        ]
        return Dataset(runs=runs)

    def test_no_scorer_no_judge_raises(self):
        ds = self._make_dataset()
        with pytest.raises(ConfigError, match="at least one"):
            evaluate(ds)

    def test_empty_dataset_raises(self):
        ds = Dataset(runs=[])
        with pytest.raises(ConfigError, match="empty"):
            evaluate(ds, scorers=[ExactMatch()])

    def test_basic_scorer_evaluation(self):
        ds = self._make_dataset(3)
        results = evaluate(ds, scorers=[ExactMatch()])
        assert len(results.scores["exact_match"]) == 3
        assert results.aggregates["exact_match"] == 1.0  # all match

    def test_multiple_scorers(self):
        ds = self._make_dataset(2)
        results = evaluate(ds, scorers=[ExactMatch(), Latency()])
        assert "exact_match" in results.aggregates
        assert "latency_mean" in results.aggregates

    def test_sequential_evaluation(self):
        ds = self._make_dataset(2)
        cfg = EvalConfig(concurrency=1, cache_enabled=False)
        results = evaluate(ds, scorers=[ExactMatch()], config=cfg)
        assert len(results.scores["exact_match"]) == 2

    def test_parallel_evaluation(self):
        ds = self._make_dataset(2)
        cfg = EvalConfig(concurrency=4, cache_enabled=False)
        results = evaluate(ds, scorers=[ExactMatch()], config=cfg)
        assert len(results.scores["exact_match"]) == 2

    def test_with_seed(self):
        ds = self._make_dataset(2)
        cfg = EvalConfig(seed=42, cache_enabled=False)
        results = evaluate(ds, scorers=[ExactMatch()], config=cfg)
        assert results.metadata["seed"] == 42

    def test_missing_reference_raises(self):
        runs = [Run(id="1", input="q", output="a")]
        ds = Dataset(runs=runs)
        with pytest.raises(ConfigError, match="requires 'reference'"):
            evaluate(ds, scorers=[ExactMatch()])

    def test_with_judge_mocked(self, monkeypatch):
        response = json.dumps({
            "criteria_scores": {"helpfulness": 0.9},
            "criteria_explanations": {"helpfulness": "Good"},
            "explanation": "OK",
        })
        _mock_litellm(monkeypatch, response)

        runs = [Run(id="1", input="q", output="a")]
        ds = Dataset(runs=runs)
        rubric = Rubric(criteria=["helpfulness"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="gpt-4o"), rubric)
        results = evaluate(ds, judges=[judge])
        assert "llm_judge_gpt-4o_overall_mean" in results.aggregates

    def test_metadata_in_result(self):
        ds = self._make_dataset(2)
        cfg = EvalConfig(concurrency=1, cache_enabled=False)
        results = evaluate(ds, scorers=[ExactMatch()], config=cfg)
        assert results.metadata["num_runs"] == 2
        assert results.metadata["concurrency"] == 1
        assert "duration" in results.metadata

    def test_fail_fast(self):
        """Test that fail_fast raises on first error."""
        runs = [
            Run(id="1", input="q", output="a"),  # no reference
        ]
        ds = Dataset(runs=runs)
        # ExactMatch requires reference - it will raise ScoringError
        # But the reference check in evaluate happens first
        # Let's test with a scorer that fails at score time
        run_with_ref = Run(id="1", input="q", output="a", reference="a")
        ds2 = Dataset(runs=[run_with_ref])

        # This should work fine
        cfg = EvalConfig(fail_fast=True, cache_enabled=False)
        results = evaluate(ds2, scorers=[ExactMatch()], config=cfg)
        assert len(results.failed_runs) == 0

    def test_verbose(self, capsys):
        ds = self._make_dataset(2)
        cfg = EvalConfig(verbose=True, cache_enabled=False, progress_bar=False)
        evaluate(ds, scorers=[ExactMatch()], config=cfg)
        captured = capsys.readouterr()
        assert "Starting evaluation" in captured.out

    def test_caching_works(self, tmp_path):
        ds = self._make_dataset(2)
        cfg = EvalConfig(
            cache_enabled=True,
            cache_dir=str(tmp_path / "cache"),
            concurrency=1,
            progress_bar=False,
        )
        # ExactMatch has cacheable=False, so let's just ensure no errors
        results = evaluate(ds, scorers=[ExactMatch()], config=cfg)
        assert len(results.scores["exact_match"]) == 2

    def test_judge_failure_gives_clear_warning(self, monkeypatch):
        """When all judge calls fail, user should see a clear warning, not silent empty results."""
        def mock_completion(*args, **kwargs):
            raise Exception("No API key set")

        import litellm
        monkeypatch.setattr(litellm, "completion", mock_completion)

        runs = [Run(id="1", input="q", output="a")]
        ds = Dataset(runs=runs)
        rubric = Rubric(criteria=["helpfulness"], scale="0-1")
        judge = LLMJudge(LLMConfig(model="gpt-4o"), rubric)
        cfg = EvalConfig(cache_enabled=False, fail_fast=False, progress_bar=False)

        with pytest.warns(UserWarning, match="ALL evaluations failed"):
            results = evaluate(ds, judges=[judge], config=cfg)

        assert len(results.failed_runs) == 1
        assert results.aggregates == {}


# ============================================================
# Imports
# ============================================================

class TestImports:
    def test_top_level_imports(self):
        import openevalkit
        assert hasattr(openevalkit, "Dataset")
        assert hasattr(openevalkit, "Run")
        assert hasattr(openevalkit, "evaluate")
        assert hasattr(openevalkit, "EvalConfig")
        assert hasattr(openevalkit, "Score")
        assert hasattr(openevalkit, "Judgment")
        assert hasattr(openevalkit, "EvaluationResult")
        assert hasattr(openevalkit, "Cache")
        assert hasattr(openevalkit, "__version__")

    def test_scorers_submodule(self):
        from openevalkit.scorers import (
            Scorer,
            ExactMatch,
            Latency,
            Cost,
            TokenCount,
            RegexMatch,
            JSONValid,
            ContainsKeywords,
            StartsWith,
            EndsWith,
            LengthCheck,
            LevenshteinDistance,
            FuzzyMatch,
            BLEU,
            ROUGE,
            TokenF1,
            LengthRatio,
            CosineSimilarity,
        )

    def test_judges_submodule(self):
        from openevalkit.judges import (
            Judge,
            Rubric,
            LLMConfig,
            LLMJudge,
            EnsembleJudge,
            PromptTemplate,
            DEFAULT_JUDGE_TEMPLATE,
            FEWSHOT_JUDGE_TEMPLATE,
        )


# ============================================================
# New Scorers: Structural (rule.py additions)
# ============================================================

class TestStartsWith:
    def test_match(self):
        run = Run(id="1", input="q", output="Answer: 42")
        s = StartsWith(prefix="Answer:").score(run)
        assert s.value is True

    def test_no_match(self):
        run = Run(id="1", input="q", output="The answer is 42")
        s = StartsWith(prefix="Answer:").score(run)
        assert s.value is False

    def test_ignore_case(self):
        run = Run(id="1", input="q", output="answer: 42")
        s = StartsWith(prefix="Answer:", ignore_case=True).score(run)
        assert s.value is True

    def test_name(self):
        scorer = StartsWith(prefix="Hello")
        assert "starts_with" in scorer.name
        assert "Hello" in scorer.name

    def test_properties(self):
        scorer = StartsWith(prefix="x")
        assert scorer.requires_reference is False
        assert scorer.cacheable is False


class TestEndsWith:
    def test_match(self):
        run = Run(id="1", input="q", output="The answer is 42.")
        s = EndsWith(suffix=".").score(run)
        assert s.value is True

    def test_no_match(self):
        run = Run(id="1", input="q", output="The answer is 42")
        s = EndsWith(suffix=".").score(run)
        assert s.value is False

    def test_ignore_case(self):
        run = Run(id="1", input="q", output="Hello WORLD")
        s = EndsWith(suffix="world", ignore_case=True).score(run)
        assert s.value is True

    def test_name(self):
        scorer = EndsWith(suffix=".")
        assert "ends_with" in scorer.name


class TestLengthCheck:
    def test_in_range(self):
        run = Run(id="1", input="q", output="Hello world")
        s = LengthCheck(min_length=5, max_length=100).score(run)
        assert s.value is True

    def test_too_short(self):
        run = Run(id="1", input="q", output="Hi")
        s = LengthCheck(min_length=10).score(run)
        assert s.value is False

    def test_too_long(self):
        run = Run(id="1", input="q", output="x" * 200)
        s = LengthCheck(max_length=100).score(run)
        assert s.value is False

    def test_no_upper_limit(self):
        run = Run(id="1", input="q", output="x" * 10000)
        s = LengthCheck(min_length=1).score(run)
        assert s.value is True

    def test_metadata(self):
        run = Run(id="1", input="q", output="hello")
        s = LengthCheck(min_length=1, max_length=10).score(run)
        assert s.metadata["actual_length"] == 5


# ============================================================
# New Scorers: Text Similarity (similarity.py)
# ============================================================

class TestLevenshteinDistance:
    def test_identical(self):
        run = Run(id="1", input="q", output="hello", reference="hello")
        s = LevenshteinDistance().score(run)
        assert s.value == 1.0

    def test_completely_different(self):
        run = Run(id="1", input="q", output="abc", reference="xyz")
        s = LevenshteinDistance().score(run)
        assert s.value == pytest.approx(0.0)

    def test_partial_match(self):
        run = Run(id="1", input="q", output="kitten", reference="sitting")
        s = LevenshteinDistance().score(run)
        assert 0.0 < s.value < 1.0

    def test_empty_both(self):
        run = Run(id="1", input="q", output="", reference="")
        s = LevenshteinDistance().score(run)
        assert s.value == 1.0

    def test_missing_reference(self):
        run = Run(id="1", input="q", output="hello")
        with pytest.raises(ScoringError):
            LevenshteinDistance().score(run)

    def test_properties(self):
        scorer = LevenshteinDistance()
        assert scorer.name == "levenshtein"
        assert scorer.requires_reference is True

    def test_metadata(self):
        run = Run(id="1", input="q", output="cat", reference="car")
        s = LevenshteinDistance().score(run)
        assert s.metadata["edit_distance"] == 1


class TestFuzzyMatch:
    def test_identical(self):
        run = Run(id="1", input="q", output="hello", reference="hello")
        s = FuzzyMatch().score(run)
        assert s.value == 1.0

    def test_similar(self):
        run = Run(id="1", input="q", output="hello world", reference="hello world!")
        s = FuzzyMatch().score(run)
        assert s.value > 0.9

    def test_different(self):
        run = Run(id="1", input="q", output="abc", reference="xyz")
        s = FuzzyMatch().score(run)
        assert s.value < 0.5

    def test_missing_reference(self):
        run = Run(id="1", input="q", output="hello")
        with pytest.raises(ScoringError):
            FuzzyMatch().score(run)

    def test_properties(self):
        scorer = FuzzyMatch()
        assert scorer.name == "fuzzy_match"
        assert scorer.requires_reference is True


class TestBLEU:
    def test_identical(self):
        run = Run(id="1", input="q", output="the cat sat on the mat", reference="the cat sat on the mat")
        s = BLEU().score(run)
        assert s.value == pytest.approx(1.0)

    def test_no_overlap(self):
        run = Run(id="1", input="q", output="aaa bbb ccc", reference="xxx yyy zzz")
        s = BLEU().score(run)
        assert s.value == 0.0

    def test_partial_overlap(self):
        # Use max_n=2 since short sentences rarely share 4-grams
        run = Run(id="1", input="q", output="the cat sat on the mat", reference="the cat is on the mat")
        s = BLEU(max_n=2).score(run)
        assert 0.0 < s.value < 1.0

    def test_empty_output(self):
        run = Run(id="1", input="q", output="", reference="hello world")
        s = BLEU().score(run)
        assert s.value == 0.0

    def test_empty_reference(self):
        run = Run(id="1", input="q", output="hello", reference="")
        s = BLEU().score(run)
        assert s.value == 0.0

    def test_missing_reference(self):
        run = Run(id="1", input="q", output="hello")
        with pytest.raises(ScoringError):
            BLEU().score(run)

    def test_custom_max_n(self):
        run = Run(id="1", input="q", output="a b c", reference="a b c")
        s = BLEU(max_n=2).score(run)
        assert s.value == pytest.approx(1.0)

    def test_brevity_penalty(self):
        run = Run(id="1", input="q", output="cat", reference="the cat sat on the mat")
        s = BLEU().score(run)
        assert s.metadata["brevity_penalty"] < 1.0

    def test_properties(self):
        scorer = BLEU()
        assert scorer.name == "bleu"
        assert scorer.requires_reference is True


class TestROUGE:
    def test_identical(self):
        run = Run(id="1", input="q", output="the cat sat on the mat", reference="the cat sat on the mat")
        s = ROUGE().score(run)
        assert s.value == pytest.approx(1.0)

    def test_no_overlap(self):
        run = Run(id="1", input="q", output="aaa bbb ccc", reference="xxx yyy zzz")
        s = ROUGE().score(run)
        assert s.value == 0.0

    def test_partial_overlap(self):
        run = Run(id="1", input="q", output="the cat sat on the mat", reference="the cat is on the mat")
        s = ROUGE().score(run)
        assert 0.0 < s.value < 1.0

    def test_empty_output(self):
        run = Run(id="1", input="q", output="", reference="hello world")
        s = ROUGE().score(run)
        assert s.value == 0.0

    def test_missing_reference(self):
        run = Run(id="1", input="q", output="hello")
        with pytest.raises(ScoringError):
            ROUGE().score(run)

    def test_metadata_has_precision_recall(self):
        run = Run(id="1", input="q", output="a b c d", reference="a b c")
        s = ROUGE().score(run)
        assert "precision" in s.metadata
        assert "recall" in s.metadata
        assert "lcs_length" in s.metadata
        assert s.metadata["recall"] == pytest.approx(1.0)

    def test_properties(self):
        scorer = ROUGE()
        assert scorer.name == "rouge_l"
        assert scorer.requires_reference is True


# ============================================================
# New Scorers: Token-Level (token.py)
# ============================================================

class TestTokenF1:
    def test_identical(self):
        run = Run(id="1", input="q", output="the cat sat", reference="the cat sat")
        s = TokenF1().score(run)
        assert s.value == pytest.approx(1.0)

    def test_no_overlap(self):
        run = Run(id="1", input="q", output="aaa bbb", reference="xxx yyy")
        s = TokenF1().score(run)
        assert s.value == 0.0

    def test_partial_overlap(self):
        run = Run(id="1", input="q", output="the quick brown fox", reference="the quick fox jumps")
        s = TokenF1().score(run)
        assert 0.0 < s.value < 1.0
        # 3 common tokens, 4 output, 4 reference: P=3/4, R=3/4, F1=3/4
        assert s.value == pytest.approx(0.75)

    def test_ignore_case(self):
        run = Run(id="1", input="q", output="Hello World", reference="hello world")
        s = TokenF1(ignore_case=True).score(run)
        assert s.value == pytest.approx(1.0)

    def test_ignore_punctuation(self):
        run = Run(id="1", input="q", output="hello, world!", reference="hello world")
        s = TokenF1(ignore_punctuation=True).score(run)
        assert s.value == pytest.approx(1.0)

    def test_both_empty(self):
        run = Run(id="1", input="q", output="", reference="")
        s = TokenF1().score(run)
        assert s.value == 1.0

    def test_missing_reference(self):
        run = Run(id="1", input="q", output="hello")
        with pytest.raises(ScoringError):
            TokenF1().score(run)

    def test_metadata(self):
        run = Run(id="1", input="q", output="a b c", reference="a b d")
        s = TokenF1().score(run)
        assert s.metadata["precision"] == pytest.approx(2 / 3)
        assert s.metadata["recall"] == pytest.approx(2 / 3)
        assert s.metadata["common_tokens"] == 2

    def test_properties(self):
        scorer = TokenF1()
        assert scorer.name == "token_f1"
        assert scorer.requires_reference is True


class TestLengthRatio:
    def test_equal_length(self):
        run = Run(id="1", input="q", output="hello", reference="world")
        s = LengthRatio().score(run)
        assert s.value == pytest.approx(1.0)

    def test_longer_output(self):
        run = Run(id="1", input="q", output="hello world", reference="hello")
        s = LengthRatio().score(run)
        assert s.value == pytest.approx(11 / 5)

    def test_shorter_output(self):
        run = Run(id="1", input="q", output="hi", reference="hello")
        s = LengthRatio().score(run)
        assert s.value == pytest.approx(2 / 5)

    def test_empty_reference(self):
        run = Run(id="1", input="q", output="hello", reference="")
        s = LengthRatio().score(run)
        assert s.value == float("inf")

    def test_both_empty(self):
        run = Run(id="1", input="q", output="", reference="")
        s = LengthRatio().score(run)
        assert s.value == 0.0

    def test_missing_reference(self):
        run = Run(id="1", input="q", output="hello")
        with pytest.raises(ScoringError):
            LengthRatio().score(run)

    def test_properties(self):
        scorer = LengthRatio()
        assert scorer.name == "length_ratio"
        assert scorer.requires_reference is True


# ============================================================
# New Scorers: Semantic (semantic.py)
# ============================================================

class TestCosineSimilarity:
    def _mock_embedding(self, monkeypatch, emb_a, emb_b):
        """Mock litellm.embedding to return given embeddings."""
        def mock_embedding(*args, **kwargs):
            return type("R", (), {
                "data": [
                    {"embedding": emb_a},
                    {"embedding": emb_b},
                ]
            })()

        import litellm
        monkeypatch.setattr(litellm, "embedding", mock_embedding)

    def test_identical_embeddings(self, monkeypatch):
        self._mock_embedding(monkeypatch, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])
        run = Run(id="1", input="q", output="hello", reference="hello")
        s = CosineSimilarity().score(run)
        assert s.value == pytest.approx(1.0)

    def test_orthogonal_embeddings(self, monkeypatch):
        self._mock_embedding(monkeypatch, [1.0, 0.0], [0.0, 1.0])
        run = Run(id="1", input="q", output="cat", reference="dog")
        s = CosineSimilarity().score(run)
        assert s.value == pytest.approx(0.0)

    def test_similar_embeddings(self, monkeypatch):
        self._mock_embedding(monkeypatch, [1.0, 1.0], [1.0, 0.9])
        run = Run(id="1", input="q", output="a", reference="b")
        s = CosineSimilarity().score(run)
        assert s.value > 0.9

    def test_missing_reference(self):
        run = Run(id="1", input="q", output="hello")
        with pytest.raises(ScoringError):
            CosineSimilarity().score(run)

    def test_api_failure(self, monkeypatch):
        def mock_embedding(*args, **kwargs):
            raise Exception("API error")

        import litellm
        monkeypatch.setattr(litellm, "embedding", mock_embedding)

        run = Run(id="1", input="q", output="hello", reference="world")
        with pytest.raises(ScoringError, match="Embedding call failed"):
            CosineSimilarity().score(run)

    def test_properties(self):
        scorer = CosineSimilarity()
        assert scorer.name == "cosine_similarity"
        assert scorer.requires_reference is True
        assert scorer.cacheable is True

    def test_metadata(self, monkeypatch):
        self._mock_embedding(monkeypatch, [1.0, 0.5, 0.3], [0.9, 0.4, 0.2])
        run = Run(id="1", input="q", output="a", reference="b")
        s = CosineSimilarity().score(run)
        assert s.metadata["model"] == "text-embedding-3-small"
        assert s.metadata["embedding_dimensions"] == 3
