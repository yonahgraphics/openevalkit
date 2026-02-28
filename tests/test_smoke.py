"""Smoke tests - just ensure basic functionality works."""

import pytest
from openevalkit import Dataset, Run
from openevalkit.evaluate import evaluate
from openevalkit.scorers import ExactMatch
from openevalkit.judges import LLMJudge, LLMConfig, Rubric, EnsembleJudge
from openevalkit.config import EvalConfig


def test_exact_match_scorer():
    """Test basic scorer evaluation."""
    dataset = Dataset([
        Run(id="1", input="Q1", output="A", reference="A"),
        Run(id="2", input="Q2", output="B", reference="C"),
    ])
    
    results = evaluate(dataset, scorers=[ExactMatch()])
    
    assert "exact_match" in results.aggregates
    assert results.aggregates["exact_match"] == 0.5  # 1/2 correct


def test_llm_judge_basic(monkeypatch):
    """Test basic LLM judge (mocked)."""
    # Mock litellm to avoid real API calls
    class MockResponse:
        def __init__(self):
            self.choices = [MockChoice()]
    
    class MockChoice:
        def __init__(self):
            self.message = MockMessage()
    
    class MockMessage:
        def __init__(self):
            self.content = '''{
                "criteria_scores": {"helpfulness": 0.9},
                "criteria_explanations": {"helpfulness": "Very helpful"},
                "criteria_confidences": {"helpfulness": 0.8},
                "explanation": "Good response"
            }'''
    
    def mock_completion(*args, **kwargs):
        return MockResponse()
    
    import litellm
    monkeypatch.setattr(litellm, "completion", mock_completion)
    
    # Test
    dataset = Dataset([Run(id="1", input="Q", output="A")])
    rubric = Rubric(criteria=["helpfulness"], scale="0-1")
    judge = LLMJudge(LLMConfig(model="gpt-4o"), rubric)
    
    results = evaluate(dataset, judges=[judge])
    
    assert "llm_judge_gpt-4o_overall_mean" in results.aggregates
    assert results.aggregates["llm_judge_gpt-4o_overall_mean"] == 0.9


def test_cache_basic():
    """Test basic caching."""
    from openevalkit.cache import Cache, make_cache_key
    from openevalkit.scorers import ExactMatch
    
    cache = Cache(cache_dir="/tmp/test_cache")
    cache.clear()  # Start fresh
    
    run = Run(id="1", input="Q", output="A", reference="A")
    scorer = ExactMatch()
    
    key = make_cache_key(run, scorer)
    
    # Should be empty
    assert cache.get(key) is None
    
    # Set value
    cache.set(key, {"test": "value"})
    
    # Should retrieve
    assert cache.get(key) == {"test": "value"}
    
    # Clean up
    cache.clear()


def test_ensemble_judge_basic(monkeypatch):
    """Test ensemble judge with mocked judges."""
    # Same mock as above
    class MockResponse:
        def __init__(self):
            self.choices = [MockChoice()]
    
    class MockChoice:
        def __init__(self):
            self.message = MockMessage()
    
    class MockMessage:
        def __init__(self):
            self.content = '''{
                "criteria_scores": {"helpfulness": 0.9},
                "criteria_explanations": {"helpfulness": "Good"},
                "criteria_confidences": {"helpfulness": 0.8},
                "explanation": "Good"
            }'''
    
    def mock_completion(*args, **kwargs):
        return MockResponse()
    
    import litellm
    monkeypatch.setattr(litellm, "completion", mock_completion)
    
    # Create ensemble
    dataset = Dataset([Run(id="1", input="Q", output="A")])
    rubric = Rubric(criteria=["helpfulness"], scale="0-1")
    
    ensemble = EnsembleJudge(
        judges=[
            LLMJudge(LLMConfig(model="gpt-4o"), rubric),
            LLMJudge(LLMConfig(model="gpt-4o-mini"), rubric),
        ],
        method="average"
    )
    
    results = evaluate(dataset, judges=[ensemble])
    
    assert "ensemble_2judges_average_overall_mean" in results.aggregates


def test_imports():
    """Test that all main imports work."""
    from openevalkit import (
        __version__,
        Dataset,
        Run,
        Score,
        Judgment,
        EvalConfig,
        evaluate,
        EvaluationResult,
        Cache,
    )
    
    assert __version__ == "0.1.0"