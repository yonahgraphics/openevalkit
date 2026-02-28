
"""Basic integration test for Phase 1."""

from openevalkit import Run, Dataset, evaluate
from openevalkit.scorers import ExactMatch, Latency


def test_basic_evaluation():
    """Test basic evaluation with ExactMatch and Latency scorers."""
    
    # Create test runs
    runs = [
        Run(
            id="1",
            input="What is 2+2?",
            output="4",
            reference="4",
            metrics={"latency": 0.5}
        ),
        Run(
            id="2",
            input="What is 3+3?",
            output="6",
            reference="6",
            metrics={"latency": 0.3}
        ),
        Run(
            id="3",
            input="What is 5+5?",
            output="11",  # Wrong answer
            reference="10",
            metrics={"latency": 0.4}
        ),
    ]
    
    # Create dataset
    dataset = Dataset.from_runs(runs)
    
    # Evaluate
    results = evaluate(
        dataset,
        scorers=[ExactMatch(), Latency()]
    )
    
    # Check results
    print(results.summary())
    print("\nAggregates:", results.aggregates)
    
    # Assertions
    assert len(results.scores["exact_match"]) == 3
    assert results.aggregates["exact_match"] == 2/3  # 2 out of 3 correct
    assert "latency_mean" in results.aggregates


if __name__ == "__main__":
    test_basic_evaluation()
    print("\n✅ All tests passed!")