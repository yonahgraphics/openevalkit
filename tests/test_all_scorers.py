# tests/test_all_scorers.py

"""Comprehensive test of all Phase 1 scorers."""

from openevalkit import Run, Dataset, evaluate
from openevalkit.scorers import (
    ExactMatch,
    Latency,
    Cost,
    TokenCount,
    RegexMatch,
    JSONValid,
    ContainsKeywords,
)


def test_all_scorers():
    """Test all scorers together on a realistic dataset."""
    
    runs = [
        Run(
            id="1",
            input="What is the capital of France?",
            output="Paris",
            reference="Paris",
            metrics={"latency": 0.5, "cost": 0.0001, "tokens": 1}
        ),
        Run(
            id="2",
            input="Format response as JSON",
            output='{"answer": "42", "confidence": 0.95}',
            reference='{"answer": "42"}',
            metrics={"latency": 0.8, "cost": 0.0002, "tokens": 15}
        ),
        Run(
            id="3",
            input="Provide support ticket number",
            output="Your ticket is TICKET-12345. We'll respond within 24 hours.",
            reference="TICKET-12345",
            metrics={"latency": 0.3, "cost": 0.00015, "tokens": 20}
        ),
        Run(
            id="4",
            input="What is 2+2?",
            output="5",  # Wrong answer
            reference="4",
            metrics={"latency": 0.2, "cost": 0.00008, "tokens": 1}
        ),
    ]
    
    dataset = Dataset.from_runs(runs)
    
    # Evaluate with all scorers
    results = evaluate(
        dataset,
        scorers=[
            ExactMatch(),
            Latency(),
            Cost(),
            TokenCount(),
            RegexMatch(pattern=r'TICKET-\d+'),  # Has ticket number
            JSONValid(),
            ContainsKeywords(keywords=["ticket", "respond"], ignore_case=True),
        ]
    )
    
    # Display results
    print(results.summary())
    print("\n" + "="*50)
    print("DETAILED AGGREGATES:")
    print("="*50)
    for metric, value in sorted(results.aggregates.items()):
        print(f"  {metric:30s}: {value:.4f}")
    
    # Verify some expected results
    assert results.aggregates["exact_match"] == 0.25  # 1 out of 4 correct
    assert "latency_mean" in results.aggregates
    assert "cost_mean" in results.aggregates
    assert "token_count_mean" in results.aggregates

    print("\n✅ All scorers working correctly!")
        


if __name__ == "__main__":
    test_all_scorers()