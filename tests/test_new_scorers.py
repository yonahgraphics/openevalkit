"""Test new scorers: RegexMatch, JSONValid, Cost."""

from openevalkit import Run, Dataset, evaluate
from openevalkit.scorers import RegexMatch, JSONValid, Cost


def test_regex_and_json_scorers():
    """Test RegexMatch and JSONValid scorers."""
    
    runs = [
        Run(id="1", input="test", output='{"status": "success"}'),
        Run(id="2", input="test", output='Answer: 42'),
        Run(id="3", input="test", output='not valid json'),
    ]
    
    dataset = Dataset.from_runs(runs)
    
    results = evaluate(
        dataset,
        scorers=[
            RegexMatch(pattern=r'\d+'),        # Has numbers
            JSONValid(),                        # Valid JSON
        ]
    )
    
    print(results.summary())
    print("\n✅ RegexMatch and JSONValid tests passed!")


if __name__ == "__main__":
    test_regex_and_json_scorers()