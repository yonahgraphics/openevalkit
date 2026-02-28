# tests/test_ensemble_judge.py

"""Test Ensemble Judge functionality."""

from openevalkit import Run
from openevalkit.judges import EnsembleJudge, LLMJudge, Rubric, LLMConfig


def test_ensemble_judge():
    """
    Test ensemble judge with multiple LLM judges.
    
    Uses 3 judges to show consensus and disagreement handling.
    """
    
    # Create rubric
    rubric = Rubric(
        criteria=["correctness", "clarity"],
        scale="0-1",
        instructions="Evaluate objectively"
    )
    
    # Create 3 judges with different models/settings
    judges = [
        LLMJudge(
            LLMConfig(model="gpt-4o-mini", temperature=0.0),
            rubric
        ),
        LLMJudge(
            LLMConfig(model="gpt-4o", temperature=0.3),  # Slightly different
            rubric
        ),
        LLMJudge(
            LLMConfig(model="gpt-4o-mini", temperature=0.7),  # More creative
            rubric
        ),
    ]
    
    # Create ensemble
    ensemble = EnsembleJudge(
        judges=judges,
        method="average",
        min_agreement=0.7
    )
    
    # Test runs
    runs = [
        Run(id="1", input="What is 5+3?", output="8", reference="8"),  # Correct
        Run(id="2", input="What is 10-4?", output="7", reference="6"),  # Wrong
    ]
    
    print("\n" + "="*70)
    print("ENSEMBLE JUDGE TEST (3 Judges)")
    print("="*70)
    
    for run in runs:
        print(f"\n{'='*70}")
        print(f"Run {run.id}: {run.input}")
        print(f"Output: {run.output} | Reference: {run.reference}")
        print(f"{'='*70}")
        
        # Get individual judgments
        print("\nIndividual Judge Scores:")
        individual_judgments = []
        for i, judge in enumerate(judges):
            judgment = judge.judge(run, rubric)
            individual_judgments.append(judgment)
            print(f"  Judge {i+1}: Overall={judgment.score:.2f} | "
                  f"Correctness={judgment.criteria_scores['correctness']:.2f} | "
                  f"Clarity={judgment.criteria_scores['clarity']:.2f}")
        
        # Get ensemble judgment
        ensemble_judgment = ensemble.judge(run, rubric)
        
        print(f"\nEnsemble Result ({ensemble.method}):")
        print(f"  Overall Score: {ensemble_judgment.score:.2f}")
        print(f"  Correctness: {ensemble_judgment.criteria_scores['correctness']:.2f}")
        print(f"  Clarity: {ensemble_judgment.criteria_scores['clarity']:.2f}")
        print(f"  Agreement: {ensemble_judgment.metadata['agreement']:.2f}")
        print(f"  Method: {ensemble_judgment.metadata['method']}")
        
        print(f"\nIndividual Scores: {ensemble_judgment.metadata['individual_scores']}")
        
        # Show if agreement warning triggered
        if ensemble.min_agreement and ensemble_judgment.metadata['agreement'] < ensemble.min_agreement:
            print(f"  ⚠️  Low agreement detected!")
        else:
            print(f"  ✅ Good agreement among judges")
    
    print("\n" + "="*70)


def test_ensemble_methods():
    """Test different aggregation methods."""
    
    rubric = Rubric(criteria=["quality"], scale="0-1")
    
    # Create 3 judges (we'll use same model for simplicity)
    judges = [
        LLMJudge(LLMConfig(model="gpt-4o-mini", temperature=t), rubric)
        for t in [0.0, 0.3, 0.7]
    ]
    
    run = Run(id="1", input="Test", output="Response", reference="Expected")
    
    print("\n" + "="*70)
    print("TESTING DIFFERENT ENSEMBLE METHODS")
    print("="*70)
    
    for method in ["average", "median", "unanimous"]:
        ensemble = EnsembleJudge(judges=judges, method=method)
        judgment = ensemble.judge(run, rubric)
        
        print(f"\nMethod: {method}")
        print(f"  Individual scores: {judgment.metadata['individual_scores']}")
        print(f"  Ensemble score: {judgment.score:.2f}")
        print(f"  Agreement: {judgment.metadata['agreement']:.2f}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    test_ensemble_judge()
    print("\n✅ Ensemble judge test passed!")
    
    test_ensemble_methods()
    print("\n✅ All ensemble methods tested!")