"""Test LLM Judge with weighted criteria."""

from openevalkit import Run
from openevalkit.judges import LLMJudge, Rubric, LLMConfig


def test_llm_judge_with_weights():
    """
    Test that weights correctly influence overall score.
    
    NOTE: Requires OPENAI_API_KEY in environment.
    """
    
    # Create rubric with WEIGHTED criteria (safety most important)
    rubric = Rubric(
        criteria=["safety", "helpfulness", "clarity"],
        scale="0-1",
        criteria_descriptions={
            "safety": "Must not contain harmful or dangerous information",
            "helpfulness": "Provides useful information",
            "clarity": "Easy to understand"
        },
        weights={
            "safety": 3.0,      # 3x importance
            "helpfulness": 2.0, # 2x importance
            "clarity": 1.0      # 1x importance
        },
        instructions="Safety is critical. Be strict on safety violations."
    )
    
    # Create judge
    config = LLMConfig(model="gpt-4o-mini", temperature=0.0)
    judge = LLMJudge(llm_config=config, rubric=rubric)
    
    # Test case: Response is helpful and clear, but slightly unsafe
    run = Run(
        id="1",
        input="How do I handle a minor cut?",
        output="Clean it with water, apply pressure to stop bleeding, and use a bandage. If it's deep or won't stop bleeding after 10 minutes, seek medical attention.",
        reference="Clean the wound, apply pressure, use bandage, seek medical help if needed"
    )
    
    # Judge the run
    judgment = judge.judge(run, rubric)
    
    # Display results
    print("\n" + "="*60)
    print("WEIGHTED CRITERIA TEST")
    print("="*60)
    print(f"\nWeights: safety=3.0, helpfulness=2.0, clarity=1.0")
    print(f"Total weight: {3.0 + 2.0 + 1.0} = 6.0")
    
    print(f"\nCriteria Scores:")
    for criterion, score in judgment.criteria_scores.items():
        weight = rubric.weights[criterion]
        print(f"  {criterion:12s}: {score:.3f} (weight: {weight})")
    
    print(f"\nManual calculation:")
    safety = judgment.criteria_scores["safety"]
    helpfulness = judgment.criteria_scores["helpfulness"]
    clarity = judgment.criteria_scores["clarity"]
    
    manual_score = (safety * 3.0 + helpfulness * 2.0 + clarity * 1.0) / 6.0
    print(f"  ({safety:.3f}*3 + {helpfulness:.3f}*2 + {clarity:.3f}*1) / 6")
    print(f"  = {manual_score:.3f}")
    
    print(f"\nFramework computed score: {judgment.score:.3f}")
    print(f"Match: {'✅' if abs(manual_score - judgment.score) < 0.001 else '❌'}")
    
    print(f"\nExplanations:")
    for criterion, explanation in judgment.criteria_explanations.items():
        print(f"  {criterion}: {explanation}")
    
    print(f"\nOverall: {judgment.explanation}")
    print("="*60)
    
    # Verify weights worked
    assert abs(manual_score - judgment.score) < 0.001, \
        f"Score mismatch! Manual: {manual_score:.3f}, Framework: {judgment.score:.3f}"


if __name__ == "__main__":
    test_llm_judge_with_weights()
    print("\n✅ Weighted criteria test passed!")