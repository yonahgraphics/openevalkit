"""Test LLM Judge functionality."""

from openevalkit import Run, Dataset
from openevalkit.judges import LLMJudge, Rubric, LLMConfig


def test_llm_judge_basic():
    """
    Test basic LLM judge functionality.
    
    NOTE: Requires OPENAI_API_KEY in environment.
    Skip this test in CI or use mocking.
    """
    
    # Create rubric
    rubric = Rubric(
        criteria=["helpfulness", "clarity"],
        scale="0-1",
        instructions="Be objective and fair"
    )
    
    # Create LLM config
    config = LLMConfig(
        model="gpt-4o-mini",  # Cheaper model for testing
        temperature=0.0
    )
    
    # Create judge
    judge = LLMJudge(
        llm_config=config,
        rubric=rubric
    )
    
    # Create test run
    run = Run(
        id="1",
        input="What is 2+2?",
        output="4",
        reference="4"
    )
    
    # Judge the run
    judgment = judge.judge(run, rubric)
    
    # Verify judgment structure
    assert judgment.score is not None
    assert isinstance(judgment.score, float)
    assert 0 <= judgment.score <= 1
    
    assert "helpfulness" in judgment.criteria_scores
    assert "clarity" in judgment.criteria_scores
    
    assert "helpfulness" in judgment.criteria_explanations
    assert "clarity" in judgment.criteria_explanations
    
    assert judgment.explanation
    
    print("\n" + "="*50)
    print("LLM Judge Test Results:")
    print("="*50)
    print(f"Overall Score: {judgment.score:.2f}")
    print(f"\nCriteria Scores:")
    for criterion, score in judgment.criteria_scores.items():
        print(f"  {criterion}: {score:.2f}")
    print(f"\nExplanations:")
    for criterion, explanation in judgment.criteria_explanations.items():
        print(f"  {criterion}: {explanation}")
    print(f"\nOverall: {judgment.explanation}")
    print("="*50)


if __name__ == "__main__":
    test_llm_judge_basic()
    print("\n✅ LLM Judge test passed!")