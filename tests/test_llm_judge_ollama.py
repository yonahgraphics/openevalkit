# tests/test_llm_judge_ollama.py

"""Test LLM Judge with local Ollama model."""

from openevalkit import Run
from openevalkit.judges import LLMJudge, Rubric, LLMConfig


def test_ollama_judge():
    """
    Test LLM judge with local Ollama model.
    No API costs, runs completely locally!
    """
    
    # Create rubric
    rubric = Rubric(
        criteria=["correctness", "clarity"],
        scale="0-1",
        instructions="Evaluate the mathematical answer"
    )
    
    # Create Ollama config (local!)
    config = LLMConfig(
        model="ollama/llama3.1:latest",  # or "ollama/mistral"
        api_base="http://localhost:11434",
        temperature=0.0,
        max_tokens=1000
    )
    
    # Create judge
    judge = LLMJudge(llm_config=config, rubric=rubric)
    
    # Create test runs
    runs = [
        Run(id="1", input="What is 5+3?", output="8", reference="8"),
        Run(id="2", input="What is 10-4?", output="7", reference="6"),  # Wrong!
    ]
    
    print("\n" + "="*60)
    print("OLLAMA LOCAL JUDGE TEST")
    print("="*60)
    
    for run in runs:
        judgment = judge.judge(run, rubric)
        
        print(f"\nRun {run.id}:")
        print(f"  Input: {run.input}")
        print(f"  Output: {run.output}")
        print(f"  Reference: {run.reference}")
        print(f"  Overall Score: {judgment.score:.2f}")
        print(f"  Correctness: {judgment.criteria_scores['correctness']:.2f}")
        print(f"  Clarity: {judgment.criteria_scores['clarity']:.2f}")
        print(f"  Explanation: {judgment.explanation}")
        print(f"  Criteria scores: {judgment.criteria_scores}")
        print(f"  Criteria explantion: {judgment.criteria_explanations}")
        print(f"  Criteria confidences: {judgment.criteria_confidences}")

    
    print("="*60)


if __name__ == "__main__":
    test_ollama_judge()
    print("\n✅ Ollama test passed! (No API costs!)")