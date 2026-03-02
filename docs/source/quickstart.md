# Quickstart

This guide gets you from zero to a working evaluation in under 5 minutes.

## Your First Evaluation with Scorers

Scorers are deterministic functions that check properties of your LLM outputs. They don't require any API calls.

```python
from openevalkit import Dataset, Run, evaluate
from openevalkit.scorers import ExactMatch

# Create a dataset of input/output pairs
dataset = Dataset([
    Run(id="1", input="What is 2+2?", output="4", reference="4"),
    Run(id="2", input="Capital of France?", output="Paris", reference="Paris"),
    Run(id="3", input="What is 5+5?", output="11", reference="10"),  # Wrong!
])

# Evaluate with ExactMatch scorer
results = evaluate(dataset, scorers=[ExactMatch()])

print(results.aggregates)
# {'exact_match': 0.6667}  — 2 out of 3 correct
```

## Your First Evaluation with LLM Judges

LLM judges use a language model to assess the quality of outputs against a rubric you define.

```python
from openevalkit import Dataset, Run, evaluate
from openevalkit.judges import LLMJudge, LLMConfig, Rubric

# Create your dataset
dataset = Dataset([
    Run(
        id="1",
        input="Explain what Python is",
        output="Python is a high-level, interpreted programming language known for its readability and versatility.",
    ),
    Run(
        id="2",
        input="What is machine learning?",
        output="ML is computers learning stuff.",
    ),
])

# Define evaluation criteria
rubric = Rubric(
    criteria=["helpfulness", "accuracy", "clarity"],
    scale="0-1",
    instructions="Evaluate objectively and thoroughly."
)

# Create a judge (requires OPENAI_API_KEY in environment)
judge = LLMJudge(
    llm_config=LLMConfig(model="gpt-4o"),
    rubric=rubric
)

# Evaluate
results = evaluate(dataset, judges=[judge])

print(results.aggregates)
# {'llm_judge_gpt-4o_helpfulness_mean': 0.75, 'llm_judge_gpt-4o_accuracy_mean': 0.80, ...}
```

## Combining Scorers and Judges

You can use both in a single evaluation:

```python
from openevalkit import Dataset, Run, evaluate
from openevalkit.scorers import ExactMatch, ContainsKeywords
from openevalkit.judges import LLMJudge, LLMConfig, Rubric

dataset = Dataset([
    Run(id="1", input="Capital of France?", output="Paris is the capital of France.", reference="Paris"),
    Run(id="2", input="Capital of Japan?", output="Tokyo", reference="Tokyo"),
])

rubric = Rubric(criteria=["helpfulness"], scale="0-1")
judge = LLMJudge(LLMConfig(model="gpt-4o-mini"), rubric)

results = evaluate(
    dataset,
    scorers=[
        ExactMatch(),
        ContainsKeywords(keywords=["capital"], ignore_case=True),
    ],
    judges=[judge],
)

print(results.aggregates)
```

## Using Local Models (No API Key Needed)

Run evaluations completely offline with Ollama:

```python
from openevalkit.judges import LLMJudge, LLMConfig, Rubric

judge = LLMJudge(
    llm_config=LLMConfig(
        model="ollama/llama3",
        api_base="http://localhost:11434"
    ),
    rubric=Rubric(criteria=["quality"], scale="0-1")
)
```

## Loading Data from Files

Instead of creating `Run` objects by hand, load from files:

```python
from openevalkit import Dataset

# From JSONL
dataset = Dataset.from_jsonl(
    "data.jsonl",
    input_field="question",
    output_field="answer",
    reference_field="expected"
)

# From CSV
dataset = Dataset.from_csv(
    "data.csv",
    input_col="question",
    output_col="answer",
    reference_col="expected"
)
```

## What's Next?

- **{doc}`concepts`** — Understand the core data model (Run, Score, Judgment, Dataset)
- **{doc}`scorers`** — All built-in scorers and how to write custom ones
- **{doc}`judges`** — LLM judges, rubrics, and prompt templates
- **{doc}`ensemble`** — Combine multiple judges for reliable evaluation
- **{doc}`caching`** — How smart caching saves you money
- **{doc}`configuration`** — All configuration options