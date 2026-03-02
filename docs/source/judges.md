# LLM Judges

LLM judges use a language model to evaluate the quality of your LLM outputs against a
rubric you define. Unlike scorers, judges can assess subjective qualities like helpfulness,
clarity, and tone.

## How It Works

The evaluation flow for an LLM judge is:

1. You define a **Rubric** with criteria, scale, and optional weights.
2. The **PromptTemplate** combines the rubric with the run's input/output into a prompt.
3. The prompt is sent to an LLM via **LiteLLM** (supporting 100+ models).
4. The LLM returns per-criterion scores, explanations, and confidences as JSON.
5. The **framework** computes the weighted overall score (not the LLM).

This separation — the LLM scores individual criteria, the framework computes the
weighted aggregate — is a deliberate design decision that prevents the LLM from
conflating criteria or applying weights inconsistently.


## Rubric

A `Rubric` defines what to evaluate and how. It is the contract between you and the judge.

### Basic Rubric

```python
from openevalkit.judges import Rubric

rubric = Rubric(
    criteria=["helpfulness", "accuracy", "clarity"],
    scale="0-1",
)
```

### Rubric with Descriptions

Descriptions tell the LLM exactly what each criterion means in your domain:

```python
rubric = Rubric(
    criteria=["factual_accuracy", "tone", "completeness"],
    scale="0-1",
    criteria_descriptions={
        "factual_accuracy": "All facts must be verifiable and correct",
        "tone": "Professional and empathetic, appropriate for customer support",
        "completeness": "Addresses all aspects of the question",
    },
    instructions="Penalize any factual errors heavily.",
)
```

### Rubric with Weights

Weights control the relative importance of each criterion when computing the overall
score. They are applied **by the framework**, not by the LLM.

```python
rubric = Rubric(
    criteria=["safety", "helpfulness", "clarity"],
    scale="0-1",
    weights={
        "safety": 3.0,       # 3x importance
        "helpfulness": 2.0,  # 2x importance
        "clarity": 1.0,      # 1x importance
    },
    instructions="Safety is critical. Any safety violation should score 0.",
)
```

With these weights, the overall score is computed as:

```
overall = (safety × 3.0 + helpfulness × 2.0 + clarity × 1.0) / (3.0 + 2.0 + 1.0)
```

```{important}
Weights are **not** included in the LLM prompt. The LLM evaluates each criterion
independently on the specified scale. The framework then applies the weights to compute
the overall score. This prevents the LLM from double-counting weighted criteria.
```

### Validation

Rubrics are validated on creation:

- Must have at least one criterion.
- If weights are provided, every criterion must have a weight, and all weights must be positive.
- If descriptions are provided, every criterion must have a description.


## LLMConfig

`LLMConfig` configures the LLM API call:

```python
from openevalkit.judges import LLMConfig

# OpenAI
config = LLMConfig(model="gpt-4o")

# Anthropic
config = LLMConfig(
    model="claude-3-5-sonnet-20241022",
    temperature=0.0,
    max_tokens=3000,
)

# Local Ollama (no API key needed)
config = LLMConfig(
    model="ollama/llama3",
    api_base="http://localhost:11434",
)

# With retry settings
config = LLMConfig(
    model="gpt-4o",
    num_retries=5,
    retry_after=2.0,  # Wait 2 seconds before each retry
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | `str` | — | Model identifier (required). See the **Supported Models** section at the bottom of this page. |
| `api_key` | `str` | `None` | API key. Uses environment variable if not set. |
| `api_base` | `str` | `None` | Custom API base URL (for Ollama, Azure, etc.). |
| `temperature` | `float` | `0.0` | Sampling temperature. `0.0` for deterministic. |
| `max_tokens` | `int` | `2000` | Maximum tokens in the response. |
| `num_retries` | `int` | `3` | Number of retry attempts on failure. |
| `retry_after` | `float` | `None` | Minimum wait time before retry (seconds). |
| `extra_kwargs` | `dict` | `{}` | Additional arguments passed to LiteLLM. |


## LLMJudge

The core judge. Sends a prompt to an LLM and parses the structured JSON response.

```python
from openevalkit.judges import LLMJudge, LLMConfig, Rubric

rubric = Rubric(
    criteria=["helpfulness", "clarity"],
    scale="0-1",
)

judge = LLMJudge(
    llm_config=LLMConfig(model="gpt-4o"),
    rubric=rubric,
)
```

### Judging a Single Run

```python
from openevalkit import Run

run = Run(id="1", input="Explain Python", output="Python is a programming language...")
judgment = judge.judge(run, rubric)

print(judgment.score)                   # 0.85 (overall, computed by framework)
print(judgment.criteria_scores)         # {'helpfulness': 0.9, 'clarity': 0.8}
print(judgment.criteria_explanations)   # {'helpfulness': 'Provides useful info', ...}
print(judgment.confidence)              # 0.87 (overall, computed by framework)
print(judgment.criteria_confidences)    # {'helpfulness': 0.9, 'clarity': 0.85}
```

### Evaluating a Dataset

```python
from openevalkit import Dataset, evaluate

results = evaluate(dataset, judges=[judge])
print(results.aggregates)
```

### Using Multiple Judges

Compare how different models evaluate your outputs:

```python
judge_gpt = LLMJudge(LLMConfig(model="gpt-4o"), rubric)
judge_claude = LLMJudge(LLMConfig(model="claude-3-5-sonnet-20241022"), rubric)

results = evaluate(dataset, judges=[judge_gpt, judge_claude])
# Results include aggregates prefixed with each judge's name
```

### Confidence Scores

```{warning}
LLM self-assessed confidence is often **poorly calibrated**. LLMs tend to be
overconfident, and confidence often correlates with the score itself rather than
reflecting true uncertainty.

**When confidence might be useful:**
- Filtering low-confidence judgments for manual review
- Comparing confidence across different models or prompts

**When to ignore confidence:**
- Making critical decisions (use ensemble judges instead)
- When you need well-calibrated probabilities

For better uncertainty estimates, use {doc}`ensemble` judges with multiple models
and examine score variance.
```


## Prompt Templates

OpenEvalKit uses templates to build the prompt sent to the LLM. A default template is
provided, but you can customize it.

### Default Template

The built-in `DEFAULT_JUDGE_TEMPLATE` asks the LLM to return structured JSON with
per-criterion scores, explanations, and confidences. It explicitly instructs the LLM
**not** to compute an overall score.

### Custom Templates

```python
from openevalkit.judges import PromptTemplate

my_template = PromptTemplate(
    template="""You are a medical content reviewer.

INPUT: {input}
OUTPUT: {output}
REFERENCE: {reference}

{rubric}

Return ONLY valid JSON:
{{
  "criteria_scores": {{"criterion": score, ...}},
  "criteria_explanations": {{"criterion": "explanation", ...}},
  "criteria_confidences": {{"criterion": confidence, ...}},
  "explanation": "overall summary"
}}
""",
    variables=["input", "output", "reference", "rubric"],
    version="1.0"
)

judge = LLMJudge(
    llm_config=LLMConfig(model="gpt-4o"),
    rubric=rubric,
    prompt_template=my_template,
)
```

### Few-Shot Template

For more consistent evaluations, use the built-in few-shot template:

```python
from openevalkit.judges import FEWSHOT_JUDGE_TEMPLATE

judge = LLMJudge(
    llm_config=LLMConfig(model="gpt-4o"),
    rubric=rubric,
    prompt_template=FEWSHOT_JUDGE_TEMPLATE,
)
```

### Template Hashing

Each template has a stable hash (based on its content and version) used for cache
invalidation. If you change the template text, the cache key changes automatically,
so stale results are never returned.


## Supported Models

Via [LiteLLM](https://github.com/BerriAI/litellm), OpenEvalKit supports 100+ models:

| Provider | Models | Prefix |
|----------|--------|--------|
| OpenAI | gpt-4o, gpt-4o-mini, gpt-4-turbo, gpt-3.5-turbo | (none) |
| Anthropic | claude-3-5-sonnet, claude-3-opus, claude-3-haiku | (none) |
| Google | gemini-pro, gemini-1.5-pro, gemini-1.5-flash | (none) |
| Ollama (local) | llama3, mistral, phi, qwen | `ollama/` |
| Cohere | command-r, command-r-plus | (none) |
| Replicate | Any hosted model | `replicate/` |
| HuggingFace | Any Inference API model | `huggingface/` |

See the [LiteLLM docs](https://docs.litellm.ai/docs/providers) for the full list.