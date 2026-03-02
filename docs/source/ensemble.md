# Ensemble Judges

An `EnsembleJudge` combines multiple judges to produce more reliable evaluations.
By aggregating judgments from different models or configurations, you reduce variance
and get a more robust assessment.

## Why Use Ensembles?

A single LLM judge has inherent biases and inconsistencies. Different models may
disagree on subjective criteria. Ensemble judges address this by:

- **Reducing variance** — Multiple opinions average out individual noise.
- **Detecting disagreement** — Agreement metrics flag runs where judges diverge.
- **Improving reliability** — Consistent scores across models are more trustworthy.


## Basic Usage

```python
from openevalkit.judges import EnsembleJudge, LLMJudge, LLMConfig, Rubric

rubric = Rubric(
    criteria=["helpfulness", "accuracy"],
    scale="0-1",
)

ensemble = EnsembleJudge(
    judges=[
        LLMJudge(LLMConfig(model="gpt-4o"), rubric),
        LLMJudge(LLMConfig(model="claude-3-5-sonnet-20241022"), rubric),
        LLMJudge(LLMConfig(model="gpt-4o-mini"), rubric),
    ],
    method="average",
)

results = evaluate(dataset, judges=[ensemble])
```

```{important}
All judges in an ensemble **must share the same rubric criteria and scale**. This
is validated at creation time. Weights can differ (they're applied per-judge by the
framework), but the criteria list and scale must match.
```


## Aggregation Methods

The `method` parameter controls how per-criterion scores from multiple judges are
combined:

### `"average"` (default)

Takes the arithmetic mean of scores across judges. Best for continuous scores on
interval scales.

```python
# Judges scored helpfulness: [0.8, 0.9, 0.7]
# Average: 0.8
ensemble = EnsembleJudge(judges=judges, method="average")
```

### `"median"`

Takes the median. More robust to outliers — a single bad judge has less impact.

```python
# Judges scored helpfulness: [0.8, 0.9, 0.3]  (one outlier)
# Median: 0.8  (outlier ignored)
ensemble = EnsembleJudge(judges=judges, method="median")
```

### `"majority_vote"`

Takes the mode (most common value). Designed for **discrete or binary** scores
(pass/fail, 0/1). If used on continuous scores, values are rounded first and a
warning is issued.

```python
# Judges scored quality: [1.0, 1.0, 0.0]
# Majority vote: 1.0  (two votes for 1.0)
ensemble = EnsembleJudge(judges=judges, method="majority_vote")
```

**Tie-breaking:** If there's a multi-way tie (e.g., two judges say 0 and two say 1),
the method falls back to averaging the original continuous values and issues a warning.

### `"unanimous"`

Takes the minimum score. The most conservative method — all judges must agree that
the output is good.

```python
# Judges scored safety: [0.9, 0.95, 0.7]
# Unanimous: 0.7  (weakest link)
ensemble = EnsembleJudge(judges=judges, method="unanimous")
```

This is particularly useful for safety-critical criteria where you want the most
pessimistic assessment.

```{warning}
The `"unanimous"` method assumes ordinal data where higher is better. Using it
with multi-class categorical data will produce a warning, since "minimum" doesn't
make sense for nominal categories. Use `"majority_vote"` for classification tasks.
```


## Parallel Execution

By default, judges run sequentially. Use `n_jobs` to run them in parallel:

```python
ensemble = EnsembleJudge(
    judges=judges,
    method="average",
    n_jobs=3,   # Run 3 judges in parallel
)

# Or use all judges in parallel
ensemble = EnsembleJudge(
    judges=judges,
    method="average",
    n_jobs=-1,  # All judges in parallel (one thread per judge)
)
```

| `n_jobs` value | Behavior |
|---------------|----------|
| `None` or `1` | Sequential (default) |
| `n` | Run `n` judges in parallel |
| `-1` | Run all judges in parallel |

Parallel execution maintains result ordering — the combined judgment is identical
regardless of which judge finishes first.


## Agreement Monitoring

Set `min_agreement` to get warnings when judges disagree:

```python
ensemble = EnsembleJudge(
    judges=judges,
    method="average",
    min_agreement=0.7,  # Warn if agreement drops below 0.7
)
```

Agreement is computed as the mean pairwise agreement between judges' overall scores.
For two judges with scores `s1` and `s2`, agreement is `1.0 - |s1 - s2|` (capped
at 0). Perfect agreement is `1.0`.

When agreement drops below the threshold, a Python warning is issued. You can use
this to flag runs for manual review.


## Judgment Metadata

Ensemble judgments include rich metadata for debugging and analysis:

```python
judgment = ensemble.judge(run, rubric)

judgment.metadata["num_judges"]           # 3
judgment.metadata["method"]               # "average"
judgment.metadata["agreement"]            # 0.92
judgment.metadata["n_jobs"]               # 3
judgment.metadata["individual_scores"]    # [0.85, 0.90, 0.82]
judgment.metadata["individual_judgments"] # Full per-judge breakdowns:
# [
#   {
#     "judge_name": "gpt-4o",
#     "score": 0.85,
#     "criteria_scores": {"helpfulness": 0.9, "accuracy": 0.8},
#     "criteria_explanations": {"helpfulness": "...", "accuracy": "..."},
#     "explanation": "...",
#     "confidence": 0.88,
#   },
#   ...
# ]
```

This lets you inspect exactly what each judge said, even after aggregation.


## Confidence in Ensembles

If all individual judges return confidence scores, the ensemble computes aggregated
per-criterion confidences (mean across judges) and an overall confidence.

Ensemble confidence based on **score variance across judges** is generally more
meaningful than single-judge self-assessed confidence, since it reflects actual
disagreement rather than the LLM's self-reported uncertainty.


## Full Example

```python
from openevalkit import Dataset, Run, evaluate
from openevalkit.judges import EnsembleJudge, LLMJudge, LLMConfig, Rubric

# Define rubric
rubric = Rubric(
    criteria=["correctness", "clarity", "completeness"],
    scale="0-1",
    criteria_descriptions={
        "correctness": "Factually accurate with no errors",
        "clarity": "Easy to understand and well-structured",
        "completeness": "Addresses all aspects of the question",
    },
    weights={"correctness": 3.0, "clarity": 1.5, "completeness": 1.5},
)

# Create diverse ensemble
ensemble = EnsembleJudge(
    judges=[
        LLMJudge(LLMConfig(model="gpt-4o", temperature=0.0), rubric),
        LLMJudge(LLMConfig(model="claude-3-5-sonnet-20241022"), rubric),
        LLMJudge(LLMConfig(model="gpt-4o-mini", temperature=0.0), rubric),
    ],
    method="median",        # Robust to outliers
    min_agreement=0.7,      # Warn on disagreement
    n_jobs=-1,              # All in parallel
)

# Create dataset
dataset = Dataset([
    Run(id="1", input="Explain gravity", output="Gravity is a fundamental force..."),
    Run(id="2", input="What causes rain?", output="Rain happens when clouds get heavy."),
])

# Evaluate
results = evaluate(dataset, judges=[ensemble])

# Inspect
print(results.aggregates)
for judgment in results.judgments[ensemble.name]:
    print(f"Score: {judgment.score:.2f}, Agreement: {judgment.metadata['agreement']:.2f}")
```