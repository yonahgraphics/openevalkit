# Changelog

## v0.1.7 (2026-04-04)

- `evaluate()` now warns clearly when evaluations fail instead of returning empty results silently.
- `Dataset()` now validates items are `Run` objects, raising `TypeError` for dicts or other types.

## v0.1.6 (2026-04-04)

- Added 10 new scorers across 4 categories:
  - **Text Similarity**: `LevenshteinDistance`, `FuzzyMatch`, `BLEU`, `ROUGE` (ROUGE-L)
  - **Token-Level**: `TokenF1`, `LengthRatio`
  - **Structural**: `StartsWith`, `EndsWith`, `LengthCheck`
  - **Semantic**: `CosineSimilarity` (embedding-based via litellm)
- No new dependencies — all scorers use stdlib, numpy, and litellm (existing deps).
- Added comprehensive test suite (177 tests).

## v0.1.5 (2026-03-01)

- Added project links to PyPI (Homepage, Repository, Bug Tracker, Changelog, Documentation).

## v0.1.4

- Added ensemble judge with configurable aggregation methods (average, median, majority vote, unanimous).
- Added parallel execution for ensemble judges (`n_jobs` parameter).
- Added inter-judge agreement monitoring (`min_agreement`).

## v0.1.3

- Added LLM judge with LiteLLM integration (100+ models).
- Added `Rubric` with criteria descriptions and weights.
- Added custom prompt template support.
- Added confidence scoring with configurable aggregation methods.

## v0.1.2

- Added rule-based scorers: `RegexMatch`, `JSONValid`, `ContainsKeywords`.
- Added performance scorers: `Latency`, `Cost`, `TokenCount`.

## v0.1.1

- Added SQLite-based caching with LRU eviction and age-based cleanup.
- Added parallel evaluation with `ThreadPoolExecutor`.
- Added `EvalConfig` for customizing evaluation behavior.

## v0.1.0

- Initial release.
- Core data model: `Run`, `Dataset`, `Score`, `EvaluationResult`.
- `ExactMatch` scorer.
- Dataset loading from JSONL and CSV.
- Basic `evaluate()` function.