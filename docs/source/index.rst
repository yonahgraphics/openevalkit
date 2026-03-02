OpenEvalKit Documentation
=========================

.. image:: https://img.shields.io/pypi/v/openevalkit.svg
   :target: https://pypi.org/project/openevalkit/

.. image:: https://img.shields.io/pypi/pyversions/openevalkit.svg
   :target: https://pypi.org/project/openevalkit/

.. image:: https://img.shields.io/badge/License-MIT-blue.svg
   :target: https://github.com/yonahgraphics/openevalkit/blob/main/LICENSE

**OpenEvalKit** is a production-grade Python framework for evaluating LLM and agentic
systems. It combines traditional scorers, LLM judges, ensemble aggregation, and smart
caching to give you reliable, cost-effective evaluation of your AI outputs.

.. code-block:: python

   from openevalkit import Dataset, evaluate
   from openevalkit.judges import LLMJudge, LLMConfig, Rubric

   dataset = Dataset([
       {"input": "Explain Python", "output": "Python is a high-level language..."},
   ])

   rubric = Rubric(criteria=["helpfulness", "accuracy"], scale="0-1")
   judge = LLMJudge(LLMConfig(model="gpt-4o"), rubric)

   results = evaluate(dataset, judges=[judge])
   print(results.aggregates)


Why OpenEvalKit?
----------------

- **Production Ready** — Smart caching with LRU eviction, parallel execution, comprehensive error handling.
- **Cost Effective** — Intelligent caching avoids redundant LLM API calls.
- **Flexible Model Support** — 100+ models via `LiteLLM <https://github.com/BerriAI/litellm>`_: OpenAI, Anthropic, Google, Ollama (local), and more.
- **Reliable Evaluation** — Ensemble judges with configurable aggregation (average, median, majority vote, unanimous).
- **Developer Friendly** — Clean API, comprehensive type hints, extensible architecture.


.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   quickstart
   installation

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   concepts
   scorers
   judges
   ensemble
   caching
   configuration

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/index

.. toctree::
   :maxdepth: 1
   :caption: Development

   contributing
   changelog


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`