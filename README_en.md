# russian-menu-retrieval

[Русская версия](README.md)

Code and data for *Effects of Data Representation Format and Predefined Filters on Semantic Search Quality in a Restaurant Menu* by N. V. Armbrister and I. I. Dolgopolov. A synthetic Russian-language menu was used to evaluate how item representation and filtering by predefined constraints affect ranking quality for the top five search results. The lexical retrieval method BM25 was compared with four embedding models (MiniLM, E5-base, Giga 480M, and Qwen 0.6B).

The synthetic Russian-language menu has 13 categories, 643 dishes, and 900 orderable items. The experiment included 28 tuning scenarios and 96 test scenarios, with two query formulations per scenario. The three CSV files match [Synthetic Russian-Language Restaurant Menu Corpus on Kaggle](https://www.kaggle.com/datasets/nikitaarmbrister/synthetic-russian-language-restaurant-menu-corpus/versions/2).

## Reproduce the results

The experiment used Python 3.12.7. From the repository root, run `python -m venv .venv`. Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run

```console
python -m pip install -r requirements.txt
python -m menu_research.src verify
python -m menu_research.src evaluate
```

`verify` recomputes BM25 from the menu, reruns dense retrieval using the saved embeddings, and checks rankings, relevance judgments, threshold selection, and metrics against the reference results. A successful run returns `"status": "passed"`. Near-equal float32 scores can change the ordering of individual servings. The verifier lists these cases and checks that the final metrics agree. Once the dependencies are installed, the repository files and a CPU suffice for this calculation.

`evaluate` prints a JSON report computed from the saved rankings. The [research notebook](menu_research/research.ipynb) includes worked examples and tables with saved outputs that can be read directly on GitHub.

| Paper result | Where to find or reproduce it |
|---|---|
| Modes A, B, C and D and menu item formats | A joins field values with spaces. B serializes the same fields as JSON. C and D apply predefined scenario filters before ranking. The notebook shows an example of both representations. |
| Tables 2 and 3 | Mean nDCG@5 over 83 scenarios, and a comparison of two grading schemes on the same 53 scenarios. The [report](data/experiment/report.json) lists scenario IDs and counts by group. |
| Tables 4 and 5 | Paired differences, sample standard deviations, and individual 95% bootstrap intervals across scenarios. See `primary.paired_differences` in the report. |
| Refusals | Correct and false refusals under transferred and separately tuned thresholds. See `refusal_threshold_comparison` in the report. |

## Materials and limitations

- The [data guide](data/README.md) covers the three menu tables, scenarios, judgments, rankings, embeddings, and evaluation outputs. The [research code](menu_research/README.md) builds searchable items from the CSV files, ranks them, and evaluates the results.
- The [protocol](docs/PROTOCOL.md) describes evaluation and optional CPU re-encoding. Re-encoding requires model weights. The [registry and manifests](config/README.md) record their revisions, checksums, and encoding settings.
- [Menu synthesis](docs/SYNTHESIS.md) uses seed `20261101`, three recipe datasets from Kaggle, a separate restaurant menu export, and the saved dish descriptions. Running the search experiment uses the finished CSV files supplied here.
- Query constraints were predefined. Some test examples informed refinements to the annotation rules. One human annotator made the manual decisions, and no independent second annotation was collected. [Appendix A](docs/LLM_PROMPTS.md) provides a prompt template and an example response for each task.

## Licenses

The research code is licensed under the [MIT License](LICENSE). The authors license their selection and organization of the corpus and the dish descriptions they prepared under CC BY 4.0, to the extent that they hold the relevant rights. Material derived from the source datasets remains subject to its original terms. [Corpus sources and terms](data/README.md#источники-и-условия-использования-корпуса).
