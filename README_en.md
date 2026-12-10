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

## Tables and listings in the paper

The [report](data/experiment/report.json) gives results by method and mode. [scenario_ids.json](data/experiment/scenario_ids.json) maps test scenario IDs to their numbers in the report.

| Paper result | Where to find or reproduce it |
|---|---|
| Table 1. Search modes | A joins field values with spaces. B encodes the same values as JSON with field names. C and D use A and B, respectively, with [filtering before ranking](docs/PROTOCOL.md). |
| Table 2. Ranking quality | The `ndcg_at_5` field in `primary.systems` gives mean nDCG@5 over 83 scenarios for each method in modes A–D. |
| Table 3. Item representation | For B−A and D−C over 83 scenarios, see `primary.paired_differences`. The `mean_difference` and `ci95` fields give the mean paired difference and its 95% bootstrap confidence interval. |
| Table 4. Filtering | For C−A and D−B over the same 83 scenarios, use the same fields in `primary.paired_differences`. |
| Table 5. Graded and strict scoring | For the same 53 scenarios with a full match, calculate C−A and D−B from the means in `graded_on_full_match_cohort` (partial credit allowed) and `full_match_sensitivity.systems` (full matches only). |
| Table 6. Refusals at a fixed threshold | In `refusals`, calculate C−A and D−B separately for correct refusals (`correct_refusals`, 26 queries without an answer) and false refusals (`false_refusals`, 106 queries with a full match). |
| After Table 6. Threshold tuning | In `refusal_threshold_comparison`, compare transferring the threshold from A to C or B to D (`transferred`) with tuning it separately for each filtered mode on the tuning set (`separate`). |

- **Listings 1 and 2.** The [notebook](menu_research/research.ipynb) shows menu item 831 as space-separated values and as JSON. The [`render` function](menu_research/src/schema.py) produces both representations.
- **Listings 3 and 4.** The [model registry](config/model_registry.json) supplies `encoding.query_template` and `encoding.document_template` for E5-base. Giga 480M and Qwen 0.6B share the same `encoding.query_template`.
- **Listing 5.** The [tuning set](data/experiment/tuning_scenarios.jsonl) contains both query formulations and the filters for scenario `NP03`.

## Materials and limitations

- The [data guide](data/README.md) covers the three menu tables, scenarios, judgments, rankings, embeddings, and evaluation outputs. The [research code](menu_research/README.md) builds searchable items from the CSV files, ranks them, and evaluates the results.
- The [protocol](docs/PROTOCOL.md) describes evaluation and optional CPU re-encoding. Re-encoding requires model weights. The [registry and manifests](config/README.md) record their revisions, checksums, and encoding settings.
- [Menu synthesis](docs/SYNTHESIS.md) uses seed `20261101`, three recipe datasets from Kaggle, a separate restaurant menu export, and the saved dish descriptions. Running the search experiment uses the finished CSV files supplied here.
- Query constraints were predefined. Some test examples informed refinements to the annotation rules. One human annotator made the manual decisions, and no independent second annotation was collected. [Appendix A](docs/LLM_PROMPTS.md) provides a prompt template and an example response for each task.

## Licenses

The research code is licensed under the [MIT License](LICENSE). The authors license their selection and organization of the corpus and the dish descriptions they prepared under CC BY 4.0, to the extent that they hold the relevant rights. Material derived from the source datasets remains subject to its original terms. [Corpus sources and terms](data/README.md#источники-и-условия-использования-корпуса).
