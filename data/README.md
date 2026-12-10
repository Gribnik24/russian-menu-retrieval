# Данные эксперимента

## Корпус меню

| Файл | Содержание |
|---|---|
| [categories.csv](corpus/categories.csv) | 13 категорий меню. |
| [dishes.csv](corpus/dishes.csv) | 643 блюда. Поле `category_id` связывает блюдо с категорией. |
| [menu_items.csv](corpus/menu_items.csv) | 900 позиций с вариантами порций, массой и ценами. Поле `dish_id` связывает позицию с блюдом. |

Каждый поиск выполняется по карточкам, собранным из этих таблиц. Идентификатор позиции в файлах эксперимента (`menu_item_id`) соответствует столбцу `id` в `menu_items.csv`.

### Источники и условия использования корпуса

Три CSV опубликованы как [Synthetic Russian-Language Restaurant Menu Corpus, версия 2](https://www.kaggle.com/datasets/nikitaarmbrister/synthetic-russian-language-restaurant-menu-corpus/versions/2). Рецептурные основы адаптированы из трёх наборов Kaggle: [147k culinary recipes](https://www.kaggle.com/datasets/rogozinushka/povarenok-recipes), [Indian Food 101](https://www.kaggle.com/datasets/nehaprabhavalkar/indian-food-101) и [Global Street Food Dataset](https://www.kaggle.com/datasets/benjnb/global-street-food-dataset).

На Kaggle выбрана категория **Other (specified in description)**. На авторский подбор и организацию корпуса и подготовленные для него описания распространяется [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) в пределах прав авторов. Для заимствованных материалов сохраняются условия исходных наборов.

## Сценарии и результаты

Файлы находятся в [experiment](experiment/). В формате JSONL каждая строка содержит одну запись.

| Файлы | Для чего нужны |
|---|---|
| `tuning_scenarios.jsonl`, `test_scenarios.jsonl` | 28 настроечных и 96 тестовых сценариев. У каждого две формулировки, условия поиска и указание, ищется ли блюдо или отдельная позиция. |
| [`scenario_ids.json`](experiment/scenario_ids.json) | Соответствие между обозначениями сценариев в файлах данных и их номерами в отчёте. |
| `judgments.jsonl`, `review_reference.json` | Итоговые оценки пар "сценарий - позиция" по шкале 0-2 и примеры, использованные при проверке программной разметки. Для каждого примера сохранены `scenario_id`, `menu_item_id`, `pair_id`, оценка `grade` и её обоснование `reason`. |
| `availability.json` | Для оценки отказов указывает, подтверждён ли полный ответ в меню, подтверждено ли его отсутствие или сведений недостаточно. |
| `bm25_grid_tuning.jsonl` | 1 120 выдач режима A: по одной на каждый из 56 настроечных запросов для каждого из 20 сочетаний параметров BM25. |
| `tuning_rankings.jsonl`, `rankings.jsonl` | Сохранённые выдачи для настройки и теста. Используются для выбора порогов и расчёта качества поиска. |
| `primary_per_query.jsonl`, `full_match_per_query.jsonl` | Эталонные значения nDCG@5 для отдельных формулировок при частичном зачете на 83 сценариях и строгом зачете на 53 сценариях. |
| [`report.json`](experiment/report.json) | Итоговые средние, доверительные интервалы, выбранные параметры и результаты оценки отказов. |

### Происхождение тестовых оценок

В [`judgments.jsonl`](experiment/judgments.jsonl) одна пара связывает сценарий с позицией меню. Для подсчёта тестовых пар выбраны записи с `split = test`. Поле `origin` указывает, как получена оценка.

| Этап разметки | Число пар | Как найти записи |
|---|---:|---|
| Пакет ручной разметки | 3 735 | Все остальные значения `origin`, кроме трёх перечисленных ниже |
| Первоначальная программная разметка | 11 204 | `automatic_human_guided_rules` |
| Пополнение набора после уточнения запросов | 31 | `automatic_expanded_pool_after_query_refresh` |
| Пополнение набора после проверки категорий | 59 | `automatic_expanded_pool_after_category_review` |
| **Всего** | **15 029** | |

В [отчёте](experiment/report.json) поле `automatically_labeled_initial_remainder` содержит только первоначальные 11 204 пары. Ещё 90 тестовых пар учтены в `expanded_pool_counts.test`. Всего вне пакета ручной разметки программно оценены 11 294 пары. Участие языковых моделей в работе с отдельными оценками описано в [приложении А](../docs/LLM_PROMPTS.md).

## Векторы и синтез

В [vectors](vectors/) для каждой модели сохранены четыре матрицы NumPy. В `a.npy` и `b.npy` строки соответствуют позициям меню в порядке возрастания их идентификаторов. В `tuning_queries.npy` и `test_queries.npy` формулировки идут в порядке записи сценариев и запросов внутри каждого сценария. Эти матрицы позволяют повторить ранжирование без загрузки весов.

В [synthesis](synthesis/) хранятся рецептурные основы (`world_templates.json`), итоговые описания блюд (`authored_descriptions.json`) и параметры подготовки блюд и порций (`corpus_corrections.json`). Порядок сборки меню приведён в [описании синтеза](../docs/SYNTHESIS.md).
