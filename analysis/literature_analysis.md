# Literature analysis

This analysis summarizes the 118 references extracted from `蒸馏与轻量化综述_ASOC投稿版_20261212.docx`. Thematic assignment is rule-based and intended as a lightweight navigation aid rather than a replacement for the paper's manual taxonomy.

## Coverage

- Total references: **118**
- References with DOI: **104**
- References with any URL: **118**
- Publication years represented: **2015–2027**
- References published in 2024 or later: **79** (66.9%)

## Publication type

| Publication type | Count |
| --- | ---: |
| conference or workshop paper | 66 |
| journal article | 46 |
| preprint | 5 |
| online resource | 1 |

## Thematic distribution

| Theme | Count |
| --- | ---: |
| Route 1: lightweight architecture and deployment | 32 |
| General deepfake detection and robustness | 19 |
| Route 2: knowledge distillation | 19 |
| Route 3: model and representation compression | 17 |
| Surveys, methodology and reporting frameworks | 12 |
| Foundation models and SSL representations | 9 |
| Benchmarks, datasets and evaluation protocols | 7 |
| Adjacent tasks and boundary references | 3 |

## Publication-year distribution

| Year | Count |
| --- | ---: |
| 2015 | 2 |
| 2017 | 2 |
| 2019 | 2 |
| 2020 | 1 |
| 2021 | 10 |
| 2022 | 13 |
| 2023 | 9 |
| 2024 | 18 |
| 2025 | 22 |
| 2026 | 35 |
| 2027 | 4 |

## Most frequent venues

| Venue | Count |
| --- | ---: |
| Applied Soft Computing | 7 |
| Interspeech 2026 | 6 |
| Interspeech 2022 | 5 |
| arXiv | 5 |
| ICASSP 2022 - 2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP) | 5 |
| IEEE/ACM Transactions on Audio, Speech, and Language Processing | 5 |
| Interspeech 2025 | 5 |
| ICASSP 2024 - 2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP) | 5 |
| ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP) | 4 |
| Advances in Neural Information Processing Systems | 4 |
| Computer Speech & Language | 3 |
| Interspeech 2021 | 3 |
| IEEE Signal Processing Letters | 3 |
| ICASSP 2025 - 2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP) | 3 |
| Electronics | 2 |

## Interpretation

1. The catalog is strongly recent: 79 of 118 references date from 2024 or later, matching the manuscript's focus on current deployment-oriented audio deepfake detection.
2. The largest technical cluster is Route 1, covering lightweight architectures, efficient sequence models, parameter-efficient SSL use, edge/browser deployment, and real-time applications.
3. Knowledge distillation forms a substantial second cluster, including output, feature, self-, multi-teacher, online, and task-aware distillation. Several entries overlap with compression because pruning or low-rank adaptation is jointly optimized with distillation.
4. The compression cluster is broader than model compression alone: it includes dataset pruning, early exit, layer truncation, information bottlenecks, PCA/representation analysis, neural stitching, and evidence-subspace diagnostics.
5. Benchmark and protocol papers remain essential because cost-aware comparisons are only interpretable when corpus exposure, train/test separation, EER/min-tDCF, input duration, batch size, and timing boundaries are explicit.

## Files

- `../literature_catalog.csv`: spreadsheet-friendly catalog.
- `../literature_catalog.json`: machine-readable catalog.
- `../references.bib`: BibTeX entries with readable author-year keys; each entry records its manuscript number in `note`.
- `figures/references_by_year.png`, `figures/references_by_theme.png`, `figures/publication_types.png`: visual summaries.
