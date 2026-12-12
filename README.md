# A review about lightweight deepfake audio detection

A structured literature catalog supporting the review manuscript **“Lightweight deepfake audio detection: A review of knowledge distillation, model compression and inference cost”**.

The repository packages the manuscript's 118 references into reusable bibliographic formats and adds a lightweight, reproducible analysis of publication years, venues, publication types, and thematic coverage.

> 中文说明：本项目把投稿版综述中的 118 条参考文献整理成 CSV、JSON 和 BibTeX，并附带简要统计分析与图表，便于后续写论文时引用、复查和更新。

## Contents

| Path | Description |
| --- | --- |
| `literature_catalog.csv` | Spreadsheet-friendly catalog with authors, title, year, venue, DOI/URL, publication type, theme, and original reference string. |
| `literature_catalog.json` | Machine-readable version of the same catalog. |
| `references.bib` | BibTeX entries for all 118 references. |
| `data/extracted_references.txt` | Exact reference strings extracted from the manuscript bibliography. |
| `data/crossref_metadata.json` | Normalized DOI metadata cached from the local bibliography cache and Crossref API. |
| `analysis/literature_analysis.md` | English analysis of the catalog. |
| `analysis/literature_analysis_zh.md` | 中文简要分析。 |
| `analysis/figures/` | Publication-year, thematic-distribution, and publication-type charts. |
| `scripts/build_catalog.py` | Rebuild script for the catalog, BibTeX file, tables, and figures. |

## Quick use in a paper

### BibTeX

Copy `references.bib` into your paper project, or copy only the entries you need. Entries use readable author-year keys, and each entry records its manuscript bibliography number in the `note` field, for example:

```bibtex
@article{martinezechevarria2026generalization,
  ...
  note = {Manuscript reference [1]}
}
```

Then cite normally in LaTeX:

```latex
Recent deployment-oriented studies highlight the generalization gap
in audio deepfake detection \cite{martinezechevarria2026generalization}.
```

### Spreadsheet review

Open `literature_catalog.csv` in Excel, WPS, or another spreadsheet tool. Useful columns include:

- `ref_id`: position in the manuscript bibliography;
- `primary_theme_label`: broad navigation category;
- `secondary_tags`: optional topical labels;
- `doi` and `url`: source links;
- `raw_reference`: exact bibliography string from the manuscript.

## Thematic categories

The catalog uses broad, rule-based categories for navigation:

1. Route 1: lightweight architecture and deployment
2. Route 2: knowledge distillation
3. Route 3: model and representation compression
4. Benchmarks, datasets and evaluation protocols
5. Foundation models and SSL representations
6. General deepfake detection and robustness
7. Surveys, methodology and reporting frameworks
8. Adjacent tasks and boundary references

These tags are intentionally simple. They are useful for filtering and analysis, but the manuscript text remains the authoritative source for nuanced classification.

## Rebuild the catalog

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Rebuild from the already committed extracted references:

```bash
python scripts/build_catalog.py
```

Optionally refresh extraction from the source DOCX and reuse a local bibliography cache:

```bash
python scripts/build_catalog.py \
  --docx "/path/to/蒸馏与轻量化综述_ASOC投稿版_20261212.docx" \
  --local-cache "/path/to/bibliography-cache.json"
```

The script uses the Crossref API only for DOI records missing from the local metadata cache and stores normalized metadata in `data/crossref_metadata.json`.

## Caveats

- The full manuscript DOCX is **not** included in this repository; only the bibliography-derived catalog is included.
- Crossref metadata can differ from publisher formatting. The `raw_reference` column preserves the exact manuscript bibliography string for verification.
- The thematic labels are heuristic navigation aids and should be manually checked before being reused as a formal taxonomy.
- Bibliographic metadata is factual information, but the referenced papers themselves remain copyrighted by their respective authors and publishers.

## License

- Scripts and repository documentation: MIT License.
- Bibliographic data files: CC0 1.0 dedication to the extent permitted by law.

See `LICENSE` for details.
