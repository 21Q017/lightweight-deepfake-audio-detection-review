# Lightweight Deepfake Audio Detection: Literature Catalog & Pilot Artifacts

Companion repository for the *Applied Soft Computing* review manuscript:
**“Lightweight deepfake audio detection: A scoping review of knowledge distillation, model compression and inference cost”**
Authors: Haoyang Meng, Yunqi Tang (Corresponding Author), Yijia Sun, Yu Li (People’s Public Security University of China).

## Repository Summary (Synced 2026-12-13, review revision)

- **142 Manuscript References** (`[1]`–`[142]`), numbered by **order of first appearance** in the revised manuscript (Elsevier numeric style). The `previous_ref_id` column retains the earlier numbering.
- **70 Primary Resource-Efficient Studies (2021–2026)**: **38** Route 1 (Lightweight Architectures & NAS/Evolutionary Search), **18** Route 2 (Knowledge Distillation), **14** Route 3 (Model & Representation Compression).
- **72 Supporting Citations**: 12 surveys/guidelines, 31 benchmarks or comparators, 27 methodological/SSL/soft-computing foundations or precedents, and 2 excluded scope-boundary exemplars.
- **Full 70-Study Audit**: measured latency `20/70 (28.6%)`, explicit timing boundary `15/70 (21.4%)`, inference memory (RAM/VRAM) `7/70 (10.0%)`, zero-exposure cross-corpus evaluation `28/70 (40.0%)`.

## Contents

| Path | Description |
| --- | --- |
| `literature_catalog.csv` / `.json` | Complete 142-entry structured register with route, subroute, DOI/URL, and per-study reporting audit flags. |
| `references.bib` | BibTeX file with all 142 references ordered 1-to-1 with `[1]`–`[142]` in the revised manuscript. |
| `data/master_literature_audit.csv` | Complete primary vs. supporting reconciliation and audit ledger; `ref_id` is the manuscript number, `previous_ref_id` the pre-revision number. |
| `data/extracted_references.txt` / `.json` | Exact `[1]`–`[142]` reference strings matching the revised manuscript bibliography. |
| `analysis/` | Publication-year, theme, venue and publication-type summaries plus the 70-study reporting audit (`literature_analysis.md`, `literature_analysis_zh.md`, CSVs, and PNG/SVG charts). |
| `pilot/` | Post-hoc Section 8 pilot summary CSVs (`stage1`, `stage2`, 8-checkpoint `stage3`, `analysis1`–`analysis3`), deterministic Python scripts, and `verify.py`. |
| `CITATION.cff` | Machine-readable citation metadata. |

## Reproducing the headline counts

```sh
cd pilot
python verify.py
```

`verify.py` requires no GPU and no audio: it re-counts the register and the retained pilot summaries and asserts

- Table 8 audit counts — Route 1 `38/13/11/5/15`, Route 2 `18/4/1/1/5`, Route 3 `14/3/3/1/8`, All `70/20/15/7/28` (rows / measured latency / timing boundary / inference memory / zero exposure).
- Table 14 within-±0.20 pp counts at rank 64 (`9/13`) and rank 8 (`7/13`), under both the point-estimate and full-interval criteria.
- Excluding the three LA19 evaluation pairs that share the training source: `6/10` at rank 64 and `4/10` at rank 8.
- FMFCC-A evaluation rows (`FMFCC_A_eval20k`, 20,000 trials; the corpus is used only as a test set; label-key SHA-256 `b8aa327461463c5234508f6b1409ed5df425ecf3eb727d5bb3b2362a1713a41e`).

A passing run is archived in `pilot/verify_output.txt`.

## Pilot artifacts

Bootstrap intervals use `N_BOOT = 2000` paired draws with `seed = 1234`. Track C covers 8 frozen checkpoints on five evaluation splits; prior-author MSLA checkpoints are excluded from all quantitative files. The research scripts in `pilot/` document the original environment and require separate access to audio and model weights. See `pilot/README.md`.

## License

Catalog data are released under CC0-1.0 (see `LICENSE`). Access to the underlying speech recordings follows each corpus provider’s terms.
