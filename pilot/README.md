# Post-Hoc Diagnostic Pilot Artifacts (Section 8)

All pilot artifacts evaluate **existing frozen checkpoints without classifier retraining** using complete source PCA bases fitted on **ASVspoof 2019 LA train (25,380 utterances; seed 1234)**.

## Files

- `stage1_summary.csv`: Track A late task-fused SLS rank sweep (`k=1..256`, `ref99`, `original`) across all five official evaluation splits (`LA19_eval`, `LA21_eval`, `DF21_eval`, `ITW_full`, `FMFCC_A_eval20k`) plus archival `FMFCC_A_full`.
- `stage2_summary.csv`: Track B early CNN LayerNorm bottleneck sensitivity.
- `stage3_all_models_summary.csv`: Track C cross-teacher PCA sweep across the **8 non-MSLA frozen checkpoints** (`aasist_la`, `aasist_df`, `xlsr_gustking`, `wavlm_asv19`, `wav2vec2_asv19`, `hubert_asv19`, `whisper_base`, `aasist_raw`) with paired 95% bootstrap confidence intervals. Prior author MSLA checkpoints are strictly excluded from all quantitative files.
- `analysis1_pc_discriminability.csv`, `analysis2_subspace_coverage.csv`, `analysis3_layer_drift.csv`: Per-PC Fisher/ROC-AUC separability, subspace alignment/principal angles, and layerwise state-deviation trajectories.
- `run_full_pilot.py`, `run_stage3_worker.py`, `run_mechanistic_diagnostics.py`, `build_manifests.py`: Deterministic evaluation and manifest-audit scripts (`FP32`, `TF32 off`, batch-safe). They document the original environment, including additional checkpoints outside the article, host-specific paths and local model-loading dependencies; they require separate access to audio, model weights and the original environment.
- `verify.py`: Standalone summary checker (see below). `verify_output.txt` archives a passing run.

## Verification

Run `python verify.py` from this folder with Python 3 to reproduce Table 8 (route-level audit counts), Table 14 (within-tolerance counts at ranks 8 and 64, including the 6/10 and 4/10 non-source counts excluding LA19 evaluation pairs) and to check the FMFCC-A evaluation rows. It reads `../data/master_literature_audit.csv` and the CSVs here, uses retained summaries only and requires no GPU.

The FMFCC-A corpus is used only as an evaluation (test) set. `FMFCC_A_eval20k` is the official split; its label-key SHA-256 is `b8aa327461463c5234508f6b1409ed5df425ecf3eb727d5bb3b2362a1713a41e`. The full 50k manifest SHA-256 is `b67a611ee51a560a1e801ce3403f122685315a5074e5ea3a42b86b05f23dff54`.

Bootstrap intervals are archived outputs from the evaluation code with `N_BOOT = 2000` and `seed = 1234`. Regeneration requires paired trial scores, which are not distributed here. The inference-memory audit field counts any reported inference-time memory figure, including the mean incremental memory reported in reference [79].
