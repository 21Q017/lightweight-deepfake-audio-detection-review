#!/usr/bin/env python3
"""
Unified single-GPU (CUDA_VISIBLE_DEVICES=2), resumable, seed=1234 full-dataset
pilot evaluation across 5 complete datasets:
  - ITW_full (31,779)
  - FMFCC_A_full (50,000 + eval20k split)
  - LA19_eval (71,237)
  - LA21_eval (148,176)
  - DF21_eval (533,925 scorable of 533,928 official trials)

Stages:
  1. Track A (stage1_a1_sls): XLS-R+SLS full-source (25,380 LA19) PCA rank sweep
  2. Track B (stage2_early_cnn): Early CNN LayerNorm depth control (reuses existing
     full-25380 basis & ITW scores; runs remaining 4 full datasets)
  3. Track C (stage3_a3_cross): 11 cross-teacher backbones, each fitted on full 25,380
     LA19 train and evaluated across all 5 complete datasets
"""

from __future__ import annotations

import os

os.environ.update(
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="1",
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONHASHSEED="1234",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
)

import csv
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/ssl_teacher_switch_20261127")
SCRIPTS_DIR = ROOT / "scripts"
TOOLS_DIR = Path("/root/autodl-tmp/蒸馏实验/论文项目/tools")
FALG_DIR = Path("/root/autodl-tmp/FALG-Mamba_code")
SLS_REPO = ROOT / "SLSforASVspoof-2021-DF"
FAIRSEQ_DIR = next(
    (p for p in (
        ROOT / "env/sls_src/fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1",
        ROOT / "SSL_Anti-spoofing/fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1",
    ) if p.is_dir()),
    ROOT / "SSL_Anti-spoofing/fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1",
)
for p in (FAIRSEQ_DIR, SLS_REPO, SCRIPTS_DIR, TOOLS_DIR, FALG_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from four_gpu_lease_20261024 import gpu_lease  # noqa: E402
from sls_layer_panel import Audio, Panel, eer  # noqa: E402
from sls_layer_panel_manifests import sha  # noqa: E402
from sls_panel_fairseq312 import load_teacher  # noqa: E402
import eval_metric_LA as em  # noqa: E402
import multi_ssl_pca as msp  # noqa: E402

RUN_DIR = ROOT / "runs" / "asoc_full_pilot_20261211"
MANIFEST_DIR = RUN_DIR / "manifests"
DATA_ROOT = Path("/root/autodl-tmp/data")
SLS_WEIGHT = ROOT / "weights" / "MMpaper_model.pth"

DOMAINS = ["ITW_full", "FMFCC_A_full", "LA19_eval", "LA21_eval", "DF21_eval"]
A_DIMS = (1, 4, 8, 16, 32, 64, 128, 256)
N_BOOT = 2000

CNN_PRIOR_DIR = ROOT / "runs" / "teacher_cnn_bottleneck_20261204"
CNN_ARMS = ["time99", "channel256", "time99_channel256"]

CROSS_TEACHERS = [
    "aasist_raw",
    "whisper_base",
    "wavlm_asv19",
    "wav2vec2_asv19",
    "hubert_asv19",
    "aasist_la",
    "aasist_df",
    "xlsr_gustking",
    "msla_ITW",
    "msla_LA21",
    "msla_DF21",
]

COST_MODEL_2019 = {
    "Pspoof": 0.05,
    "Ptar": 0.95 * 0.99,
    "Pnon": 0.95 * 0.01,
    "Cmiss_asv": 1,
    "Cfa_asv": 10,
    "Cmiss_cm": 1,
    "Cfa_cm": 10,
}

COST_MODEL_2021 = {
    "Pspoof": 0.05,
    "Ptar": 0.95 * 0.99,
    "Pnon": 0.95 * 0.01,
    "Cmiss": 1,
    "Cfa": 10,
    "Cfa_spoof": 10,
}

_ASV_CACHE: dict[str, tuple] = {}


def set_repro() -> None:
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def save_npz(path: Path, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **kwargs)
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def update_status(stage: str, **kw) -> None:
    payload = {
        "stage": stage,
        "pid": os.getpid(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **kw,
    }
    write_json(RUN_DIR / "status.json", payload)
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def load_manifest(name: str) -> list[dict]:
    return json.loads((MANIFEST_DIR / f"{name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Fast Paired Label-Stratified Bootstrap CI & Official min t-DCF
# ---------------------------------------------------------------------------
class RankedEER:
    """Presorted structure matching paired_pca_ci.py for zero-sort bootstrap."""

    def __init__(self, y: np.ndarray, score: np.ndarray) -> None:
        self.order = np.argsort(-score, kind="stable")
        self.label = y[self.order]
        self.ends = np.r_[np.flatnonzero(np.diff(score[self.order])), len(y) - 1]
        self.n1 = int(y.sum())
        self.n0 = int(len(y) - self.n1)

    def eer(self, w: np.ndarray) -> float:
        ws = w[self.order]
        tp = np.cumsum(ws * self.label)[self.ends]
        fp = np.cumsum(ws * (1 - self.label))[self.ends]
        diff = fp / self.n0 + tp / self.n1 - 1.0
        idx = int(diff.searchsorted(0.0))
        if idx >= len(diff):
            idx = len(diff) - 1
        x0 = fp[idx - 1] / self.n0 if idx > 0 else 0.0
        d0 = diff[idx - 1] if idx > 0 else -1.0
        denom = diff[idx] - d0
        if denom == 0.0:
            return float(100.0 * x0)
        return float(100.0 * (x0 + (fp[idx] / self.n0 - x0) * (-d0) / denom))


def paired_bootstrap_ci(
    labels: np.ndarray,
    base_scores: np.ndarray,
    test_scores: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = 1234,
) -> tuple[float, float, float]:
    y = np.asarray(labels, dtype=np.int64)
    base_r = RankedEER(y, np.asarray(base_scores, dtype=np.float64))
    test_r = RankedEER(y, np.asarray(test_scores, dtype=np.float64))
    w_unit = np.ones(len(y), dtype=np.int64)
    delta = test_r.eer(w_unit) - base_r.eer(w_unit)
    rng = np.random.default_rng(seed)
    idx0 = np.flatnonzero(y == 0)
    idx1 = np.flatnonzero(y == 1)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s0 = rng.choice(idx0, len(idx0), replace=True)
        s1 = rng.choice(idx1, len(idx1), replace=True)
        w = np.bincount(np.concatenate((s0, s1)), minlength=len(y))
        diffs[b] = test_r.eer(w) - base_r.eer(w)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return float(delta), float(lo), float(hi)


def _get_asv_params(domain: str) -> tuple:
    if domain in _ASV_CACHE:
        return _ASV_CACHE[domain]
    if domain == "LA19_eval":
        asv_path = DATA_ROOT / "2019LA/ASVspoof2019_LA_asv_scores/ASVspoof2019.LA.asv.eval.gi.trl.scores.txt"
        tar, non, spf = [], [], []
        for ln in asv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            p = ln.split()
            if len(p) < 3:
                continue
            v = float(p[-1])
            lab = p[1].lower()
            if lab == "target":
                tar.append(v)
            elif lab == "nontarget":
                non.append(v)
            elif lab == "spoof":
                spf.append(v)
        tar, non, spf = np.asarray(tar), np.asarray(non), np.asarray(spf)
        _, thr = em.compute_eer(tar, non)
        pfa, pmiss, pmiss_spoof, _ = em.obtain_asv_error_rates(tar, non, spf, thr)
        _ASV_CACHE[domain] = (float(pfa), float(pmiss), float(pmiss_spoof))
    elif domain == "LA21_eval":
        asv_key = DATA_ROOT / "2021LA/keys/ASV/trial_metadata.txt"
        asv_scr = DATA_ROOT / "2021LA/keys/ASV/ASVTorch_Kaldi/score.txt"
        k_df = pd.read_csv(asv_key, sep=" ", header=None)
        s_df = pd.read_csv(asv_scr, sep=" ", header=None)
        mask = k_df[7] == "eval"
        k_ev = k_df[mask]
        s_ev = s_df[mask]
        tar = s_ev[2][k_ev[5] == "target"].to_numpy(dtype=np.float64)
        non = s_ev[2][k_ev[5] == "nontarget"].to_numpy(dtype=np.float64)
        spf = s_ev[2][k_ev[5] == "spoof"].to_numpy(dtype=np.float64)
        _, thr = em.compute_eer(tar, non)
        pfa, pmiss, _, pfa_spoof = em.obtain_asv_error_rates(tar, non, spf, thr)
        _ASV_CACHE[domain] = (float(pfa), float(pmiss), float(pfa_spoof))
    else:
        raise ValueError(domain)
    return _ASV_CACHE[domain]


def compute_min_tdcf(domain: str, labels: np.ndarray, scores: np.ndarray) -> float | None:
    if domain not in ("LA19_eval", "LA21_eval"):
        return None
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if np.unique(s).size < 3 or not np.isfinite(s).all():
        return None
    # Higher score = spoof in our saved arrays; t-DCF expects higher = bonafide
    bona_cm = -s[y == 0]
    spoof_cm = -s[y == 1]
    if domain == "LA19_eval":
        pfa, pmiss, pmiss_spoof = _get_asv_params(domain)
        curve, _ = em.compute_tDCF_legacy(bona_cm, spoof_cm, pfa, pmiss, pmiss_spoof, COST_MODEL_2019, False)
    else:
        pfa, pmiss, pfa_spoof = _get_asv_params(domain)
        curve, _ = em.compute_tDCF(bona_cm, spoof_cm, pfa, pmiss, pfa_spoof, COST_MODEL_2021, False)
    return float(np.min(curve))


def summarize_domain_arms(
    model_name: str,
    domain: str,
    ids: np.ndarray,
    labels: np.ndarray,
    arms: list[str],
    scores_mat: np.ndarray,
    split_tags: np.ndarray | None = None,
    eig: np.ndarray | None = None,
    rank_map: dict[str, int] | None = None,
    base_col_for_ci: int = 0,
    ci_arm_indices: set[int] | None = None,
    extra_cols_fn=None,
) -> list[dict]:
    """Compute metrics for a domain and, when domain == 'FMFCC_A_full', also emit 'FMFCC_A_eval20k'."""
    views = [(domain, np.ones(len(labels), dtype=bool))]
    if domain == "FMFCC_A_full" and split_tags is not None:
        eval_mask = split_tags == "eval"
        if eval_mask.any():
            views.append(("FMFCC_A_eval20k", eval_mask))

    out_rows = []
    for sub_name, mask in views:
        y = labels[mask]
        sub_scores = scores_mat[mask]
        orig_eer = eer(y, sub_scores[:, 0])
        base_eer = eer(y, sub_scores[:, base_col_for_ci])
        n_bon = int((y == 0).sum())
        n_spf = int((y == 1).sum())

        for j, arm in enumerate(arms):
            s = sub_scores[:, j]
            cur_eer = eer(y, s)
            d_orig = cur_eer - orig_eer
            d_base = cur_eer - base_eer
            rho_orig = 1.0 if j == 0 else float(spearmanr(sub_scores[:, 0], s).statistic)
            tdcf = compute_min_tdcf(sub_name, y, s)

            lo_b, hi_b = None, None
            lo_o, hi_o = None, None
            if ci_arm_indices is not None and j in ci_arm_indices and j != base_col_for_ci:
                _, lo_b, hi_b = paired_bootstrap_ci(y, sub_scores[:, base_col_for_ci], s)
            if ci_arm_indices is not None and j in ci_arm_indices and j != 0 and base_col_for_ci != 0:
                _, lo_o, hi_o = paired_bootstrap_ci(y, sub_scores[:, 0], s)
            elif ci_arm_indices is not None and j in ci_arm_indices and j != 0 and base_col_for_ci == 0:
                lo_o, hi_o = lo_b, hi_b

            var_pct = None
            if eig is not None and rank_map is not None and arm in rank_map:
                rk = rank_map[arm]
                var_pct = float(100.0 * eig[:rk].sum() / eig.sum()) if rk < len(eig) else 100.0

            rec = {
                "model": model_name,
                "domain": sub_name,
                "arm": arm,
                "n": int(len(y)),
                "n_bonafide": n_bon,
                "n_spoof": n_spf,
                "var_pct": var_pct,
                "eer_pct": float(cur_eer),
                "delta_vs_ref_pp": float(d_base),
                "ci95_low_ref": lo_b,
                "ci95_high_ref": hi_b,
                "delta_vs_orig_pp": float(d_orig),
                "ci95_low_orig": lo_o,
                "ci95_high_orig": hi_o,
                "spearman_rho_orig": rho_orig,
                "min_tdcf": tdcf,
            }
            if extra_cols_fn is not None:
                rec.update(extra_cols_fn(sub_name, mask, j, arm))
            out_rows.append(rec)
    return out_rows


# ---------------------------------------------------------------------------
# Safe DataLoader wrapper (preserves last batch, logs any corrupt file)
# ---------------------------------------------------------------------------
def iter_batches(rows: list[dict], batch_size: int, num_workers: int = 4):
    loader = torch.utils.data.DataLoader(
        Audio(rows),
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
    )
    for x, indices, errors in loader:
        idx_list = [int(i) for i in indices]
        err_list = list(errors)
        bad = [(idx_list[k], err_list[k]) for k in range(len(idx_list)) if err_list[k]]
        if bad:
            good_pos = [k for k in range(len(idx_list)) if not err_list[k]]
            yield x[good_pos] if good_pos else None, [idx_list[k] for k in good_pos], bad
        else:
            yield x, idx_list, []


def time_maps():
    tc = 199.5 + 320 * torch.arange(201, dtype=torch.float64, device="cuda")
    sc = 323 + 648 * torch.arange(99, dtype=torch.float64, device="cuda")
    bins = ((tc[None] >= sc[:, None] - 324) & (tc[None] < sc[:, None] + 324)).float()
    assert (bins.sum(1) > 0).all()
    return bins / bins.sum(1, keepdim=True), (tc[:, None] - sc).abs().argmin(1)


def extract_sls_fusion(model, panel, wave: torch.Tensor) -> torch.Tensor:
    layers = model.ssl_model.model(wave, mask=False, features_only=True)["layer_results"]
    pool, full = panel.get_atten_features(layers)
    gate = model.sig(model.fc0(pool)).unsqueeze(-1)
    return (gate * full).sum(1)


# ---------------------------------------------------------------------------
# Stage 1: Track A (XLS-R+SLS Full-25,380 LA19 PCA Rank Sweep across 5 Datasets)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_stage1_a1() -> tuple[object, object]:
    out_dir = RUN_DIR / "stage1_a1_sls"
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher_sha = sha(SLS_WEIGHT)
    model = load_teacher(SLS_WEIGHT).cuda().eval().requires_grad_(False)
    panel = Panel(model)
    down, nearest = time_maps()

    # 1.1 Fit or load full-25,380 LA19 SLS_fusion PCA basis
    basis_file = out_dir / "basis_full25380.npz"
    train_rows = load_manifest("LA19_train_full")
    if not basis_file.exists():
        update_status("stage1_fitting_pca", n_train=len(train_rows))
        sums = torch.zeros(1024, device="cuda", dtype=torch.float64)
        cross = torch.zeros((1024, 1024), device="cuda", dtype=torch.float64)
        n_frames = 0
        done_utts = 0
        for wave, good_ix, bad in iter_batches(train_rows, batch_size=32, num_workers=4):
            assert not bad, f"Unexpected failure in LA19_train_full: {bad}"
            feat = extract_sls_fusion(model, panel, wave.cuda(non_blocking=True))
            assert feat.shape[1:] == (201, 1024)
            x = feat.reshape(-1, 1024)
            sums += x.sum(0, dtype=torch.float64)
            cross += (x.T @ x).double()
            n_frames += int(x.shape[0])
            done_utts += len(good_ix)
            if done_utts % 2048 < 32 or done_utts == len(train_rows):
                print(f"[Stage1 Fit] {done_utts}/{len(train_rows)} utts", flush=True)
        assert done_utts == 25380 and n_frames == 25380 * 201
        mu = (sums / n_frames).cpu().numpy()
        cov = (cross / n_frames).cpu().numpy() - np.outer(mu, mu)
        eig, vec = np.linalg.eigh((cov + cov.T) / 2.0)
        eig = eig[::-1].copy()
        vec = vec[:, ::-1].copy()
        assert eig.min() >= -1e-5 * eig.max()
        eig = eig.clip(min=0.0)
        signs = np.sign(vec[np.abs(vec).argmax(0), np.arange(vec.shape[1])])
        signs[signs == 0] = 1.0
        vec *= signs[None]
        save_npz(
            basis_file,
            mean=mu.astype(np.float32),
            eigenvalues=eig,
            loadings=vec[:, :256].astype(np.float32),
            n_train=len(train_rows),
            n_frames=n_frames,
            teacher_sha=teacher_sha,
        )

    with np.load(basis_file) as f:
        assert f["teacher_sha"].item() == teacher_sha
        mu = torch.tensor(f["mean"], dtype=torch.float32, device="cuda")
        q = torch.tensor(f["loadings"], dtype=torch.float32, device="cuda")
        eig = f["eigenvalues"].astype(np.float64)

    arms = ["original", "time99"] + [f"time99_pca{d}" for d in A_DIMS]
    rank_map = {"original": 1024, "time99": 1024, **{f"time99_pca{d}": d for d in A_DIMS}}
    ci_indices = set(range(len(arms)))

    summary_file = out_dir / "summary.csv"
    if not summary_file.exists():
        all_rows = []
        shard_sz = 4096
        for domain in DOMAINS:
            rows = load_manifest(domain)
            merged_path = out_dir / f"{domain}_scores.npz"
            parts_dir = out_dir / f"{domain}_parts"
            failures_file = out_dir / f"{domain}_decode_failures.json"

            if not merged_path.exists():
                update_status("stage1_eval", domain=domain, n_listed=len(rows))
                parts_dir.mkdir(parents=True, exist_ok=True)
                all_failures = []
                for start in range(0, len(rows), shard_sz):
                    part_rows = rows[start : start + shard_sz]
                    pfile = parts_dir / f"{start:06d}.npz"
                    if pfile.exists():
                        with np.load(pfile, allow_pickle=False) as d:
                            if int(d["n_listed"].item()) == len(part_rows):
                                continue
                    local_ids, local_lbls, local_splits, local_scores = [], [], [], []
                    for wave, good_ix, bad in iter_batches(part_rows, batch_size=32, num_workers=4):
                        for b_ix, err in bad:
                            r_bad = part_rows[b_ix]
                            all_failures.append({"id": r_bad["id"], "label": r_bad["label"], "path": r_bad["path"], "reason": err})
                        if wave is None:
                            continue
                        wave = wave.cuda(non_blocking=True)
                        x = extract_sls_fusion(model, panel, wave)
                        assert x.shape[1:] == (201, 1024)
                        z = (x - mu) @ q
                        short_x = down @ x
                        short_z = down @ z
                        margins = []
                        # 0: original (201, 1024)
                        lg = panel.head(x)
                        margins.append((lg[:, 0] - lg[:, 1]).cpu().numpy())
                        # 1: time99 (99 -> 201, 1024)
                        lg = panel.head(short_x[:, nearest])
                        margins.append((lg[:, 0] - lg[:, 1]).cpu().numpy())
                        # 2..9: time99_pca{d}
                        for d_idx, dim in enumerate(A_DIMS):
                            restored = short_z[..., :dim] @ q[:, :dim].T + mu
                            lg = panel.head(restored[:, nearest])
                            margins.append((lg[:, 0] - lg[:, 1]).cpu().numpy())
                        sc = np.stack(margins, axis=1).astype(np.float32)
                        assert np.isfinite(sc).all()
                        local_scores.append(sc)
                        for b_ix in good_ix:
                            r_ok = part_rows[b_ix]
                            local_ids.append(r_ok["id"])
                            local_lbls.append(int(r_ok["label"]))
                            local_splits.append(r_ok.get("split", "eval"))
                    sc_cat = np.concatenate(local_scores, axis=0) if local_scores else np.zeros((0, len(arms)), dtype=np.float32)
                    save_npz(
                        pfile,
                        ids=np.array(local_ids),
                        labels=np.array(local_lbls, dtype=np.int64),
                        splits=np.array(local_splits),
                        scores=sc_cat,
                        n_listed=len(part_rows),
                    )
                    print(f"[Stage1 {domain}] {min(start + shard_sz, len(rows))}/{len(rows)}", flush=True)

                if all_failures:
                    write_json(failures_file, all_failures)

                # Merge shards cleanly
                m_ids, m_lbls, m_splits, m_scores = [], [], [], []
                for start in range(0, len(rows), shard_sz):
                    pfile = parts_dir / f"{start:06d}.npz"
                    with np.load(pfile, allow_pickle=False) as d:
                        m_ids.append(d["ids"])
                        m_lbls.append(d["labels"])
                        m_splits.append(d["splits"])
                        m_scores.append(d["scores"])
                ids_all = np.concatenate(m_ids)
                lbls_all = np.concatenate(m_lbls)
                splits_all = np.concatenate(m_splits)
                scores_all = np.concatenate(m_scores, axis=0)
                assert len(ids_all) == len(set(ids_all.tolist()))
                assert np.isfinite(scores_all).all()
                save_npz(
                    merged_path,
                    ids=ids_all,
                    labels=lbls_all,
                    splits=splits_all,
                    arms=np.array(arms),
                    scores=scores_all,
                    teacher_sha=teacher_sha,
                )
                # Remove temporary shard files once merged archive is verified
                for pfile in parts_dir.glob("*.npz"):
                    pfile.unlink()
                try:
                    parts_dir.rmdir()
                except OSError:
                    pass

            with np.load(merged_path, allow_pickle=False) as d:
                ids_all = d["ids"]
                lbls_all = d["labels"]
                splits_all = d["splits"]
                scores_all = d["scores"]

            if domain == "FMFCC_A_full":
                s0 = scores_all[:, 0]
                m_bon = float(s0[lbls_all == 0].mean())
                m_spf = float(s0[lbls_all == 1].mean())
                e_chk = eer(lbls_all, s0)
                print(
                    f"[FMFCC Polarity Sanity] native mean(bonafide_0)={m_bon:.4f}, mean(spoof_1)={m_spf:.4f}, EER={e_chk:.2f}%",
                    flush=True,
                )
                assert m_spf > m_bon and e_chk < 50.0, f"Unexpected FMFCC polarity: bon={m_bon}, spf={m_spf}, eer={e_chk}"

            dom_rows = summarize_domain_arms(
                model_name="xlsr_sls_fusion",
                domain=domain,
                ids=ids_all,
                labels=lbls_all,
                arms=arms,
                scores_mat=scores_all,
                split_tags=splits_all,
                eig=eig,
                rank_map=rank_map,
                base_col_for_ci=1,  # time99 reference
                ci_arm_indices=ci_indices,
            )
            all_rows.extend(dom_rows)
            write_csv(out_dir / f"{domain}_summary.csv", dom_rows)

        write_csv(summary_file, all_rows)
        write_json(out_dir / "summary.json", all_rows)

    print("[Stage1] Complete.", flush=True)
    return model, panel


# ---------------------------------------------------------------------------
# Stage 2: Track B (Early CNN LayerNorm Depth Control across all 5 Datasets)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_stage2_early_cnn(model, panel) -> None:
    out_dir = RUN_DIR / "stage2_early_cnn"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = out_dir / "summary.csv"
    if summary_file.exists():
        print("[Stage2] Already complete; skipping.", flush=True)
        return

    pca_path = CNN_PRIOR_DIR / "pca256.npz"
    with np.load(pca_path, allow_pickle=False) as a:
        mu = torch.from_numpy(a["mean"]).cuda()
        u = torch.from_numpy(a["axes"]).cuda()
        eig = a["eigenvalues"].astype(np.float64)

    ssl = model.ssl_model.model
    q, up = time_maps()

    def front(wave: torch.Tensor) -> torch.Tensor:
        val = ssl.layer_norm(ssl.feature_extractor(wave).transpose(1, 2))
        assert val.shape == (len(wave), 201, 512)
        return val

    def backend(z: torch.Tensor) -> torch.Tensor:
        x = ssl.dropout_input(ssl.post_extract_proj(z))
        _, layers = ssl.encoder(x, padding_mask=None, layer=None)
        assert len(layers) == 24
        pooled, hidden = panel.get_atten_features(layers)
        fused = (hidden * model.sig(model.fc0(pooled)).unsqueeze(-1)).sum(1)
        return panel.head(fused)

    # Synthetic parity smoke test
    noise = torch.randn(2, 64600, device="cuda")
    torch.testing.assert_close(model.logsoftmax(backend(front(noise))), model(noise), atol=1e-5, rtol=1e-5)

    arms = ["native"] + CNN_ARMS
    all_rows = []
    shard_sz = 2048

    # 2.1 Reuse full ITW scores from teacher_cnn_bottleneck_20261204
    itw_prior = CNN_PRIOR_DIR / "itw" / "scores.npz"
    itw_rows = load_manifest("ITW_full")
    with np.load(itw_prior, allow_pickle=False) as a:
        assert np.array_equal(a["ids"], np.array([r["id"] for r in itw_rows]))
        assert np.array_equal(a["labels"], np.array([int(r["label"]) for r in itw_rows], dtype=np.int64))
        assert list(a["arms"]) == arms
        itw_scores = a["scores"].astype(np.float64)
        itw_mse = a["cnn_mse"]
        itw_cos = a["cnn_cosine"]
    itw_dom_rows = summarize_domain_arms(
        model_name="xlsr_sls_early_cnn",
        domain="ITW_full",
        ids=np.array([r["id"] for r in itw_rows]),
        labels=np.array([int(r["label"]) for r in itw_rows], dtype=np.int64),
        arms=arms,
        scores_mat=itw_scores,
        base_col_for_ci=0,
        ci_arm_indices={1, 2, 3},
        extra_cols_fn=lambda sub, mask, j, arm: {
            "cnn_mse": 0.0 if j == 0 else float(itw_mse[mask, j - 1].mean()),
            "cnn_cosine": 1.0 if j == 0 else float(itw_cos[mask, j - 1].mean()),
        },
    )
    all_rows.extend(itw_dom_rows)
    write_csv(out_dir / "ITW_full_summary.csv", itw_dom_rows)
    print("[Stage2] Reused verified ITW_full (31,779) early-CNN scores.", flush=True)

    # 2.2 Run remaining 4 full datasets reusing Stage 1 native logits/scores
    for domain in ["FMFCC_A_full", "LA19_eval", "LA21_eval", "DF21_eval"]:
        merged_path = out_dir / f"{domain}_scores.npz"
        parts_dir = out_dir / f"{domain}_parts"

        # Reuse native scores and scorable IDs directly from Stage 1
        with np.load(RUN_DIR / "stage1_a1_sls" / f"{domain}_scores.npz", allow_pickle=False) as s1:
            s1_ids = s1["ids"]
            s1_lbls = s1["labels"]
            s1_splits = s1["splits"]
            native_scores = s1["scores"][:, 0]

        manifest_map = {r["id"]: r for r in load_manifest(domain)}
        rows = [manifest_map[uid] for uid in s1_ids.tolist()]

        if not merged_path.exists():
            update_status("stage2_eval", domain=domain, n=len(rows))
            parts_dir.mkdir(parents=True, exist_ok=True)
            for start in range(0, len(rows), shard_sz):
                part_rows = rows[start : start + shard_sz]
                pfile = parts_dir / f"{start:06d}.npz"
                if pfile.exists():
                    with np.load(pfile, allow_pickle=False) as d:
                        if np.array_equal(d["ids"], np.array([r["id"] for r in part_rows])):
                            continue
                sc_list, mse_list, cos_list = [], [], []
                for wave, good_ix, bad in iter_batches(part_rows, batch_size=16, num_workers=4):
                    assert not bad, f"Unexpected decode error on already-scorable IDs: {bad}"
                    wave = wave.cuda(non_blocking=True)
                    h = front(wave)
                    short = q @ h
                    proj = (h - mu) @ u
                    short_proj = (short - mu) @ u
                    variants = [
                        short[:, up],
                        proj @ u.T + mu,
                        (short_proj @ u.T + mu)[:, up],
                    ]
                    arm_scores, arm_mse, arm_cos = [], [], []
                    for v in variants:
                        lg = backend(v)
                        arm_scores.append((lg[:, 0] - lg[:, 1]).cpu().numpy())
                        diff_sq = (v - h).square().mean((1, 2))
                        cos_v = torch.nn.functional.cosine_similarity(v, h, dim=-1).mean(1)
                        arm_mse.append(diff_sq.cpu().numpy())
                        arm_cos.append(cos_v.cpu().numpy())
                    sc_list.append(np.stack(arm_scores, axis=1).astype(np.float32))
                    mse_list.append(np.stack(arm_mse, axis=1).astype(np.float32))
                    cos_list.append(np.stack(arm_cos, axis=1).astype(np.float32))
                save_npz(
                    pfile,
                    ids=np.array([r["id"] for r in part_rows]),
                    scores=np.concatenate(sc_list, axis=0),
                    cnn_mse=np.concatenate(mse_list, axis=0),
                    cnn_cosine=np.concatenate(cos_list, axis=0),
                )
                print(f"[Stage2 {domain}] {min(start + shard_sz, len(rows))}/{len(rows)}", flush=True)

            c_ids, c_sc, c_mse, c_cos = [], [], [], []
            for start in range(0, len(rows), shard_sz):
                with np.load(parts_dir / f"{start:06d}.npz", allow_pickle=False) as d:
                    c_ids.append(d["ids"])
                    c_sc.append(d["scores"])
                    c_mse.append(d["cnn_mse"])
                    c_cos.append(d["cnn_cosine"])
            ids_cat = np.concatenate(c_ids)
            assert np.array_equal(ids_cat, s1_ids)
            full_scores = np.column_stack((native_scores, np.concatenate(c_sc, axis=0))).astype(np.float64)
            full_mse = np.concatenate(c_mse, axis=0)
            full_cos = np.concatenate(c_cos, axis=0)
            save_npz(
                merged_path,
                ids=s1_ids,
                labels=s1_lbls,
                splits=s1_splits,
                arms=np.array(arms),
                scores=full_scores,
                cnn_mse=full_mse,
                cnn_cosine=full_cos,
            )
            for pfile in parts_dir.glob("*.npz"):
                pfile.unlink()
            try:
                parts_dir.rmdir()
            except OSError:
                pass

        with np.load(merged_path, allow_pickle=False) as d:
            d_ids = d["ids"]
            d_lbls = d["labels"]
            d_splits = d["splits"]
            d_scores = d["scores"]
            d_mse = d["cnn_mse"]
            d_cos = d["cnn_cosine"]

        dom_rows = summarize_domain_arms(
            model_name="xlsr_sls_early_cnn",
            domain=domain,
            ids=d_ids,
            labels=d_lbls,
            arms=arms,
            scores_mat=d_scores,
            split_tags=d_splits,
            base_col_for_ci=0,
            ci_arm_indices={1, 2, 3},
            extra_cols_fn=lambda sub, mask, j, arm: {
                "cnn_mse": 0.0 if j == 0 else float(d_mse[mask, j - 1].mean()),
                "cnn_cosine": 1.0 if j == 0 else float(d_cos[mask, j - 1].mean()),
            },
        )
        all_rows.extend(dom_rows)
        write_csv(out_dir / f"{domain}_summary.csv", dom_rows)

    write_csv(summary_file, all_rows)
    write_json(out_dir / "summary.json", all_rows)
    print("[Stage2] Complete.", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Track C (11 Cross-Teacher Models across 5 Full Datasets, Full 25,380 Fit)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_stage3_cross_teachers() -> None:
    out_root = RUN_DIR / "stage3_a3_cross"
    out_root.mkdir(parents=True, exist_ok=True)
    master_rows = []
    train_rows = load_manifest("LA19_train_full")

    # Reusable scorable ID lists per domain (synced with Stage 1 so 3 DF21 corrupt files are excluded identically)
    domain_rows_cache = {}
    for domain in DOMAINS:
        with np.load(RUN_DIR / "stage1_a1_sls" / f"{domain}_scores.npz", allow_pickle=False) as s1:
            s1_ids = s1["ids"].tolist()
            s1_splits = s1["splits"].tolist()
        m_map = {r["id"]: r for r in load_manifest(domain)}
        rows_dom = []
        for uid, sp in zip(s1_ids, s1_splits):
            r = dict(m_map[uid])
            r["split"] = sp
            rows_dom.append(r)
        domain_rows_cache[domain] = rows_dom

    for model_idx, name in enumerate(CROSS_TEACHERS, 1):
        m_dir = out_root / name
        m_dir.mkdir(parents=True, exist_ok=True)
        m_summary_csv = m_dir / "summary.csv"
        m_summary_json = m_dir / "summary.json"

        if m_summary_json.exists() and m_summary_csv.exists():
            print(f"[Stage3 {model_idx}/{len(CROSS_TEACHERS)} {name}] Already finished; loading summary.", flush=True)
            master_rows.extend(json.loads(m_summary_json.read_text(encoding="utf-8")))
            continue

        update_status("stage3_load_model", model=name, model_idx=model_idx, total_models=len(CROSS_TEACHERS))
        features, head, pos, meta = msp.streams(name)
        sha_ckpt = meta["checkpoint_sha256"]
        bs = 64 if name == "aasist_raw" else (24 if name.startswith("aasist_") else 32)

        # 3.1 Fit full 25,380 LA19 PCA basis
        basis_file = m_dir / "basis_full25380.npz"
        if not basis_file.exists():
            update_status("stage3_fit_pca", model=name, n_train=len(train_rows))
            total = None
            cross = None
            n_vecs = 0
            done_utts = 0
            for i_b, (wave, good_ix, bad) in enumerate(iter_batches(train_rows, batch_size=bs, num_workers=4)):
                assert not bad, f"Unexpected failure in LA19_train_full: {bad}"
                h, _ = features(wave.cuda(non_blocking=True), verify=(i_b == 0))
                x = h.flatten(0, 1)
                if total is None:
                    dim_w = x.shape[-1]
                    total = torch.zeros(dim_w, device="cuda", dtype=torch.float64)
                    cross = torch.zeros((dim_w, dim_w), device="cuda", dtype=torch.float64)
                total += x.sum(0, dtype=torch.float64)
                cross += (x.T @ x).double()
                n_vecs += int(x.shape[0])
                done_utts += len(good_ix)
                if done_utts % 4096 < bs or done_utts == len(train_rows):
                    print(f"[Stage3 Fit {name}] {done_utts}/{len(train_rows)} utts", flush=True)
            mu_np = (total / n_vecs).cpu().numpy()
            cov = (cross / n_vecs).cpu().numpy() - np.outer(mu_np, mu_np)
            eig, vec = np.linalg.eigh((cov + cov.T) / 2.0)
            eig = eig[::-1].copy().clip(min=0.0)
            vec = vec[:, ::-1].copy()
            signs = np.sign(vec[np.abs(vec).argmax(0), np.arange(vec.shape[1])])
            signs[signs == 0] = 1.0
            vec *= signs[None]
            k_save = min(256, vec.shape[1])
            save_npz(
                basis_file,
                mean=mu_np.astype(np.float32),
                q=vec[:, :k_save].astype(np.float32),
                eig=eig,
                sha=sha_ckpt,
                fit_utts=len(train_rows),
                fit_vecs=n_vecs,
            )

        with np.load(basis_file, allow_pickle=False) as d:
            assert d["sha"].item() == sha_ckpt
            mu = torch.tensor(d["mean"], dtype=torch.float32, device="cuda")
            q = torch.tensor(d["q"], dtype=torch.float32, device="cuda")
            eig = d["eig"].astype(np.float64)
        (m_dir / "model.json").write_text(json.dumps(meta, default=str, ensure_ascii=False, indent=2), encoding="utf-8")

        width = len(eig)
        dims = [d for d in A_DIMS if d < width]
        arms = ["original"] + [f"pca{d}" for d in dims]
        rank_map = {"original": width, **{f"pca{d}": d for d in dims}}
        ci_indices = {j for j, a in enumerate(arms) if a in ("pca8", "pca64")}

        model_rows = []
        shard_sz = 4096
        for domain in DOMAINS:
            rows = domain_rows_cache[domain]
            merged_path = m_dir / f"{domain}_scores.npz"
            parts_dir = m_dir / f"{domain}_parts"

            if not merged_path.exists():
                update_status("stage3_eval", model=name, domain=domain, n=len(rows))
                parts_dir.mkdir(parents=True, exist_ok=True)
                for start in range(0, len(rows), shard_sz):
                    part_rows = rows[start : start + shard_sz]
                    pfile = parts_dir / f"{start:06d}.npz"
                    if pfile.exists():
                        with np.load(pfile, allow_pickle=False) as d:
                            if np.array_equal(d["ids"], np.array([r["id"] for r in part_rows])):
                                continue
                    local_scores = []
                    for b_i, (wave, good_ix, bad) in enumerate(iter_batches(part_rows, batch_size=bs, num_workers=4)):
                        assert not bad, f"Unexpected decode error in {name}/{domain}: {bad}"
                        h, logits = features(wave.cuda(non_blocking=True), verify=(b_i == 0 and start == 0))
                        if name == "whisper_base":
                            h = h.mean(dim=1, keepdim=True)
                        z = (h - mu) @ q
                        values = [logits]
                        for k in dims:
                            values.append(head(z[..., :k] @ q[:, :k].T + mu))
                        both = torch.stack(values, dim=1).double()
                        sc = (both[..., pos] - both[..., 1 - pos]).cpu().numpy().astype(np.float32)
                        assert np.isfinite(sc).all()
                        local_scores.append(sc)
                    save_npz(
                        pfile,
                        ids=np.array([r["id"] for r in part_rows]),
                        scores=np.concatenate(local_scores, axis=0),
                    )
                    print(f"[Stage3 {name} {domain}] {min(start + shard_sz, len(rows))}/{len(rows)}", flush=True)

                c_ids, c_sc = [], []
                for start in range(0, len(rows), shard_sz):
                    with np.load(parts_dir / f"{start:06d}.npz", allow_pickle=False) as d:
                        c_ids.append(d["ids"])
                        c_sc.append(d["scores"])
                ids_all = np.concatenate(c_ids)
                assert ids_all.tolist() == [r["id"] for r in rows]
                lbls_all = np.array([int(r["label"]) for r in rows], dtype=np.int64)
                splits_all = np.array([r.get("split", "eval") for r in rows])
                scores_all = np.concatenate(c_sc, axis=0)
                save_npz(
                    merged_path,
                    ids=ids_all,
                    labels=lbls_all,
                    splits=splits_all,
                    arms=np.array(arms),
                    scores=scores_all,
                    sha=sha_ckpt,
                )
                for pfile in parts_dir.glob("*.npz"):
                    pfile.unlink()
                try:
                    parts_dir.rmdir()
                except OSError:
                    pass

            with np.load(merged_path, allow_pickle=False) as d:
                ids_all = d["ids"]
                lbls_all = d["labels"]
                splits_all = d["splits"]
                scores_all = d["scores"]

            dom_rows = summarize_domain_arms(
                model_name=name,
                domain=domain,
                ids=ids_all,
                labels=lbls_all,
                arms=arms,
                scores_mat=scores_all,
                split_tags=splits_all,
                eig=eig,
                rank_map=rank_map,
                base_col_for_ci=0,
                ci_arm_indices=ci_indices,
            )
            model_rows.extend(dom_rows)

        write_csv(m_summary_csv, model_rows)
        write_json(m_dir / "summary.json", model_rows)
        master_rows.extend(model_rows)
        write_csv(out_root / "all_models_summary.csv", master_rows)

        del features, head, mu, q
        gc.collect()
        torch.cuda.empty_cache()

    write_json(out_root / "all_models_summary.json", master_rows)
    print("[Stage3] All cross-teacher models complete.", flush=True)


def main() -> None:
    set_repro()
    gpu_idx = int(os.environ["CUDA_VISIBLE_DEVICES"])
    with gpu_lease(gpu_idx) as lease:
        update_status("acquired_gpu", lease=lease)
        model, panel = run_stage1_a1()
        run_stage2_early_cnn(model, panel)
        del model, panel
        gc.collect()
        torch.cuda.empty_cache()
        run_stage3_cross_teachers()
        write_json(
            RUN_DIR / "experiment_complete.json",
            {
                "status": "complete",
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "gpu": gpu_idx,
                "seed": 1234,
                "datasets": DOMAINS,
            },
        )
        update_status("complete")


if __name__ == "__main__":
    main()
