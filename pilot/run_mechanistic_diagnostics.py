#!/usr/bin/env python3
"""
Mechanistic frozen-representation diagnostics across all 5 full evaluation corpora
(and FMFCC_A_eval20k view):
  1. Per-PC discriminability vs. variance rank (j=1..256): Fisher discriminant ratio
     and symmetric single-PC ROC-AUC on utterance-mean 99-pos SLS-fusion projections.
  2. Target subspace variance coverage & principal angles vs. LA19-fitted top-k PCs
     (k in {1, 4, 8, 16, 32, 64, 128, 256}) at 99-pos frame and utterance-mean levels.
  3. Layer-by-layer error propagation of Early CNN PCA256 (0.45% dropped variance) across
     all 27 frozen checkpoints: CNN_LN, PostProj, Transformer L01..L24, SLS_Fusion.

Zero retraining, zero subset sampling; full scorable ID parity against Stage 1 & Stage 2.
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

import argparse
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

ROOT = Path("/root/autodl-tmp/ssl_teacher_switch_20261127")
RUN_DIR = ROOT / "runs" / "asoc_full_pilot_20261211"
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
for p in (FAIRSEQ_DIR, SLS_REPO, SCRIPTS_DIR, TOOLS_DIR, FALG_DIR, RUN_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sls_layer_panel import Panel, eer  # noqa: E402
from sls_panel_fairseq312 import load_teacher  # noqa: E402
from run_full_pilot import (  # noqa: E402
    A_DIMS,
    CNN_PRIOR_DIR,
    SLS_WEIGHT,
    iter_batches,
    load_manifest,
    save_npz,
    set_repro,
    time_maps,
    write_csv,
    write_json,
)

OUT_DIR = RUN_DIR / "mechanistic_diagnostics_20261212"
LAYER_NAMES = ["CNN_LN", "PostProj"] + [f"L{i:02d}" for i in range(1, 25)] + ["SLS_Fusion"]


def compute_pc_discriminability(domain: str, y: np.ndarray, proj_utt: np.ndarray, eig_sls: np.ndarray) -> list[dict]:
    """
    Compute per-PC bona fide vs. spoof Fisher discriminant ratio and symmetric ROC-AUC
    (max(AUC, 1-AUC)) across all 256 LA19-fitted PCs.
    """
    bon_mask = y == 0
    spf_mask = y == 1
    n0 = int(bon_mask.sum())
    n1 = int(spf_mask.sum())
    assert n0 > 0 and n1 > 0

    x0 = proj_utt[bon_mask]
    x1 = proj_utt[spf_mask]
    mu0 = x0.mean(axis=0, dtype=np.float64)
    mu1 = x1.mean(axis=0, dtype=np.float64)
    var0 = x0.var(axis=0, dtype=np.float64)
    var1 = x1.var(axis=0, dtype=np.float64)

    fisher = ((mu1 - mu0) ** 2) / (var0 + var1 + 1e-12)
    d_prime = np.abs(mu1 - mu0) / np.sqrt(0.5 * (var0 + var1) + 1e-12)

    eig_tot = float(eig_sls.sum())
    rows: list[dict] = []
    denom = float(n0) * float(n1)
    n1_term = float(n1) * float(n1 + 1) / 2.0

    for j in range(proj_utt.shape[1]):
        col = proj_utt[:, j]
        ranks = rankdata(col, method="average")
        sum_r1 = float(ranks[spf_mask].sum())
        auc_raw = (sum_r1 - n1_term) / denom
        auc_sym = max(auc_raw, 1.0 - auc_raw)
        rows.append(
            {
                "domain": domain,
                "n": int(len(y)),
                "n_bonafide": n0,
                "n_spoof": n1,
                "pc_rank": j + 1,
                "src_eig_val": float(eig_sls[j]),
                "src_var_pct": float(100.0 * eig_sls[j] / eig_tot),
                "src_cum_var_pct": float(100.0 * eig_sls[: j + 1].sum() / eig_tot),
                "fisher_ratio": float(fisher[j]),
                "d_prime": float(d_prime[j]),
                "auc_raw": float(auc_raw),
                "auc_sym": float(auc_sym),
                "bon_mean": float(mu0[j]),
                "spf_mean": float(mu1[j]),
                "bon_std": float(np.sqrt(var0[j])),
                "spf_std": float(np.sqrt(var1[j])),
            }
        )
    return rows


def compute_subspace_coverage(
    domain: str,
    level: str,
    n_obs: int,
    sum_x: np.ndarray,
    cross_x: np.ndarray,
    mu_src: np.ndarray,
    q_src: np.ndarray,
    eig_src: np.ndarray,
) -> list[dict]:
    """
    Compute centered target variance captured by LA19 top-k PCs, target-oracle top-k variance,
    uncentered MSE explained (including mean-shift component), projection overlap, and principal angles.
    """
    mu_dom = sum_x / float(n_obs)
    cov = cross_x / float(n_obs) - np.outer(mu_dom, mu_dom)
    cov = 0.5 * (cov + cov.T)
    eig_dom, u_dom = np.linalg.eigh(cov)
    eig_dom = np.clip(eig_dom[::-1].copy(), a_min=0.0, a_max=None)
    u_dom = u_dom[:, ::-1].copy()

    total_centered_var = float(eig_dom.sum())
    delta_mu = mu_dom - mu_src
    delta_mu_sq = float(np.dot(delta_mu, delta_mu))
    total_uncentered_ms = total_centered_var + delta_mu_sq

    # Variance of target domain along each of the 256 LA19 eigenvectors
    q256 = q_src[:, :256].astype(np.float64)
    cq = cov @ q256
    per_pc_target_var = np.sum(q256 * cq, axis=0)
    proj_delta_mu = q256.T @ delta_mu
    eig_src_tot = float(eig_src.sum())

    rows: list[dict] = []
    for k in A_DIMS:
        cap_centered = float(per_pc_target_var[:k].sum())
        oracle_centered = float(eig_dom[:k].sum())
        cap_mean_sq = float(np.sum(proj_delta_mu[:k] ** 2))
        cap_uncentered_ms = cap_centered + cap_mean_sq

        m = q256[:, :k].T @ u_dom[:, :k].astype(np.float64)
        svals = np.linalg.svd(m, compute_uv=False)
        svals_clamped = np.clip(svals, 0.0, 1.0)
        angles_deg = np.degrees(np.arccos(svals_clamped))
        grassmann_overlap = float(np.sum(svals_clamped ** 2) / float(k))

        rows.append(
            {
                "domain": domain,
                "level": level,
                "n_obs": int(n_obs),
                "rank_k": int(k),
                "src_var_pct": float(100.0 * eig_src[:k].sum() / eig_src_tot),
                "target_var_captured_pct": float(100.0 * cap_centered / (total_centered_var + 1e-12)),
                "target_oracle_var_pct": float(100.0 * oracle_centered / (total_centered_var + 1e-12)),
                "coverage_vs_oracle_pct": float(100.0 * cap_centered / (oracle_centered + 1e-12)),
                "target_uncentered_captured_pct": float(100.0 * cap_uncentered_ms / (total_uncentered_ms + 1e-12)),
                "mean_shift_norm_sq": delta_mu_sq,
                "mean_shift_in_topk_pct": float(100.0 * cap_mean_sq / (delta_mu_sq + 1e-12)),
                "subspace_overlap": grassmann_overlap,
                "mean_principal_angle_deg": float(angles_deg.mean()),
                "median_principal_angle_deg": float(np.median(angles_deg)),
                "min_principal_angle_deg": float(angles_deg.min()),
                "max_principal_angle_deg": float(angles_deg.max()),
            }
        )
    return rows


def summarize_layer_drift(
    domain: str,
    y: np.ndarray,
    layer_cos: np.ndarray,
    layer_rel_l2: np.ndarray,
) -> list[dict]:
    """Summarize per-layer cosine similarity & relative L2 error across all / bona fide / spoof."""
    rows: list[dict] = []
    subsets = [
        ("all", np.ones(len(y), dtype=bool)),
        ("bonafide", y == 0),
        ("spoof", y == 1),
    ]
    for grp_name, mask in subsets:
        n_grp = int(mask.sum())
        if n_grp == 0:
            continue
        c_sub = layer_cos[mask]
        e_sub = layer_rel_l2[mask]
        for l_idx, l_name in enumerate(LAYER_NAMES):
            c_col = c_sub[:, l_idx].astype(np.float64)
            e_col = e_sub[:, l_idx].astype(np.float64)
            rows.append(
                {
                    "domain": domain,
                    "group": grp_name,
                    "n": n_grp,
                    "layer_idx": l_idx,
                    "layer_name": l_name,
                    "cos_mean": float(c_col.mean()),
                    "cos_std": float(c_col.std()),
                    "cos_median": float(np.median(c_col)),
                    "cos_p10": float(np.percentile(c_col, 10)),
                    "cos_p90": float(np.percentile(c_col, 90)),
                    "rel_l2_mean": float(e_col.mean()),
                    "rel_l2_std": float(e_col.std()),
                    "rel_l2_median": float(np.median(e_col)),
                    "rel_l2_p10": float(np.percentile(e_col, 10)),
                    "rel_l2_p90": float(np.percentile(e_col, 90)),
                }
            )
    return rows


@torch.inference_mode()
def run_domain(
    domain: str,
    model,
    panel,
    down: torch.Tensor,
    mu_sls: torch.Tensor,
    q_sls: torch.Tensor,
    eig_sls: np.ndarray,
    mu_cnn: torch.Tensor,
    u_cnn: torch.Tensor,
    batch_size: int,
    shard_sz: int,
) -> dict:
    dom_dir = OUT_DIR / domain
    dom_dir.mkdir(parents=True, exist_ok=True)
    done_json = dom_dir / "domain_done.json"
    if done_json.exists():
        print(f"[{domain}] Already finished; skipping.", flush=True)
        return json.loads(done_json.read_text(encoding="utf-8"))

    # Load exact verified scorable IDs and reference logits from Stage 1 (and Stage 2 for assertion)
    with np.load(RUN_DIR / "stage1_a1_sls" / f"{domain}_scores.npz", allow_pickle=False) as s1:
        s1_ids = s1["ids"]
        s1_lbls = s1["labels"]
        s1_splits = s1["splits"]
        s1_nat_scores = s1["scores"][:, 0].astype(np.float64)

    s2_path = (
        (CNN_PRIOR_DIR / "itw" / "scores.npz")
        if domain == "ITW_full"
        else (RUN_DIR / "stage2_early_cnn" / f"{domain}_scores.npz")
    )
    with np.load(s2_path, allow_pickle=False) as s2:
        assert np.array_equal(s2["ids"], s1_ids)
        c256_col = list(s2["arms"]).index("channel256")
        s2_c256_scores = s2["scores"][:, c256_col].astype(np.float64)

    manifest_map = {r["id"]: r for r in load_manifest(domain)}
    rows = [manifest_map[uid] for uid in s1_ids.tolist()]

    ssl = model.ssl_model.model

    def forward_nat_and_c256(wave: torch.Tensor):
        h_nat = ssl.layer_norm(ssl.feature_extractor(wave).transpose(1, 2))
        h_c256 = ((h_nat - mu_cnn) @ u_cnn) @ u_cnn.T + mu_cnn

        def run_backend(h_in: torch.Tensor):
            x_proj = ssl.dropout_input(ssl.post_extract_proj(h_in))
            _, layers = ssl.encoder(x_proj, padding_mask=None, layer=None)
            pooled, hidden = panel.get_atten_features(layers)
            fused = (hidden * model.sig(model.fc0(pooled)).unsqueeze(-1)).sum(1)
            logits = panel.head(fused)
            return x_proj, hidden, fused, logits

        x_nat, hid_nat, fus_nat, lg_nat = run_backend(h_nat)
        x_c256, hid_c256, fus_c256, lg_c256 = run_backend(h_c256)
        return h_nat, h_c256, x_nat, x_c256, hid_nat, hid_c256, fus_nat, fus_c256, lg_nat, lg_c256

    parts_dir = dom_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    for start in range(0, len(rows), shard_sz):
        part_rows = rows[start : start + shard_sz]
        pfile = parts_dir / f"{start:06d}.npz"
        expected_ids = np.array([r["id"] for r in part_rows])
        if pfile.exists():
            with np.load(pfile, allow_pickle=False) as d:
                if np.array_equal(d["ids"], expected_ids):
                    continue

        p_scores, p_proj256, p_cos, p_rel = [], [], [], []
        n_frames99 = 0
        n_utt = 0
        sum_f99 = torch.zeros(1024, dtype=torch.float64, device="cuda")
        cross_f99 = torch.zeros((1024, 1024), dtype=torch.float64, device="cuda")
        sum_utt = torch.zeros(1024, dtype=torch.float64, device="cuda")
        cross_utt = torch.zeros((1024, 1024), dtype=torch.float64, device="cuda")

        # Separate accumulator if domain == FMFCC_A_full so eval20k covariance is also exact
        eval20_mask_part = np.array([r.get("split", "eval") == "eval" for r in part_rows], dtype=bool)
        n_frames99_ev = 0
        n_utt_ev = 0
        sum_f99_ev = torch.zeros(1024, dtype=torch.float64, device="cuda")
        cross_f99_ev = torch.zeros((1024, 1024), dtype=torch.float64, device="cuda")
        sum_utt_ev = torch.zeros(1024, dtype=torch.float64, device="cuda")
        cross_utt_ev = torch.zeros((1024, 1024), dtype=torch.float64, device="cuda")

        for wave, good_ix, bad in iter_batches(part_rows, batch_size=batch_size, num_workers=4):
            assert not bad, f"Unexpected decode error in scorable domain {domain}: {bad}"
            wave = wave.cuda(non_blocking=True)
            h_nat, h_c256, x_nat, x_c256, hid_nat, hid_c256, fus_nat, fus_c256, lg_nat, lg_c256 = forward_nat_and_c256(wave)

            # 1) Reference logits check
            sc_nat = (lg_nat[:, 0] - lg_nat[:, 1]).cpu().numpy()
            sc_c256 = (lg_c256[:, 0] - lg_c256[:, 1]).cpu().numpy()
            p_scores.append(np.stack([sc_nat, sc_c256], axis=1).astype(np.float32))

            # 2) Analysis 1 & 2 from natural 99-pos SLS fusion
            short_x = down @ fus_nat  # (B, 99, 1024)
            utt_mean = short_x.mean(dim=1)  # (B, 1024)
            utt_proj = (utt_mean - mu_sls) @ q_sls  # (B, 256)
            p_proj256.append(utt_proj.cpu().numpy().astype(np.float32))

            xf = short_x.reshape(-1, 1024)
            sum_f99 += xf.sum(0, dtype=torch.float64)
            cross_f99 += (xf.T @ xf).double()
            n_frames99 += int(xf.shape[0])

            sum_utt += utt_mean.sum(0, dtype=torch.float64)
            cross_utt += (utt_mean.T @ utt_mean).double()
            n_utt += int(utt_mean.shape[0])

            if domain == "FMFCC_A_full":
                ev_idx = [k for k, ix in enumerate(good_ix) if eval20_mask_part[ix]]
                if ev_idx:
                    ev_t = torch.tensor(ev_idx, dtype=torch.long, device="cuda")
                    sx_ev = short_x.index_select(0, ev_t)
                    um_ev = utt_mean.index_select(0, ev_t)
                    xf_ev = sx_ev.reshape(-1, 1024)
                    sum_f99_ev += xf_ev.sum(0, dtype=torch.float64)
                    cross_f99_ev += (xf_ev.T @ xf_ev).double()
                    n_frames99_ev += int(xf_ev.shape[0])
                    sum_utt_ev += um_ev.sum(0, dtype=torch.float64)
                    cross_utt_ev += (um_ev.T @ um_ev).double()
                    n_utt_ev += int(um_ev.shape[0])

            # 3) Analysis 3 across 27 layers
            # hid_nat: (B, 24, 201, 1024)
            b_cos = []
            b_rel = []

            def layer_metrics(nat_t: torch.Tensor, cmp_t: torch.Tensor):
                # nat_t, cmp_t: (B, 201, D)
                cos_val = F.cosine_similarity(cmp_t, nat_t, dim=-1).mean(dim=1)
                diff_norm = (cmp_t - nat_t).flatten(1).norm(p=2, dim=1)
                nat_norm = nat_t.flatten(1).norm(p=2, dim=1) + 1e-12
                return cos_val, diff_norm / nat_norm

            c0, r0 = layer_metrics(h_nat, h_c256)
            b_cos.append(c0)
            b_rel.append(r0)

            c1, r1 = layer_metrics(x_nat, x_c256)
            b_cos.append(c1)
            b_rel.append(r1)

            cos_hid = F.cosine_similarity(hid_c256, hid_nat, dim=-1).mean(dim=2)  # (B, 24)
            diff_hid = (hid_c256 - hid_nat).flatten(2).norm(p=2, dim=2)
            norm_hid = hid_nat.flatten(2).norm(p=2, dim=2) + 1e-12
            rel_hid = diff_hid / norm_hid  # (B, 24)

            c26, r26 = layer_metrics(fus_nat, fus_c256)

            cos_27 = torch.cat([torch.stack(b_cos, dim=1), cos_hid, c26.unsqueeze(1)], dim=1)
            rel_27 = torch.cat([torch.stack(b_rel, dim=1), rel_hid, r26.unsqueeze(1)], dim=1)
            assert cos_27.shape[1] == 27 and rel_27.shape[1] == 27
            p_cos.append(cos_27.cpu().numpy().astype(np.float32))
            p_rel.append(rel_27.cpu().numpy().astype(np.float32))

        save_npz(
            pfile,
            ids=expected_ids,
            scores_check=np.concatenate(p_scores, axis=0),
            utt_proj256=np.concatenate(p_proj256, axis=0),
            layer_cos=np.concatenate(p_cos, axis=0),
            layer_rel_l2=np.concatenate(p_rel, axis=0),
            n_frames99=n_frames99,
            n_utt=n_utt,
            sum_f99=sum_f99.cpu().numpy(),
            cross_f99=cross_f99.cpu().numpy(),
            sum_utt=sum_utt.cpu().numpy(),
            cross_utt=cross_utt.cpu().numpy(),
            n_frames99_ev=n_frames99_ev,
            n_utt_ev=n_utt_ev,
            sum_f99_ev=sum_f99_ev.cpu().numpy(),
            cross_f99_ev=cross_f99_ev.cpu().numpy(),
            sum_utt_ev=sum_utt_ev.cpu().numpy(),
            cross_utt_ev=cross_utt_ev.cpu().numpy(),
        )
        done_n = min(start + shard_sz, len(rows))
        elapsed = time.time() - t_start
        rate = done_n / max(elapsed, 1e-6)
        eta_min = (len(rows) - done_n) / max(rate, 1e-6) / 60.0
        print(f"[{domain}] {done_n}/{len(rows)} ({100.0 * done_n / len(rows):.1f}%), rate={rate:.1f} utt/s, ETA={eta_min:.1f}m", flush=True)

    # Merge shards & run full verification
    m_ids, m_sc, m_proj, m_cos, m_rel = [], [], [], [], []
    n_f99, n_u = 0, 0
    sum_f99_all = np.zeros(1024, dtype=np.float64)
    cross_f99_all = np.zeros((1024, 1024), dtype=np.float64)
    sum_u_all = np.zeros(1024, dtype=np.float64)
    cross_u_all = np.zeros((1024, 1024), dtype=np.float64)

    n_f99_ev, n_u_ev = 0, 0
    sum_f99_ev_all = np.zeros(1024, dtype=np.float64)
    cross_f99_ev_all = np.zeros((1024, 1024), dtype=np.float64)
    sum_u_ev_all = np.zeros(1024, dtype=np.float64)
    cross_u_ev_all = np.zeros((1024, 1024), dtype=np.float64)

    for start in range(0, len(rows), shard_sz):
        pfile = parts_dir / f"{start:06d}.npz"
        with np.load(pfile, allow_pickle=False) as d:
            m_ids.append(d["ids"])
            m_sc.append(d["scores_check"])
            m_proj.append(d["utt_proj256"])
            m_cos.append(d["layer_cos"])
            m_rel.append(d["layer_rel_l2"])
            n_f99 += int(d["n_frames99"].item())
            n_u += int(d["n_utt"].item())
            sum_f99_all += d["sum_f99"]
            cross_f99_all += d["cross_f99"]
            sum_u_all += d["sum_utt"]
            cross_u_all += d["cross_utt"]
            n_f99_ev += int(d["n_frames99_ev"].item())
            n_u_ev += int(d["n_utt_ev"].item())
            sum_f99_ev_all += d["sum_f99_ev"]
            cross_f99_ev_all += d["cross_f99_ev"]
            sum_u_ev_all += d["sum_utt_ev"]
            cross_u_ev_all += d["cross_utt_ev"]

    ids_cat = np.concatenate(m_ids)
    assert np.array_equal(ids_cat, s1_ids)
    scores_cat = np.concatenate(m_sc, axis=0)
    proj_cat = np.concatenate(m_proj, axis=0)
    cos_cat = np.concatenate(m_cos, axis=0)
    rel_cat = np.concatenate(m_rel, axis=0)
    assert np.isfinite(proj_cat).all() and np.isfinite(cos_cat).all() and np.isfinite(rel_cat).all()

    # Exact EER parity verification against Stage 1 native & Stage 2 channel256
    eer_nat_new = eer(s1_lbls, scores_cat[:, 0])
    eer_nat_ref = eer(s1_lbls, s1_nat_scores)
    eer_c256_new = eer(s1_lbls, scores_cat[:, 1])
    eer_c256_ref = eer(s1_lbls, s2_c256_scores)
    assert abs(eer_nat_new - eer_nat_ref) < 0.01, f"{domain} nat mismatch: {eer_nat_new} vs {eer_nat_ref}"
    assert abs(eer_c256_new - eer_c256_ref) < 0.01, f"{domain} c256 mismatch: {eer_c256_new} vs {eer_c256_ref}"
    print(
        f"[{domain}] Score parity verified! nat EER={eer_nat_new:.4f}% (ref {eer_nat_ref:.4f}%), "
        f"c256 EER={eer_c256_new:.4f}% (ref {eer_c256_ref:.4f}%)",
        flush=True,
    )

    mu_src_np = mu_sls.cpu().numpy().astype(np.float64)
    q_src_np = q_sls.cpu().numpy().astype(np.float64)

    # Save covariance stats compactly so any downstream matrix check is reproducible
    save_npz(
        dom_dir / "cov_stats.npz",
        n_frames99=n_f99,
        n_utt=n_u,
        sum_f99=sum_f99_all,
        cross_f99=cross_f99_all,
        sum_utt=sum_u_all,
        cross_utt=cross_u_all,
        n_frames99_ev=n_f99_ev,
        n_utt_ev=n_u_ev,
        sum_f99_ev=sum_f99_ev_all,
        cross_f99_ev=cross_f99_ev_all,
        sum_utt_ev=sum_u_ev_all,
        cross_utt_ev=cross_u_ev_all,
    )

    # Compute Analysis 1, 2, 3 tables for this domain (and eval20k for FMFCC_A_full)
    a1_rows = compute_pc_discriminability(domain, s1_lbls, proj_cat, eig_sls)
    a2_rows = compute_subspace_coverage(domain, "frame99", n_f99, sum_f99_all, cross_f99_all, mu_src_np, q_src_np, eig_sls)
    a2_rows.extend(compute_subspace_coverage(domain, "utt_mean", n_u, sum_u_all, cross_u_all, mu_src_np, q_src_np, eig_sls))
    a3_rows = summarize_layer_drift(domain, s1_lbls, cos_cat, rel_cat)

    if domain == "FMFCC_A_full":
        ev_mask = s1_splits == "eval"
        if ev_mask.any():
            a1_rows.extend(compute_pc_discriminability("FMFCC_A_eval20k", s1_lbls[ev_mask], proj_cat[ev_mask], eig_sls))
            a2_rows.extend(compute_subspace_coverage("FMFCC_A_eval20k", "frame99", n_f99_ev, sum_f99_ev_all, cross_f99_ev_all, mu_src_np, q_src_np, eig_sls))
            a2_rows.extend(compute_subspace_coverage("FMFCC_A_eval20k", "utt_mean", n_u_ev, sum_u_ev_all, cross_u_ev_all, mu_src_np, q_src_np, eig_sls))
            a3_rows.extend(summarize_layer_drift("FMFCC_A_eval20k", s1_lbls[ev_mask], cos_cat[ev_mask], rel_cat[ev_mask]))

    write_csv(dom_dir / "analysis1_pc_discriminability.csv", a1_rows)
    write_csv(dom_dir / "analysis2_subspace_coverage.csv", a2_rows)
    write_csv(dom_dir / "analysis3_layer_drift.csv", a3_rows)

    summary = {
        "domain": domain,
        "n": int(len(s1_ids)),
        "eer_nat_new": float(eer_nat_new),
        "eer_nat_ref": float(eer_nat_ref),
        "eer_c256_new": float(eer_c256_new),
        "eer_c256_ref": float(eer_c256_ref),
        "elapsed_sec": float(time.time() - t_start),
    }
    write_json(done_json, summary)

    # Clean up large temporary shards once verified CSVs & cov_stats are written
    for pfile in parts_dir.glob("*.npz"):
        pfile.unlink()
    try:
        parts_dir.rmdir()
    except OSError:
        pass
    gc.collect()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", required=True, help="Comma-separated domains")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--shard-size", type=int, default=4096)
    args = parser.parse_args()

    set_repro()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    print(f"[Diag] Starting mechanistic diagnostics for domains={domains}, batch_size={args.batch_size}", flush=True)

    model = load_teacher(SLS_WEIGHT)
    model = model.eval().cuda()
    panel = Panel(model)
    down, _ = time_maps()

    with np.load(RUN_DIR / "stage1_a1_sls" / "basis_full25380.npz", allow_pickle=False) as f:
        mu_sls = torch.from_numpy(f["mean"]).cuda()
        q_sls = torch.from_numpy(f["loadings"]).cuda()
        eig_sls = f["eigenvalues"].astype(np.float64)

    with np.load(CNN_PRIOR_DIR / "pca256.npz", allow_pickle=False) as a:
        mu_cnn = torch.from_numpy(a["mean"]).cuda()
        u_cnn = torch.from_numpy(a["axes"]).cuda()

    # Exact 2-utterance forward/hook parity smoke test before any dataset processing
    ssl = model.ssl_model.model
    with torch.inference_mode():
        noise = torch.randn(2, 64600, device="cuda")
        h_n = ssl.layer_norm(ssl.feature_extractor(noise).transpose(1, 2))
        x_p = ssl.dropout_input(ssl.post_extract_proj(h_n))
        _, ly = ssl.encoder(x_p, padding_mask=None, layer=None)
        pl, hd = panel.get_atten_features(ly)
        fs = (hd * model.sig(model.fc0(pl)).unsqueeze(-1)).sum(1)
        lg = panel.head(fs)
        torch.testing.assert_close(model.logsoftmax(lg), model(noise), atol=1e-5, rtol=1e-5)
    print("[Diag] 2-utterance encoder/SLS parity smoke test PASSED.", flush=True)

    results = []
    for dom in domains:
        res = run_domain(
            domain=dom,
            model=model,
            panel=panel,
            down=down,
            mu_sls=mu_sls,
            q_sls=q_sls,
            eig_sls=eig_sls,
            mu_cnn=mu_cnn,
            u_cnn=u_cnn,
            batch_size=args.batch_size,
            shard_sz=args.shard_size,
        )
        results.append(res)

    print(f"[Diag] Worker finished cleanly for domains={domains}", flush=True)


if __name__ == "__main__":
    main()
