#!/usr/bin/env python3
"""
Parallel Stage 3 worker for asoc_full_pilot_20261211.
Runs a disjoint subset of CROSS_TEACHERS on the assigned physical GPU
(`CUDA_VISIBLE_DEVICES=0|1|2`), resumes shard checkpoints cleanly, merges the
master summary under an exclusive flock, and writes experiment_complete.json once
all 11 models finish.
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
import fcntl
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_full_pilot as rfp  # noqa: E402


def status_gpu(gpu_idx: int, stage: str, **kw) -> None:
    payload = {
        "stage": stage,
        "gpu": gpu_idx,
        "pid": os.getpid(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **kw,
    }
    rfp.write_json(rfp.RUN_DIR / f"status_gpu{gpu_idx}.json", payload)
    print(f"[GPU{gpu_idx}] " + json.dumps(payload, ensure_ascii=False), flush=True)


def rebuild_master_summary(out_root: Path, gpu_idx: int) -> None:
    lock_path = out_root / ".merge.lock"
    with lock_path.open("a", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            master_rows = []
            completed_models = []
            for m in rfp.CROSS_TEACHERS:
                sjson = out_root / m / "summary.json"
                if sjson.exists():
                    master_rows.extend(json.loads(sjson.read_text(encoding="utf-8")))
                    completed_models.append(m)
            rfp.write_csv(out_root / "all_models_summary.csv", master_rows)
            rfp.write_json(out_root / "all_models_summary.json", master_rows)
            print(
                f"[GPU{gpu_idx}] Merged master summary: {len(completed_models)}/{len(rfp.CROSS_TEACHERS)} models complete ({len(master_rows)} rows).",
                flush=True,
            )
            if len(completed_models) == len(rfp.CROSS_TEACHERS):
                rfp.write_json(
                    rfp.RUN_DIR / "experiment_complete.json",
                    {
                        "status": "complete",
                        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "gpus": [0, 1, 2],
                        "seed": 1234,
                        "datasets": rfp.DOMAINS,
                        "completed_models": completed_models,
                    },
                )
                print(f"[GPU{gpu_idx}] ALL 11 CROSS-TEACHER MODELS COMPLETE -> experiment_complete.json written.", flush=True)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


@torch.inference_mode()
def run_assigned_models(models: list[str]) -> None:
    rfp.set_repro()
    gpu_idx = int(os.environ["CUDA_VISIBLE_DEVICES"])
    out_root = rfp.RUN_DIR / "stage3_a3_cross"
    out_root.mkdir(parents=True, exist_ok=True)

    with rfp.gpu_lease(gpu_idx) as lease:
        status_gpu(gpu_idx, "acquired_gpu", lease=lease, models=models)
        train_rows = rfp.load_manifest("LA19_train_full")

        # Sync scorable IDs with Stage 1 (identically omits the 3 DF21 + 1 LA21 corrupt FLACs)
        domain_rows_cache = {}
        for domain in rfp.DOMAINS:
            with np.load(rfp.RUN_DIR / "stage1_a1_sls" / f"{domain}_scores.npz", allow_pickle=False) as s1:
                s1_ids = s1["ids"].tolist()
                s1_splits = s1["splits"].tolist()
            m_map = {r["id"]: r for r in rfp.load_manifest(domain)}
            rows_dom = []
            for uid, sp in zip(s1_ids, s1_splits):
                r = dict(m_map[uid])
                r["split"] = sp
                rows_dom.append(r)
            domain_rows_cache[domain] = rows_dom

        for idx, name in enumerate(models, 1):
            assert name in rfp.CROSS_TEACHERS, f"Unknown model: {name}"
            m_dir = out_root / name
            m_dir.mkdir(parents=True, exist_ok=True)
            m_summary_csv = m_dir / "summary.csv"
            m_summary_json = m_dir / "summary.json"

            if m_summary_json.exists() and m_summary_csv.exists():
                print(f"[GPU{gpu_idx} {idx}/{len(models)} {name}] Already finished; skipping.", flush=True)
                rebuild_master_summary(out_root, gpu_idx)
                continue

            status_gpu(gpu_idx, "stage3_load_model", model=name, idx=idx, total=len(models))
            features, head, pos, meta = rfp.msp.streams(name)
            sha_ckpt = meta["checkpoint_sha256"]
            bs = 64 if name == "aasist_raw" else (24 if name.startswith("aasist_") else 32)

            # 1. Fit full 25,380 LA19 train PCA basis
            basis_file = m_dir / "basis_full25380.npz"
            if not basis_file.exists():
                status_gpu(gpu_idx, "stage3_fit_pca", model=name, n_train=len(train_rows))
                total = None
                cross = None
                n_vecs = 0
                done_utts = 0
                for i_b, (wave, good_ix, bad) in enumerate(rfp.iter_batches(train_rows, batch_size=bs, num_workers=4)):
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
                        print(f"[GPU{gpu_idx} Fit {name}] {done_utts}/{len(train_rows)} utts", flush=True)
                mu_np = (total / n_vecs).cpu().numpy()
                cov = (cross / n_vecs).cpu().numpy() - np.outer(mu_np, mu_np)
                eig, vec = np.linalg.eigh((cov + cov.T) / 2.0)
                eig = eig[::-1].copy().clip(min=0.0)
                vec = vec[:, ::-1].copy()
                signs = np.sign(vec[np.abs(vec).argmax(0), np.arange(vec.shape[1])])
                signs[signs == 0] = 1.0
                vec *= signs[None]
                k_save = min(256, vec.shape[1])
                rfp.save_npz(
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
            dims = [d for d in rfp.A_DIMS if d < width]
            arms = ["original"] + [f"pca{d}" for d in dims]
            rank_map = {"original": width, **{f"pca{d}": d for d in dims}}
            ci_indices = {j for j, a in enumerate(arms) if a in ("pca8", "pca64")}

            model_rows = []
            shard_sz = 4096
            for domain in rfp.DOMAINS:
                rows = domain_rows_cache[domain]
                merged_path = m_dir / f"{domain}_scores.npz"
                parts_dir = m_dir / f"{domain}_parts"

                if not merged_path.exists():
                    status_gpu(gpu_idx, "stage3_eval", model=name, domain=domain, n=len(rows))
                    parts_dir.mkdir(parents=True, exist_ok=True)
                    # Clean any stale .tmp from interrupted prior worker
                    for tmpf in parts_dir.glob("*.tmp"):
                        tmpf.unlink()
                    for start in range(0, len(rows), shard_sz):
                        part_rows = rows[start : start + shard_sz]
                        pfile = parts_dir / f"{start:06d}.npz"
                        if pfile.exists():
                            with np.load(pfile, allow_pickle=False) as d:
                                if np.array_equal(d["ids"], np.array([r["id"] for r in part_rows])):
                                    continue
                        local_scores = []
                        for b_i, (wave, good_ix, bad) in enumerate(rfp.iter_batches(part_rows, batch_size=bs, num_workers=4)):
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
                        rfp.save_npz(
                            pfile,
                            ids=np.array([r["id"] for r in part_rows]),
                            scores=np.concatenate(local_scores, axis=0),
                        )
                        print(f"[GPU{gpu_idx} {name} {domain}] {min(start + shard_sz, len(rows))}/{len(rows)}", flush=True)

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
                    rfp.save_npz(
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

                dom_rows = rfp.summarize_domain_arms(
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

            rfp.write_csv(m_summary_csv, model_rows)
            rfp.write_json(m_summary_json, model_rows)
            rebuild_master_summary(out_root, gpu_idx)

            del features, head, mu, q
            gc.collect()
            torch.cuda.empty_cache()

        status_gpu(gpu_idx, "worker_complete", models=models)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()
    run_assigned_models(args.models)


if __name__ == "__main__":
    main()
