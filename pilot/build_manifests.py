#!/usr/bin/env python3
"""Build and SHA256-audit full evaluation & training manifests for all 5 datasets."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

SCRIPTS_DIR = Path("/root/autodl-tmp/ssl_teacher_switch_20261127/scripts")
sys.path.insert(0, str(SCRIPTS_DIR))

from sls_layer_panel_manifests import fixed_rows, sha  # noqa: E402

RUN_DIR = Path("/root/autodl-tmp/ssl_teacher_switch_20261127/runs/asoc_full_pilot_20261211")
MANIFEST_DIR = RUN_DIR / "manifests"
DATA_ROOT = Path("/root/autodl-tmp/data")
LA19_TRAIN_CSV = Path("/root/autodl-tmp/ssl_distill_20261014/manifests/LA19_train_full.csv")


def write_json(path: Path, obj: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return sha(path)


def audit_rows(name: str, rows: list[dict], check_files: bool = True) -> dict:
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), f"{name}: duplicate IDs detected"
    counts = Counter(int(r["label"]) for r in rows)
    assert set(counts.keys()).issubset({0, 1}), f"{name}: unexpected labels {counts}"
    missing = 0
    if check_files:
        for r in rows:
            if not Path(r["path"]).is_file():
                missing += 1
    assert missing == 0, f"{name}: {missing} missing audio files"
    return {
        "n": len(rows),
        "bonafide_0": int(counts.get(0, 0)),
        "spoof_1": int(counts.get(1, 0)),
        "unique_ids": len(ids),
        "missing_files": missing,
    }


def main() -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    audit = {"datasets": {}}

    # 1. LA19_train_full (25,380)
    with LA19_TRAIN_CSV.open("r", newline="", encoding="utf-8") as f:
        train_raw = list(csv.DictReader(f))
    la19_train = [
        {"id": r["id"], "label": int(r["label"]), "path": r["path"], "split": "train"}
        for r in train_raw
    ]
    st = audit_rows("LA19_train_full", la19_train, check_files=True)
    assert (st["n"], st["bonafide_0"], st["spoof_1"]) == (25380, 2580, 22800), st
    m_sha = write_json(MANIFEST_DIR / "LA19_train_full.json", la19_train)
    audit["datasets"]["LA19_train_full"] = {**st, "manifest_sha256": m_sha, "source_sha256": sha(LA19_TRAIN_CSV)}

    # 2. LA19_eval (71,237)
    rows_19, skipped_19, meta_19 = fixed_rows("LA19_eval")
    la19_eval = [
        {"id": r["id"], "label": int(r["label"]), "path": r["path"], "split": "eval"}
        for r in rows_19
    ]
    st = audit_rows("LA19_eval", la19_eval, check_files=True)
    assert (st["n"], st["bonafide_0"], st["spoof_1"]) == (71237, 7355, 63882), st
    assert len(skipped_19) == 0
    m_sha = write_json(MANIFEST_DIR / "LA19_eval.json", la19_eval)
    audit["datasets"]["LA19_eval"] = {**st, "manifest_sha256": m_sha, "source_receipt": meta_19}

    # 3. LA21_eval (full 148,176 official eval trials)
    la21_meta_path = DATA_ROOT / "2021LA/keys/CM/trial_metadata.txt"
    la21_flac_dir = DATA_ROOT / "2021LA/ASVspoof2021_LA_eval/flac"
    la21_eval = []
    for ln in la21_meta_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        cols = ln.split()
        if cols[7] != "eval":
            continue
        utt_id = cols[1]
        lbl_str = cols[5]
        assert lbl_str in ("bonafide", "spoof"), f"Unexpected label {lbl_str}"
        la21_eval.append(
            {
                "id": utt_id,
                "label": 0 if lbl_str == "bonafide" else 1,
                "path": str(la21_flac_dir / f"{utt_id}.flac"),
                "split": "eval",
            }
        )
    st = audit_rows("LA21_eval", la21_eval, check_files=True)
    assert (st["n"], st["bonafide_0"], st["spoof_1"]) == (148176, 14816, 133360), st
    m_sha = write_json(MANIFEST_DIR / "LA21_eval.json", la21_eval)
    audit["datasets"]["LA21_eval"] = {
        **st,
        "manifest_sha256": m_sha,
        "official_keys": str(la21_meta_path),
        "official_keys_sha256": sha(la21_meta_path),
    }

    # 4. DF21_eval (full official eval: 533,925 scorable + 3 known corrupt FLACs)
    rows_df, skipped_df, meta_df = fixed_rows("DF21")
    df21_eval = [
        {"id": r["id"], "label": int(r["label"]), "path": r["path"], "split": "eval"}
        for r in rows_df
    ]
    st = audit_rows("DF21_eval", df21_eval, check_files=False)
    assert st["n"] == 533925 and len(skipped_df) == 3, (st, len(skipped_df))
    m_sha = write_json(MANIFEST_DIR / "DF21_eval.json", df21_eval)
    audit["datasets"]["DF21_eval"] = {
        **st,
        "official_listed": 533928,
        "known_corrupt_flacs": [x["id"] for x in skipped_df],
        "manifest_sha256": m_sha,
        "source_receipt": meta_df,
    }

    # 5. ITW_full (31,779)
    rows_itw, skipped_itw, meta_itw = fixed_rows("ITW")
    itw_full = [
        {"id": r["id"], "label": int(r["label"]), "path": r["path"], "split": "eval"}
        for r in rows_itw
    ]
    st = audit_rows("ITW_full", itw_full, check_files=True)
    assert (st["n"], st["bonafide_0"], st["spoof_1"]) == (31779, 19963, 11816), st
    assert len(skipped_itw) == 0
    m_sha = write_json(MANIFEST_DIR / "ITW_full.json", itw_full)
    audit["datasets"]["ITW_full"] = {**st, "manifest_sha256": m_sha, "source_receipt": meta_itw}

    # 6. FMFCC_A_full (50,000; raw '1' -> bonafide 0, raw '0' -> spoof 1)
    fmfcc_txt = DATA_ROOT / "FMFCC-AdatasetLabel.txt"
    fmfcc_full = []
    for ln in fmfcc_txt.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        fname, raw_lab = [p.strip() for p in ln.split(",", 1)]
        wav_id = int(Path(fname).stem)
        split = "eval" if 20030001 <= wav_id <= 20050000 else "other"
        # Per train_fmfcc.py (`fmfcc_label0_is_bonafide=False`): raw 0 = spoof (1), raw 1 = bonafide (0)
        label = 1 if int(raw_lab) == 0 else 0
        fmfcc_full.append(
            {
                "id": Path(fname).stem,
                "label": label,
                "path": str(DATA_ROOT / fname),
                "split": split,
            }
        )
    st = audit_rows("FMFCC_A_full", fmfcc_full, check_files=True)
    eval_sub = [r for r in fmfcc_full if r["split"] == "eval"]
    eval_counts = Counter(r["label"] for r in eval_sub)
    assert (st["n"], st["bonafide_0"], st["spoof_1"]) == (50000, 10000, 40000), st
    assert (len(eval_sub), eval_counts[0], eval_counts[1]) == (20000, 3000, 17000), eval_counts
    m_sha = write_json(MANIFEST_DIR / "FMFCC_A_full.json", fmfcc_full)
    audit["datasets"]["FMFCC_A_full"] = {
        **st,
        "eval20k_n": len(eval_sub),
        "eval20k_bonafide_0": int(eval_counts[0]),
        "eval20k_spoof_1": int(eval_counts[1]),
        "label_convention": "raw_1_is_bonafide_0__raw_0_is_spoof_1",
        "manifest_sha256": m_sha,
        "official_keys_sha256": sha(fmfcc_txt),
    }

    write_json(RUN_DIR / "manifest_audit.json", audit)
    print("MANIFEST AUDIT PASSED:", json.dumps({k: v["n"] for k, v in audit["datasets"].items()}))


if __name__ == "__main__":
    main()
