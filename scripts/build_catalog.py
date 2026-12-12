#!/usr/bin/env python3
"""Build the literature catalog, BibTeX file, and simple analysis artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from lxml import etree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
DOI_RE = re.compile(r"https?://(?:dx\.)?doi\.org/(10\.\d{4,9}/[^\s]+)", re.I)
URL_RE = re.compile(r"https?://[^\s)]+")
YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

THEMES = {
    "route1": "Route 1: lightweight architecture and deployment",
    "route2": "Route 2: knowledge distillation",
    "route3": "Route 3: model and representation compression",
    "benchmark": "Benchmarks, datasets and evaluation protocols",
    "foundation": "Foundation models and SSL representations",
    "general": "General deepfake detection and robustness",
    "survey": "Surveys, methodology and reporting frameworks",
    "boundary": "Adjacent tasks and boundary references",
}

SURVEY_METHOD = {5, 12, 14, 15, 16, 17, 18, 19, 20, 21, 25, 93}
BENCHMARK = {26, 35, 36, 38, 39, 40, 42}
FOUNDATION = {22, 23, 61, 87, 88, 97, 100, 117, 118}
BOUNDARY = {28, 29, 34}
ROUTE2 = {4, 9, 10, 41, 78, 79, 80, 81, 82, 83, 84, 85, 86, 91, 92, 94, 95, 96, 112}
ROUTE3 = {11, 13, 24, 27, 37, 71, 72, 74, 101, 104, 105, 106, 107, 108, 109, 110, 111}
ROUTE1 = {
    2, 3, 6, 8, 31, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 54, 55, 56, 57, 58,
    59, 60, 67, 68, 69, 70, 73, 75, 76, 77, 114, 115,
}

MANUAL_METADATA = {
    22: {
        "authors": ["Alexei Baevski", "Yu Zhou", "Abdelrahman Mohamed", "Michael Auli"],
        "title": "wav2vec 2.0: A framework for self-supervised learning of speech representations",
        "venue": "Advances in Neural Information Processing Systems",
        "year": 2020,
        "pages": "12449–12460",
        "type": "proceedings-article",
        "url": "https://proceedings.neurips.cc/paper/2020/hash/92d1e1eb1cd6f9fba3227870bb6d7f07-Abstract.html",
    },
    24: {
        "authors": ["U. Thani", "G. Singh", "P. Singh"],
        "title": "Unsupervised Domain Adaptation for Audio Deepfake Detection with Modular Statistical Transformations",
        "venue": "arXiv",
        "year": 2026,
        "type": "preprint",
    },
    39: {
        "authors": ["Joel Frank", "Lea Schönherr"],
        "title": "WaveFake: A Data Set to Facilitate Audio Deepfake Detection",
        "venue": "NeurIPS Datasets and Benchmarks Track",
        "year": 2021,
        "type": "proceedings-article",
    },
    42: {
        "authors": ["Z. Zhang", "Y. Gu", "X. Yi", "X. Zhao"],
        "title": "FMFCC-A: A challenging Mandarin dataset for synthetic speech detection",
        "venue": "Digital Forensics and Watermarking (IWDW), Lecture Notes in Computer Science 13180",
        "year": 2022,
        "pages": "117–131",
        "type": "proceedings-article",
    },
    71: {
        "authors": ["H. M. Tran", "X. Wang", "X. Liu"],
        "title": "Progressive Layer-wise Supervision: Deep-to-Shallow Supervision Annealing for Efficient and Robust Speech Deepfake Detection",
        "venue": "arXiv",
        "year": 2026,
        "type": "preprint",
    },
    77: {
        "authors": ["C. Banerjee", "S. Chatterjee", "B. B. Bhattacharya", "H. Rahaman"],
        "title": "SWIFT: A Handcrafted, Arithmetic-Minimal FPGA Engine for Real-Time Audio Deepfake Detection",
        "venue": "arXiv",
        "year": 2026,
        "type": "preprint",
    },
    85: {
        "authors": ["Adriana Romero", "Nicolas Ballas", "Samira E. Kahou", "Antoine Chassang", "Carlo Gatta", "Yoshua Bengio"],
        "title": "FitNets: Hints for Thin Deep Nets",
        "venue": "International Conference on Learning Representations",
        "year": 2015,
        "type": "proceedings-article",
    },
    92: {
        "authors": ["Geoffrey Hinton", "Oriol Vinyals", "Jeff Dean"],
        "title": "Distilling the knowledge in a neural network",
        "venue": "arXiv",
        "year": 2015,
        "type": "preprint",
    },
    106: {
        "authors": ["Maithra Raghu", "Justin Gilmer", "Jason Yosinski", "Jascha Sohl-Dickstein"],
        "title": "SVCCA: Singular Vector Canonical Correlation Analysis for Deep Learning Dynamics and Interpretability",
        "venue": "Advances in Neural Information Processing Systems",
        "year": 2017,
        "type": "proceedings-article",
    },
    107: {
        "authors": ["A. Harlev", "A. Engel", "P. Stinis", "T. Chiang"],
        "title": "Exploring Learned Representations of Neural Networks with Principal Component Analysis",
        "venue": "arXiv",
        "year": 2023,
        "type": "preprint",
    },
    108: {
        "authors": ["Yamini Bansal", "Preetum Nakkiran", "Boaz Barak"],
        "title": "Revisiting Model Stitching to Compare Neural Representations",
        "venue": "Advances in Neural Information Processing Systems",
        "year": 2021,
        "pages": "225–236",
        "type": "proceedings-article",
    },
    109: {
        "authors": ["A. Csiszárik", "P. Kőrösi-Szabó", "Á. Matszangosz", "G. Papp", "D. Varga"],
        "title": "Similarity and Matching of Neural Network Representations",
        "venue": "Advances in Neural Information Processing Systems",
        "year": 2021,
        "pages": "5656–5668",
        "type": "proceedings-article",
    },
    117: {
        "authors": ["Gustking"],
        "title": "wav2vec2-large-xlsr-deepfake-audio-classification [model card]",
        "venue": "Hugging Face",
        "year": 2024,
        "type": "online-resource",
    },
    118: {
        "authors": ["Alec Radford", "Jong Wook Kim", "Tao Xu", "Greg Brockman", "Christine McLeavey", "Ilya Sutskever"],
        "title": "Robust speech recognition via large-scale weak supervision",
        "venue": "Proceedings of the 40th International Conference on Machine Learning",
        "year": 2023,
        "pages": "28492–28518",
        "type": "proceedings-article",
        "url": "https://proceedings.mlr.press/v202/radford23a.html",
    },
}


def extract_references_from_docx(docx_path: Path) -> list[str]:
    with zipfile.ZipFile(docx_path) as zf:
        root = etree.fromstring(zf.read("word/document.xml"))
    refs: list[str] = []
    in_refs = False
    for par in root.iter(W + "p"):
        txt = "".join(t.text or "" for t in par.iter(W + "t")).strip()
        if txt == "References":
            in_refs = True
            continue
        if in_refs and txt:
            refs.append(txt)
    return refs


def clean_doi(raw: str) -> str:
    doi = raw.strip().rstrip(".,;")
    while doi.endswith(")") and "(" not in doi:
        doi = doi[:-1]
    return doi.lower()


def extract_doi(text: str) -> str | None:
    m = DOI_RE.search(text)
    return clean_doi(m.group(1)) if m else None


def extract_url(text: str) -> str | None:
    m = URL_RE.search(text)
    return m.group(0).rstrip(".,;") if m else None


def norm_local_cache_entry(entry: dict, doi: str) -> dict:
    authors = []
    for a in entry.get("authors", []):
        if isinstance(a, (list, tuple)):
            authors.append(" ".join(str(x) for x in a if x))
        else:
            authors.append(str(a))
    return {
        "doi": doi,
        "title": entry.get("title"),
        "authors": authors,
        "venue": entry.get("venue"),
        "year": entry.get("year"),
        "volume": entry.get("volume"),
        "issue": entry.get("issue"),
        "pages": entry.get("pages"),
        "article_number": entry.get("article"),
        "type": entry.get("type"),
        "publisher": entry.get("publisher"),
        "url": entry.get("link") or f"https://doi.org/{doi}",
        "metadata_source": "local bibliography-cache.json",
    }


def crossref_year(msg: dict) -> int | None:
    for key in ("published-print", "published-online", "published", "issued"):
        parts = msg.get(key, {}).get("date-parts")
        if parts and parts[0]:
            return int(parts[0][0])
    return None


def norm_crossref_entry(msg: dict, doi: str) -> dict:
    authors = []
    for a in msg.get("author", []):
        if "name" in a:
            authors.append(a["name"])
        else:
            authors.append(" ".join(x for x in [a.get("given", ""), a.get("family", "")] if x))
    return {
        "doi": doi,
        "title": (msg.get("title") or [None])[0],
        "authors": authors,
        "venue": (msg.get("container-title") or [msg.get("publisher")])[0],
        "year": crossref_year(msg),
        "volume": msg.get("volume"),
        "issue": msg.get("issue"),
        "pages": msg.get("page"),
        "article_number": msg.get("article-number"),
        "type": msg.get("type"),
        "publisher": msg.get("publisher"),
        "url": msg.get("URL") or f"https://doi.org/{doi}",
        "metadata_source": "Crossref API",
    }


def fetch_crossref(doi: str, mailto: str) -> dict:
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"deepfake-audio-literature-catalog/0.1 (mailto:{mailto})"},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        payload = json.load(resp)
    return norm_crossref_entry(payload["message"], doi)


def fallback_metadata(ref_id: int, raw: str) -> dict:
    year_match = YEAR_RE.search(raw)
    return {
        "doi": extract_doi(raw),
        "title": raw.split(", in:", 1)[0],
        "authors": [],
        "venue": "",
        "year": int(year_match.group(1)) if year_match else None,
        "volume": None,
        "issue": None,
        "pages": None,
        "article_number": None,
        "type": None,
        "publisher": None,
        "url": extract_url(raw),
        "metadata_source": "parsed from manuscript reference string",
    }


def publication_type(record: dict) -> str:
    raw = record["raw_reference"].lower()
    typ = (record.get("type") or "").lower()
    venue = (record.get("venue") or "").lower()
    if "model card" in raw or "huggingface.co" in raw:
        return "online resource"
    if typ in {"proceedings-article", "paper-conference"}:
        return "conference or workshop paper"
    if typ in {"posted-content", "preprint"} or "arxiv" in venue:
        return "preprint"
    if (
        "proc." in raw
        or "proceedings" in raw
        or "interspeech" in raw
        or "icassp" in raw
        or "neural inf. process" in raw
        or "conference" in venue
    ):
        return "conference or workshop paper"
    if "arxiv" in raw:
        return "preprint"
    return "journal article"


def theme_for(ref_id: int) -> tuple[str, str]:
    if ref_id in SURVEY_METHOD:
        return "survey", THEMES["survey"]
    if ref_id in BENCHMARK:
        return "benchmark", THEMES["benchmark"]
    if ref_id in FOUNDATION:
        return "foundation", THEMES["foundation"]
    if ref_id in BOUNDARY:
        return "boundary", THEMES["boundary"]
    if ref_id in ROUTE2:
        return "route2", THEMES["route2"]
    if ref_id in ROUTE3:
        return "route3", THEMES["route3"]
    if ref_id in ROUTE1:
        return "route1", THEMES["route1"]
    return "general", THEMES["general"]


def secondary_tags(record: dict) -> list[str]:
    text = ((record.get("title") or "") + " " + record["raw_reference"]).lower()
    tags = []
    rules = [
        ("cross-domain/generalization", ["cross-domain", "generaliz", "domain adaptation", "in-the-wild", "cross-corpus"]),
        ("real-time/deployment", ["real-time", "edge", "browser", "on-device", "iot", "web-integrated", "fpga", "application"]),
        ("self-supervised learning", ["self-supervised", "wav2vec", "xls-r", "wavlm", "hubert", "whisper", "ssl"]),
        ("low-bit/sparse/efficient computation", ["quantiz", "ternary", "sparse", "sparsified", "low-bit", "efficient", "lightweight"]),
        ("representation analysis", ["representation", "principal component", "pca", "svcca", "stitching", "subspace", "bottleneck"]),
        ("robustness/codec/noise", ["robust", "codec", "mp3", "noise", "compressed", "adversarial"]),
        ("continual/domain adaptation", ["continual", "domain adaptation", "domain-adaptive", "unsupervised domain"]),
    ]
    for tag, keys in rules:
        if any(k in text for k in keys):
            tags.append(tag)
    return tags


def ascii_slug(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def first_title_word(title: str) -> str:
    stop = {"the", "a", "an", "and", "or", "of", "for", "in", "on", "to", "with", "using", "do", "does", "where", "are", "we"}
    for word in re.findall(r"[A-Za-z0-9]+", title):
        if word.lower() not in stop and len(word) >= 3:
            return ascii_slug(word)[:24]
    return "work"


def author_family(author: str) -> str:
    if not author:
        return "ref"
    if " " not in author:
        return ascii_slug(author) or "ref"
    return ascii_slug(author.split()[-1]) or "ref"


def bib_escape(value) -> str:
    if value is None:
        return ""
    s = str(value)
    return s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")


def make_bib(record: dict, used_keys: set[str]) -> tuple[str, str]:
    authors = record.get("authors") or []
    family = author_family(authors[0] if authors else "ref")
    year = record.get("year") or "nd"
    key = f"{family}{year}{first_title_word(record.get('title') or 'work')}"
    base = key
    suffix = 2
    while key in used_keys:
        key = f"{base}{chr(96 + suffix)}"
        suffix += 1
    used_keys.add(key)

    typ = publication_type(record)
    if typ in {"conference or workshop paper", "preprint"}:
        entry_type = "inproceedings" if typ == "conference or workshop paper" else "misc"
    elif typ == "online resource":
        entry_type = "misc"
    else:
        entry_type = "article"

    fields = []
    if authors:
        fields.append(("author", " and ".join(authors)))
    fields.append(("title", record.get("title") or record["raw_reference"]))
    fields.append(("year", record.get("year") or ""))
    venue = record.get("venue")
    if venue:
        fields.append(("journal" if entry_type == "article" else "booktitle", venue))
    for src_key, bib_key in [("volume", "volume"), ("issue", "number"), ("pages", "pages")]:
        if record.get(src_key):
            fields.append((bib_key, record[src_key]))
    if record.get("article_number") and not record.get("pages"):
        fields.append(("pages", record["article_number"]))
    if record.get("doi"):
        fields.append(("doi", record["doi"]))
    if record.get("url"):
        fields.append(("url", record["url"]))
    fields.append(("note", f"Manuscript reference [{record['ref_id']}]"))

    body = ",\n".join(f"  {k} = {{{bib_escape(v)}}}" for k, v in fields if v not in {None, ""})
    return key, f"@{entry_type}{{{key},\n{body}\n}}"


def write_csv(records: list[dict], path: Path) -> None:
    fields = [
        "ref_id", "bibtex_key", "authors", "title", "year", "venue", "publication_type",
        "primary_theme", "primary_theme_label", "secondary_tags", "doi", "url", "raw_reference", "metadata_source",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            row = {k: r.get(k, "") for k in fields}
            row["authors"] = "; ".join(r.get("authors") or [])
            row["secondary_tags"] = "; ".join(r.get("secondary_tags") or [])
            writer.writerow(row)


def plot_charts(records: list[dict], fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    year_counts = Counter(str(r.get("year") or "unknown") for r in records)
    years = sorted(year_counts)
    vals = [year_counts[y] for y in years]
    plt.figure(figsize=(8.2, 4.4))
    plt.bar(years, vals, color="#1F4E79")
    plt.ylabel("Number of references")
    plt.xlabel("Publication year")
    plt.title("Literature catalog by publication year")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(fig_dir / "references_by_year.png", dpi=220)
    plt.savefig(fig_dir / "references_by_year.svg")
    plt.close()

    theme_counts = Counter(r["primary_theme_label"] for r in records)
    labels = sorted(theme_counts, key=theme_counts.get)
    vals = [theme_counts[x] for x in labels]
    plt.figure(figsize=(8.8, 5.0))
    plt.barh(labels, vals, color="#2A9D8F")
    plt.xlabel("Number of references")
    plt.title("Rule-based thematic distribution")
    plt.tight_layout()
    plt.savefig(fig_dir / "references_by_theme.png", dpi=220)
    plt.savefig(fig_dir / "references_by_theme.svg")
    plt.close()

    type_counts = Counter(r["publication_type"] for r in records)
    labels = sorted(type_counts, key=type_counts.get)
    vals = [type_counts[x] for x in labels]
    plt.figure(figsize=(7.4, 4.2))
    plt.barh(labels, vals, color="#D97706")
    plt.xlabel("Number of references")
    plt.title("Publication type distribution")
    plt.tight_layout()
    plt.savefig(fig_dir / "publication_types.png", dpi=220)
    plt.savefig(fig_dir / "publication_types.svg")
    plt.close()


def write_analysis(records: list[dict], out_md: Path, out_zh: Path, data_dir: Path) -> None:
    year_counts = Counter(str(r.get("year") or "unknown") for r in records)
    theme_counts = Counter(r["primary_theme_label"] for r in records)
    type_counts = Counter(r["publication_type"] for r in records)
    venue_counts = Counter((r.get("venue") or "Unknown") for r in records)
    doi_count = sum(1 for r in records if r.get("doi"))
    url_count = sum(1 for r in records if r.get("url"))

    def write_rows(counter: Counter, path: Path, key_name: str) -> None:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow([key_name, "count"])
            for k, v in sorted(counter.items()):
                w.writerow([k, v])

    write_rows(year_counts, data_dir / "references_by_year.csv", "year")
    write_rows(theme_counts, data_dir / "references_by_theme.csv", "theme")
    write_rows(type_counts, data_dir / "references_by_publication_type.csv", "publication_type")
    write_rows(venue_counts, data_dir / "references_by_venue.csv", "venue")

    def md_table(counter: Counter, n: int | None = None) -> str:
        items = counter.most_common(n)
        return "\n".join(f"| {k} | {v} |" for k, v in items)

    top_years = sorted(year_counts.items())
    latest_year = max(int(y) for y in year_counts if y.isdigit())
    recent_count = sum(v for y, v in year_counts.items() if y.isdigit() and int(y) >= 2024)

    en = f"""# Literature analysis

This analysis summarizes the 118 references extracted from `蒸馏与轻量化综述_ASOC投稿版_20261212.docx`. Thematic assignment is rule-based and intended as a lightweight navigation aid rather than a replacement for the paper's manual taxonomy.

## Coverage

- Total references: **{len(records)}**
- References with DOI: **{doi_count}**
- References with any URL: **{url_count}**
- Publication years represented: **{min(int(y) for y in year_counts if y.isdigit())}–{latest_year}**
- References published in 2024 or later: **{recent_count}** ({recent_count / len(records):.1%})

## Publication type

| Publication type | Count |
| --- | ---: |
{md_table(type_counts)}

## Thematic distribution

| Theme | Count |
| --- | ---: |
{md_table(theme_counts)}

## Publication-year distribution

| Year | Count |
| --- | ---: |
{chr(10).join(f'| {y} | {c} |' for y, c in top_years)}

## Most frequent venues

| Venue | Count |
| --- | ---: |
{md_table(venue_counts, 15)}

## Interpretation

1. The catalog is strongly recent: {recent_count} of {len(records)} references date from 2024 or later, matching the manuscript's focus on current deployment-oriented audio deepfake detection.
2. The largest technical cluster is Route 1, covering lightweight architectures, efficient sequence models, parameter-efficient SSL use, edge/browser deployment, and real-time applications.
3. Knowledge distillation forms a substantial second cluster, including output, feature, self-, multi-teacher, online, and task-aware distillation. Several entries overlap with compression because pruning or low-rank adaptation is jointly optimized with distillation.
4. The compression cluster is broader than model compression alone: it includes dataset pruning, early exit, layer truncation, information bottlenecks, PCA/representation analysis, neural stitching, and evidence-subspace diagnostics.
5. Benchmark and protocol papers remain essential because cost-aware comparisons are only interpretable when corpus exposure, train/test separation, EER/min-tDCF, input duration, batch size, and timing boundaries are explicit.

## Files

- `../literature_catalog.csv`: spreadsheet-friendly catalog.
- `../literature_catalog.json`: machine-readable catalog.
- `../references.bib`: BibTeX entries with readable author-year keys; each entry records its manuscript number in `note`.
- `figures/references_by_year.png`, `figures/references_by_theme.png`, `figures/publication_types.png`: visual summaries.
"""
    out_md.write_text(en, encoding="utf-8")

    zh = f"""# 文献目录简要分析（中文摘要）

本目录从 `蒸馏与轻量化综述_ASOC投稿版_20261212.docx` 提取 **{len(records)} 条参考文献**。主题分类是按规则自动整理的导航标签，不能替代论文正文中的手工分类。

## 覆盖情况

- 文献总数：**{len(records)}**
- 带 DOI：**{doi_count}** 条
- 带任意 URL：**{url_count}** 条
- 年份范围：**{min(int(y) for y in year_counts if y.isdigit())}–{latest_year}**
- 2024 年及以后：**{recent_count}** 条（{recent_count / len(records):.1%}）

## 主题分布

| 主题 | 数量 |
| --- | ---: |
{md_table(theme_counts)}

## 初步观察

1. 文献整体非常新，2024 年及以后的文献占 {recent_count / len(records):.1%}，适合支撑面向当前部署需求的综述。
2. Route 1（轻量化架构与部署）数量最多，覆盖紧凑模型、Mamba/Conformer 高效序列建模、参数高效 SSL 适配、浏览器/边缘端与实时应用。
3. Route 2（知识蒸馏）是第二大技术主题，覆盖输出蒸馏、特征蒸馏、自蒸馏、多教师、在线蒸馏与任务感知联合压缩。
4. Route 3 不只包括剪枝和量化，还包括早退、层截断、信息瓶颈、PCA/表示分析、神经拼接和证据子空间诊断。
5. 基准与协议文献虽然数量不多，但对公平比较至关重要；引用时建议同时核对训练/测试语料暴露、EER/min-tDCF、输入时长、批大小和计时边界。

详细英文分析见 `literature_analysis.md`。
"""
    out_zh.write_text(zh, encoding="utf-8")


def build(args) -> None:
    repo = Path(__file__).resolve().parents[1]
    data_dir = repo / "data"
    analysis_dir = repo / "analysis"
    data_dir.mkdir(exist_ok=True)
    analysis_dir.mkdir(exist_ok=True)

    extracted_json = data_dir / "extracted_references.json"
    if args.docx and Path(args.docx).exists():
        refs = extract_references_from_docx(Path(args.docx))
    elif extracted_json.exists():
        refs = json.loads(extracted_json.read_text(encoding="utf-8"))["references"]
    else:
        raise FileNotFoundError("No DOCX supplied and data/extracted_references.json does not exist")
    if len(refs) != 118:
        raise ValueError(f"Expected 118 references, got {len(refs)}")

    extracted_json.write_text(json.dumps({"source": str(args.docx or "embedded extracted references"), "count": len(refs), "references": refs}, ensure_ascii=False, indent=2), encoding="utf-8")
    (data_dir / "extracted_references.txt").write_text("\n\n".join(f"[{i}] {r}" for i, r in enumerate(refs, 1)) + "\n", encoding="utf-8")

    local_meta = {}
    if args.local_cache and Path(args.local_cache).exists():
        raw_cache = json.loads(Path(args.local_cache).read_text(encoding="utf-8"))
        for key, entry in raw_cache.items():
            if key.startswith("doi:"):
                local_meta[key[4:].lower()] = norm_local_cache_entry(entry, key[4:].lower())

    meta_path = data_dir / "crossref_metadata.json"
    project_meta = {}
    if meta_path.exists():
        project_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    dois = {extract_doi(r) for r in refs}
    dois.discard(None)
    metadata = {}
    fetch_errors = {}
    for doi in sorted(dois):
        if doi in project_meta:
            metadata[doi] = project_meta[doi]
        elif doi in local_meta:
            metadata[doi] = local_meta[doi]

    missing = [doi for doi in sorted(dois) if doi not in metadata]
    for idx, doi in enumerate(missing, 1):
        try:
            print(f"Fetching Crossref metadata {idx}/{len(missing)}: {doi}")
            metadata[doi] = fetch_crossref(doi, args.mailto)
        except Exception as exc:  # noqa: BLE001 - record and continue with fallback
            fetch_errors[doi] = f"{type(exc).__name__}: {exc}"
        time.sleep(args.delay)

    metadata = {k: v for k, v in metadata.items() if v}
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    if fetch_errors:
        (data_dir / "crossref_fetch_errors.json").write_text(json.dumps(fetch_errors, ensure_ascii=False, indent=2), encoding="utf-8")

    records = []
    used_keys: set[str] = set()
    bib_entries = []
    for ref_id, raw in enumerate(refs, 1):
        doi = extract_doi(raw)
        if ref_id in MANUAL_METADATA:
            meta = dict(MANUAL_METADATA[ref_id])
            meta.setdefault("url", extract_url(raw))
            meta.setdefault("metadata_source", "manual curation for non-DOI reference")
        elif doi and doi in metadata:
            meta = dict(metadata[doi])
        else:
            meta = fallback_metadata(ref_id, raw)
        meta["doi"] = doi
        meta["url"] = meta.get("url") or extract_url(raw)
        meta["ref_id"] = ref_id
        meta["raw_reference"] = raw
        meta["publication_type"] = publication_type(meta)
        key, label = theme_for(ref_id)
        meta["primary_theme"] = key
        meta["primary_theme_label"] = label
        meta["secondary_tags"] = secondary_tags(meta)
        bib_key, bib = make_bib(meta, used_keys)
        meta["bibtex_key"] = bib_key
        bib_entries.append(bib)
        records.append(meta)

    (repo / "literature_catalog.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(records, repo / "literature_catalog.csv")
    (repo / "references.bib").write_text("\n\n".join(bib_entries) + "\n", encoding="utf-8")
    write_analysis(records, analysis_dir / "literature_analysis.md", analysis_dir / "literature_analysis_zh.md", analysis_dir)
    plot_charts(records, analysis_dir / "figures")

    summary = {
        "records": len(records),
        "doi": sum(1 for r in records if r.get("doi")),
        "url": sum(1 for r in records if r.get("url")),
        "fetch_errors": len(fetch_errors),
        "themes": Counter(r["primary_theme_label"] for r in records),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=dict))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docx", default=None, help="Optional manuscript DOCX used to refresh extracted references")
    parser.add_argument("--local-cache", default=None, help="Optional local bibliography-cache.json")
    parser.add_argument("--mailto", default="100252520+21Q017@users.noreply.github.com")
    parser.add_argument("--delay", type=float, default=0.15)
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
