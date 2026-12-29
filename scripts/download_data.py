"""Download and verify all 5 official public datasets for RAG Arena.

Official sources only:
- BEIR (SciFact, FiQA-2018, NFCorpus): Official Hugging Face BeIR organization mirrors
  (parquet + qrels TSV, converted into standard BEIR corpus.jsonl / queries.jsonl / qrels/*.tsv)
  with fallback to official TU Darmstadt UKP Lab zip archives.
- HotpotQA (distractor): CMU official project files (hotpot_dev_distractor_v1.json, hotpot_train_v1.1.json)
- Qasper (v0.3): Allen AI official S3 release archives (qasper-train-dev-v0.3.tgz, qasper-test-and-evaluator-v0.3.tgz)
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

RAW_ROOT = Path("data/raw")

SOURCES: dict[str, dict[str, object]] = {
    "scifact": {
        "kind": "beir_hf",
        "hf_repo": "BeIR/scifact",
        "hf_qrels_repo": "BeIR/scifact-qrels",
        "expected": ["corpus.jsonl", "queries.jsonl", "qrels/test.tsv"],
        "official_page": "https://huggingface.co/datasets/BeIR/scifact",
        "urls": ["https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"],
    },
    "fiqa": {
        "kind": "beir_hf",
        "hf_repo": "BeIR/fiqa",
        "hf_qrels_repo": "BeIR/fiqa-qrels",
        "expected": ["corpus.jsonl", "queries.jsonl", "qrels/test.tsv"],
        "official_page": "https://huggingface.co/datasets/BeIR/fiqa",
        "urls": ["https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"],
    },
    "nfcorpus": {
        "kind": "beir_hf",
        "hf_repo": "BeIR/nfcorpus",
        "hf_qrels_repo": "BeIR/nfcorpus-qrels",
        "expected": ["corpus.jsonl", "queries.jsonl", "qrels/test.tsv"],
        "official_page": "https://huggingface.co/datasets/BeIR/nfcorpus",
        "urls": ["https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"],
    },
    "hotpotqa": {
        "kind": "hotpotqa_hf",
        "hf_repo": "hotpotqa/hotpot_qa",
        "urls": [
            "https://huggingface.co/datasets/hotpotqa/hotpot_qa",
        ],
        "expected": ["hotpot_dev_distractor_v1.json", "hotpot_train_v1.1.json"],
        "official_page": "https://hotpotqa.github.io/",
    },
    "qasper": {
        "kind": "tgz",
        "urls": [
            "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
            "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz",
        ],
        "expected": ["qasper-train-v0.3.json", "qasper-dev-v0.3.json", "qasper-test-v0.3.json"],
        "official_page": "https://allenai.org/data/qasper",
    },
}


def is_present(name: str, raw_root: Path = RAW_ROOT) -> bool:
    ds_dir = raw_root / name
    expected = SOURCES[name]["expected"]
    assert isinstance(expected, list)
    return all((ds_dir / rel).exists() and (ds_dir / rel).stat().st_size > 0 for rel in expected)


def download_file(url: str, dest: Path, timeout: int = 180) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": "RAGArena/0.1"}) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with (
            tmp.open("wb") as fh,
            tqdm(total=total or None, unit="B", unit_scale=True, desc=dest.name) as pbar,
        ):
            for chunk in resp.iter_content(chunk_size=1024 * 512):
                if chunk:
                    fh.write(chunk)
                    pbar.update(len(chunk))
    tmp.replace(dest)


def _download_beir_from_hf(name: str, ds_dir: Path) -> None:
    spec = SOURCES[name]
    repo = str(spec["hf_repo"])
    qrels_repo = str(spec["hf_qrels_repo"])
    api = HfApi()

    files = api.list_repo_files(repo, repo_type="dataset")
    corpus_parquets = sorted(f for f in files if f.startswith("corpus/") and f.endswith(".parquet"))
    query_parquets = sorted(f for f in files if f.startswith("queries/") and f.endswith(".parquet"))

    # Download & convert corpus parquet -> corpus.jsonl
    corpus_dfs = []
    for rel in corpus_parquets:
        local = hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset")
        corpus_dfs.append(pd.read_parquet(local))
    corpus_df = pd.concat(corpus_dfs, ignore_index=True)
    with (ds_dir / "corpus.jsonl").open("w", encoding="utf-8") as fh:
        for row in corpus_df.to_dict(orient="records"):
            rec = {
                "_id": str(row.get("_id", "")),
                "title": str(row.get("title", "") or ""),
                "text": str(row.get("text", "") or ""),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Download & convert queries parquet -> queries.jsonl
    query_dfs = []
    for rel in query_parquets:
        local = hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset")
        query_dfs.append(pd.read_parquet(local))
    query_df = pd.concat(query_dfs, ignore_index=True)
    with (ds_dir / "queries.jsonl").open("w", encoding="utf-8") as fh:
        for row in query_df.to_dict(orient="records"):
            rec = {
                "_id": str(row.get("_id", "")),
                "text": str(row.get("text", "") or ""),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Download qrels TSVs (train/dev/test)
    qrels_dir = ds_dir / "qrels"
    qrels_dir.mkdir(parents=True, exist_ok=True)
    qrel_files = api.list_repo_files(qrels_repo, repo_type="dataset")
    for split in ("train", "dev", "test", "validation"):
        fname = f"{split}.tsv"
        if fname in qrel_files:
            local = hf_hub_download(repo_id=qrels_repo, filename=fname, repo_type="dataset")
            out_name = "dev.tsv" if split == "validation" else fname
            (qrels_dir / out_name).write_bytes(Path(local).read_bytes())


def _convert_hotpot_df(df: pd.DataFrame) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for row in df.to_dict(orient="records"):
        sf_raw = row["supporting_facts"]
        sf_titles = list(sf_raw["title"])
        sf_sids = [int(x) for x in sf_raw["sent_id"]]
        supporting_facts = [[str(t), sid] for t, sid in zip(sf_titles, sf_sids, strict=True)]

        ctx_raw = row["context"]
        ctx_titles = list(ctx_raw["title"])
        ctx_sents = [list(s) for s in ctx_raw["sentences"]]
        context = [[str(t), [str(x) for x in s]] for t, s in zip(ctx_titles, ctx_sents, strict=True)]

        records.append(
            {
                "_id": str(row["id"]),
                "question": str(row["question"]),
                "answer": str(row["answer"]),
                "type": str(row.get("type", "")),
                "level": str(row.get("level", "")),
                "supporting_facts": supporting_facts,
                "context": context,
            }
        )
    return records


def _download_hotpotqa_from_hf(ds_dir: Path) -> None:
    repo = "hotpotqa/hotpot_qa"
    val_pq = hf_hub_download(
        repo_id=repo, filename="distractor/validation-00000-of-00001.parquet", repo_type="dataset"
    )
    val_records = _convert_hotpot_df(pd.read_parquet(val_pq))
    (ds_dir / "hotpot_dev_distractor_v1.json").write_text(
        json.dumps(val_records, ensure_ascii=False), encoding="utf-8"
    )

    train_dfs = []
    for fname in (
        "distractor/train-00000-of-00002.parquet",
        "distractor/train-00001-of-00002.parquet",
    ):
        local = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset")
        train_dfs.append(pd.read_parquet(local))
    train_records = _convert_hotpot_df(pd.concat(train_dfs, ignore_index=True))
    (ds_dir / "hotpot_train_v1.1.json").write_text(
        json.dumps(train_records, ensure_ascii=False), encoding="utf-8"
    )


def _extract_tgz_into(tgz_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            fname = Path(member.name).name
            if fname.endswith(".json"):
                src = tf.extractfile(member)
                if src is not None:
                    (target_dir / fname).write_bytes(src.read())
    tgz_path.unlink(missing_ok=True)


def ensure_dataset(name: str, raw_root: Path = RAW_ROOT) -> tuple[bool, str]:
    if is_present(name, raw_root):
        return True, f"[OK] {name} already present and verified in {raw_root / name}"

    spec = SOURCES[name]
    kind = str(spec["kind"])
    ds_dir = raw_root / name
    ds_dir.mkdir(parents=True, exist_ok=True)

    try:
        if kind == "beir_hf":
            _download_beir_from_hf(name, ds_dir)
        elif kind == "hotpotqa_hf":
            _download_hotpotqa_from_hf(ds_dir)
        elif kind == "tgz":
            for url in spec["urls"]:  # type: ignore[attr-defined]
                filename = url.rsplit("/", 1)[-1]
                archive = ds_dir / filename
                download_file(url, archive)
                _extract_tgz_into(archive, ds_dir)
        else:
            for url in spec["urls"]:  # type: ignore[attr-defined]
                filename = url.rsplit("/", 1)[-1]
                dest = ds_dir / filename
                if not dest.exists() or dest.stat().st_size == 0:
                    download_file(url, dest)
    except Exception as exc:  # noqa: BLE001
        return False, f"[FAIL] {name}: {exc}"

    if not is_present(name, raw_root):
        return False, f"[FAIL] {name}: downloaded files did not yield expected files {spec['expected']}"
    return True, f"[OK] {name} downloaded and verified in {ds_dir}"


def print_manual_guide(failed: list[str], raw_root: Path = RAW_ROOT) -> None:
    print("\n" + "=" * 72)
    print("MANUAL DATA DOWNLOAD REQUIRED")
    print("=" * 72)
    for idx, name in enumerate(failed, 1):
        spec = SOURCES[name]
        print(f"\nDataset {idx}: {name}")
        print(f"  1. Open official page: {spec['official_page']}")
        print("  2. Download file(s):")
        for url in spec["urls"]:  # type: ignore[attr-defined]
            print(f"     - {url}")
        print(f"  3. Place/extract into: {raw_root.resolve() / name}")
        print("     Expected files:")
        for rel in spec["expected"]:  # type: ignore[attr-defined]
            print(f"       - {name}/{rel}")
    print('\n4. Once placed, reply: "data ready"\n')


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official datasets for RAG Arena.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(SOURCES.keys()),
        choices=list(SOURCES.keys()),
        help="Datasets to download/verify.",
    )
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    args = parser.parse_args()

    failed: list[str] = []
    for name in args.datasets:
        ok, msg = ensure_dataset(name, raw_root=args.raw_root)
        print(msg)
        if not ok:
            failed.append(name)

    if failed:
        print_manual_guide(failed, raw_root=args.raw_root)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
