"""Download FinanceBench dataset and optionally fetch source PDFs."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from rag_engine.config import settings

logger = logging.getLogger(__name__)

FINANCEBENCH_PDF_BASE_URL = (
    "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/"
)


def download_financebench(output_dir: str = "") -> Path:
    """Download FinanceBench from HuggingFace and save as a single JSON file.

    Returns path to the saved file.
    """
    import json

    from datasets import load_dataset

    out = Path(output_dir or settings.eval_data_path)
    out.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading FinanceBench dataset from HuggingFace...")
    ds = load_dataset("PatronusAI/financebench", split="train")

    items = []
    for row in ds:
        # evidence_text may be a list of dicts with 'evidence_text' keys
        raw_evidence = row.get("evidence_text", row.get("evidence", ""))
        if isinstance(raw_evidence, list):
            evidence_text = "\n\n".join(
                e.get("evidence_text", "") for e in raw_evidence if isinstance(e, dict)
            )
        else:
            evidence_text = str(raw_evidence) if raw_evidence else ""

        # source_doc may be nested inside evidence entries
        source_doc = row.get("doc_name", row.get("source_doc", ""))
        if not source_doc and isinstance(raw_evidence, list) and raw_evidence:
            source_doc = raw_evidence[0].get("doc_name", "")
        # Ensure .pdf extension for matching downloaded files
        if source_doc and not source_doc.endswith(".pdf"):
            source_doc = source_doc + ".pdf"

        items.append({
            "question_id": row.get("question_id", row.get("id", "")),
            "question": row.get("question", ""),
            "answer": row.get("answer", ""),
            "evidence_text": evidence_text,
            "company": row.get("company", ""),
            "source_doc": source_doc,
            "doc_type": row.get("doc_type", row.get("filing_type", "")),
        })

    items.sort(key=lambda x: x["question_id"])

    dataset_path = out / "financebench.json"
    dataset_path.write_text(json.dumps(items, indent=2))
    logger.info("Saved %d items to %s", len(items), dataset_path)
    return dataset_path


def download_pdfs(
    output_dir: str = "",
    batch_size: int = 10,
    max_pdfs: int = 0,
) -> Path:
    """Download source PDFs from the FinanceBench GitHub repo.

    Skips already-downloaded files. Downloads in batches to limit concurrent I/O.
    Returns path to the PDF directory.
    """
    import json
    import time
    import urllib.request
    from urllib.error import URLError

    data_dir = Path(output_dir or settings.eval_data_path)
    dataset_path = data_dir / "financebench.json"
    if not dataset_path.exists():
        logger.error("Dataset not found at %s. Run download first.", dataset_path)
        raise FileNotFoundError(dataset_path)

    pdf_dir = data_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    items = json.loads(dataset_path.read_text())
    # Get unique source docs
    doc_names: list[str] = []
    seen: set[str] = set()
    for item in items:
        doc = item.get("source_doc", "")
        if doc and doc not in seen:
            doc_names.append(doc)
            seen.add(doc)

    if max_pdfs > 0:
        doc_names = doc_names[:max_pdfs]

    logger.info("Found %d unique PDFs to download", len(doc_names))

    downloaded = 0
    skipped = 0
    failed = 0

    for batch_start in range(0, len(doc_names), batch_size):
        batch = doc_names[batch_start : batch_start + batch_size]
        logger.info(
            "Downloading batch %d-%d of %d",
            batch_start + 1,
            min(batch_start + len(batch), len(doc_names)),
            len(doc_names),
        )

        for doc_name in batch:
            pdf_path = pdf_dir / doc_name
            if pdf_path.exists():
                skipped += 1
                continue

            url = FINANCEBENCH_PDF_BASE_URL + doc_name
            try:
                urllib.request.urlretrieve(url, pdf_path)  # noqa: S310
                downloaded += 1
                logger.info("Downloaded: %s", doc_name)
            except (URLError, OSError) as e:
                failed += 1
                logger.warning("Failed to download %s: %s", doc_name, e)

        # Brief pause between batches to be polite
        if batch_start + batch_size < len(doc_names):
            time.sleep(1)

    logger.info(
        "PDF download complete: %d downloaded, %d skipped, %d failed",
        downloaded,
        skipped,
        failed,
    )
    return pdf_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download FinanceBench dataset")
    parser.add_argument(
        "--with-pdfs",
        action="store_true",
        help="Also download source PDF files",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of PDFs to download per batch (default: 10)",
    )
    parser.add_argument(
        "--max-pdfs",
        type=int,
        default=0,
        help="Limit number of PDFs to download (0 = all)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Output directory (default: from config)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    download_financebench(output_dir=args.output_dir)
    if args.with_pdfs:
        download_pdfs(
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            max_pdfs=args.max_pdfs,
        )
