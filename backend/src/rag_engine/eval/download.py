"""Download FinanceBench dataset and split into dev/test sets."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from rag_engine.config import settings

logger = logging.getLogger(__name__)


def download_financebench(output_dir: str = "") -> tuple[Path, Path]:
    """Download FinanceBench from HuggingFace and split into dev/test sets.

    The split is deterministic: sort by question_id, then alternate dev/test.
    Returns paths to (dev_file, test_file).
    """
    from datasets import load_dataset

    out = Path(output_dir or settings.eval_data_path)
    out.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading FinanceBench dataset from HuggingFace...")
    ds = load_dataset("PatronusAI/financebench", split="train")

    items = []
    for row in ds:
        items.append({
            "question_id": row.get("question_id", row.get("id", "")),
            "question": row.get("question", ""),
            "answer": row.get("answer", ""),
            "evidence_text": row.get("evidence_text", row.get("evidence", "")),
            "company": row.get("company", ""),
            "source_doc": row.get("doc_name", row.get("source_doc", "")),
            "doc_type": row.get("doc_type", row.get("filing_type", "")),
        })

    # Deterministic sort + alternating split
    items.sort(key=lambda x: x["question_id"])

    dev_items = [item for i, item in enumerate(items) if i % 2 == 0]
    test_items = [item for i, item in enumerate(items) if i % 2 == 1]

    dev_path = out / "financebench_dev.json"
    test_path = out / "financebench_test.json"

    dev_path.write_text(json.dumps(dev_items, indent=2))
    test_path.write_text(json.dumps(test_items, indent=2))

    logger.info(
        "Saved %d dev items to %s, %d test items to %s",
        len(dev_items), dev_path, len(test_items), test_path,
    )
    return dev_path, test_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    download_financebench()
