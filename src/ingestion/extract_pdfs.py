from __future__ import annotations
 
import csv
import hashlib
import json
import re
from pathlib import Path
 
import pymupdf
 
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDF_DIR = PROJECT_ROOT / "data" / "raw_pdfs"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PAGES_JSONL = PROCESSED_DIR / "pages.jsonl"
REPORT_CSV = PROCESSED_DIR / "extraction_report.csv"
 
 
def short_file_hash(path: Path) -> str:
    """Return a stable 12-character identifier based on PDF contents."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:12]
 
 
def clean_page_text(text: str) -> str:
    """Apply conservative cleanup without deleting scientific content."""
    text = text.replace("\x00", "").replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_page_text_two_columns(page):
    """
    Extract text from a two-column PDF page.
    Read the left column first, followed by the right column.
    """
    blocks = page.get_text("blocks")

    page_width = page.rect.width
    midpoint = page_width / 2

    left_blocks = []
    right_blocks = []

    for block in blocks:
        x0, y0, x1, y1, text = block[:5]

        if not text.strip():
            continue

        if x0 < midpoint:
            left_blocks.append((y0, text))
        else:
            right_blocks.append((y0, text))

    # Sort each column from top to bottom
    left_blocks.sort(key=lambda item: item[0])
    right_blocks.sort(key=lambda item: item[0])

    # Read left column completely, then right column
    ordered_blocks = left_blocks + right_blocks

    return "\n\n".join(
        text.strip() for _, text in ordered_blocks
    )

 
def extract_one_pdf(pdf_path: Path) -> tuple[list[dict], dict]:
    document_id = short_file_hash(pdf_path)
    page_records = []
 
    with pymupdf.open(pdf_path) as pdf:
        if pdf.needs_pass:
            raise ValueError("Password-protected PDF; use an accessible copy for this stage.")
 
        metadata = pdf.metadata or {}
        page_count = pdf.page_count
        pages_with_text = 0
        total_chars = 0
 
        for page_index in range(page_count):
            page = pdf.load_page(page_index)
            page_text = clean_page_text(extract_page_text_two_columns(page))
 
            if len(page_text) >= 50:
                pages_with_text += 1
            total_chars += len(page_text)
 
            page_records.append({
                "document_id": document_id,
                "source_file": pdf_path.name,
                "pdf_title": metadata.get("title") or "",
                "pdf_author": metadata.get("author") or "",
                "page_number": page_index + 1,
                "page_count": page_count,
                "text": page_text,
                "char_count": len(page_text),
            })
 
    # A heuristic only: low text can indicate a scan or extraction problem.
    likely_problem = pages_with_text == 0 or (
        page_count >= 4 and pages_with_text < max(2, page_count // 4)
    )
    status = (
        "CHECK - low extracted text; possible scanned/image-only pages"
        if likely_problem else "OK"
    )
 
    report = {
        "source_file": pdf_path.name,
        "document_id": document_id,
        "pdf_title": metadata.get("title") or "",
        "page_count": page_count,
        "pages_with_text": pages_with_text,
        "total_chars": total_chars,
        "status": status,
        "error": "",
    }
    return page_records, report
 
 
def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
 
    if not pdf_files:
        print(f"No PDF files found in: {PDF_DIR}")
        print("Place a few PDF papers in data/raw_pdfs/ and run again.")
        return
 
    report_rows = []
    total_pages_written = 0
 
    with PAGES_JSONL.open("w", encoding="utf-8") as pages_output:
        for pdf_path in pdf_files:
            try:
                page_records, report = extract_one_pdf(pdf_path)
                for record in page_records:
                    pages_output.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_pages_written += len(page_records)
                report_rows.append(report)
                print(
                    f"Processed {pdf_path.name}: {report['page_count']} pages, "
                    f"{report['total_chars']} characters - {report['status']}"
                )
            except Exception as error:
                report_rows.append({
                    "source_file": pdf_path.name,
                    "document_id": "",
                    "pdf_title": "",
                    "page_count": "",
                    "pages_with_text": 0,
                    "total_chars": 0,
                    "status": "ERROR",
                    "error": str(error),
                })
                print(f"ERROR processing {pdf_path.name}: {error}")
 
    fieldnames = [
        "source_file", "document_id", "pdf_title", "page_count",
        "pages_with_text", "total_chars", "status", "error"
    ]
    with REPORT_CSV.open("w", newline="", encoding="utf-8") as report_output:
        writer = csv.DictWriter(report_output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report_rows)

    successful = sum(1 for row in report_rows if row["status"] != "ERROR")
    print("\nIngestion finished.")
    print(f"PDF files found: {len(pdf_files)}")
    print(f"PDFs opened successfully: {successful}")
    print(f"Page records written: {total_pages_written}")
    print(f"Page data: {PAGES_JSONL}")
    print(f"Report: {REPORT_CSV}")
 
 
if __name__ == "__main__":
    main()

