
from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PAGES_JSONL = PROCESSED_DIR / "pages.jsonl"
CHUNKS_JSONL = PROCESSED_DIR / "chunks.jsonl"

# Token-aware chunking settings
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MAX_TOKENS = 220
OVERLAP_TOKENS = 35


def split_into_chunks(
    text: str,
    tokenizer,
    max_tokens: int = MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[dict]:

    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")

    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("Invalid overlap_tokens")

    text = text.strip()

    if not text:
        return []

    # Tokenize the complete page and obtain character offsets.
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )

    offsets = encoded["offset_mapping"]
    total_tokens = len(offsets)

    # Reserve room for special tokens added by the model.
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    content_limit = max_tokens - special_tokens

    if content_limit <= overlap_tokens:
        raise ValueError("Token limit is too small for the selected overlap.")

    chunks = []
    start_token = 0

    while start_token < total_tokens:

        hard_end_token = min(
            start_token + content_limit,
            total_tokens
        )

        end_token = hard_end_token

        # Prefer paragraph and sentence boundaries.
        if hard_end_token < total_tokens:

            search_from = start_token + int(
                (hard_end_token - start_token) * 0.65
            )

            search_char_start = offsets[search_from][0]
            search_char_end = offsets[hard_end_token - 1][1]

            separators = ("\n\n", "\n", ". ", "? ", "! ")

            possible_ends = []

            for separator in separators:
                position = text.rfind(
                    separator,
                    search_char_start,
                    search_char_end,
                )

                if position != -1:
                    possible_ends.append(
                        position + len(separator)
                    )

            if possible_ends:
                boundary = max(possible_ends)

                # Find the first token after the chosen boundary.
                boundary_token = next(
                    (
                        i for i in range(search_from, hard_end_token)
                        if offsets[i][0] >= boundary
                    ),
                    hard_end_token,
                )

                if boundary_token > search_from:
                    end_token = boundary_token

        # Convert token boundaries back to character boundaries.
        char_start = offsets[start_token][0]
        char_end = offsets[end_token - 1][1]

        # Trim whitespace while preserving original offsets.
        while char_start < char_end and text[char_start].isspace():
            char_start += 1

        while char_end > char_start and text[char_end - 1].isspace():
            char_end -= 1

        chunk_text = text[char_start:char_end]

        if chunk_text:
            actual_token_count = len(
                tokenizer.encode(
                    chunk_text,
                    add_special_tokens=True,
                    truncation=False,
                )
            )

            if actual_token_count > max_tokens:
                raise ValueError(
                    f"Chunk unexpectedly exceeds token limit: "
                    f"{actual_token_count}"
                )

            chunks.append({
                "text": chunk_text,
                "start_char": char_start,
                "end_char": char_end,
                "char_count": len(chunk_text),
                "token_count": actual_token_count,
            })

        if end_token >= total_tokens:
            break

        # Move forward while retaining token overlap.
        start_token = max(
            end_token - overlap_tokens,
            start_token + 1,
        )

    return chunks


def make_page_chunks(
    page_record: dict,
    tokenizer,
) -> list[dict]:

    page_pieces = split_into_chunks(
        page_record.get("text", ""),
        tokenizer,
    )

    output = []

    for chunk_index, piece in enumerate(page_pieces, start=1):

        page_number = int(page_record["page_number"])
        document_id = page_record["document_id"]

        output.append({
            "chunk_id": (
                f"{document_id}_p{page_number:03d}_c{chunk_index:03d}"
            ),
            "document_id": document_id,
            "source_file": page_record["source_file"],
            "paper_title": page_record.get("pdf_title", ""),
            "paper_author": page_record.get("pdf_author", ""),
            "page_number": page_number,
            "chunk_index": chunk_index,
            "start_char": piece["start_char"],
            "end_char": piece["end_char"],
            "char_count": piece["char_count"],
            "embedding_token_count": piece["token_count"],
            "text": piece["text"],
        })

    return output


def main() -> None:

    if not PAGES_JSONL.exists():
        print(f"Input not found: {PAGES_JSONL}")
        print("Run the PDF ingestion step first.")
        return

    print(f"Loading tokenizer: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "A fast tokenizer is required for character offset mapping."
        )

    total_pages = 0
    total_chunks = 0
    empty_pages = 0
    all_token_counts = []

    CHUNKS_JSONL.parent.mkdir(parents=True, exist_ok=True)

    with PAGES_JSONL.open("r", encoding="utf-8") as pages_input, \
            CHUNKS_JSONL.open("w", encoding="utf-8") as chunks_output:

        for line in pages_input:

            if not line.strip():
                continue

            page_record = json.loads(line)
            total_pages += 1

            page_chunks = make_page_chunks(
                page_record,
                tokenizer,
            )

            if not page_chunks:
                empty_pages += 1

            for chunk in page_chunks:

                chunks_output.write(
                    json.dumps(chunk, ensure_ascii=False) + "\n"
                )

                total_chunks += 1
                all_token_counts.append(
                    chunk["embedding_token_count"]
                )

    print("\nChunking finished.")
    print(f"Page records read: {total_pages}")
    print(f"Chunks written: {total_chunks}")
    print(f"Pages with no text: {empty_pages}")

    if all_token_counts:
        print(f"Maximum chunk tokens: {max(all_token_counts)}")
        print(f"Minimum chunk tokens: {min(all_token_counts)}")

    print(f"Maximum allowed tokens: {MAX_TOKENS}")
    print(f"Token overlap: {OVERLAP_TOKENS}")
    print(f"Chunk data: {CHUNKS_JSONL}")


if __name__ == "__main__":
    main()
