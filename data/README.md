# Data Directory

This directory contains the research papers and processed
artifacts used by the Medical Research Assistant.

## raw_pdfs/
Original research papers used as source documents.

## processed/

- pages.jsonl: Extracted page-level text and metadata.
- chunks.jsonl: Token-aware text chunks.
- embeddings.npy: Normalized 384-dimensional embeddings.
- embedding_metadata.jsonl: Metadata aligned with embedding vectors.
- embedding_run.json: Embedding model and generation configuration.
- extraction_report.csv: PDF extraction summary.

See ATTRIBUTION.md for research paper licensing information.