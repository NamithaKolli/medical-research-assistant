# Medical Research Assistant

A Retrieval-Augmented Generation (RAG) based research assistant designed to help users explore and retrieve information from medical research papers.

The project focuses on building a document-processing and semantic retrieval pipeline that transforms unstructured medical research PDFs into searchable vector representations.

## Problem Statement

Medical research is distributed across numerous research papers, making it difficult to locate relevant information efficiently and connect findings across publications.

This project aims to simplify research exploration by building a system that can process medical research documents, retrieve relevant passages based on semantic similarity, and eventually generate context-aware answers grounded in the source papers.

## Project Objectives

- Extract structured text and metadata from medical research PDFs.
- Split extracted text into manageable, token-aware chunks.
- Generate dense vector embeddings for semantic representation.
- Retrieve relevant research passages using vector similarity.
- Build a RAG pipeline to generate answers grounded in retrieved research content.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| PDF Processing | PyMuPDF |
| Text Processing | Python |
| Tokenization | Hugging Face Transformers |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Numerical Computation | NumPy |
| Testing | unittest |
| Version Control | Git and GitHub |

## Project Pipeline

```text
Research Papers (PDFs)
        |
        v
   PDF Extraction
        |
        v
  Page-level Text
     (pages.jsonl)
        |
        v
   Text Chunking
        |
        v
   chunks.jsonl
        |
        v
 Embedding Generation
        |
        v
   embeddings.npy
        |
        v
  Semantic Retrieval
        |
        v
 Context-aware Answer Generation
```

## Current Implementation

### Step 1: PDF Extraction

- Extracted text from five medical research papers focused on Type 2 diabetes.
- Preserved page-level information and document metadata.
- Stored extracted content in JSONL format.
- Generated an extraction report.

### Step 2: Token-aware Text Chunking

- Implemented token-based chunking using the embedding model's tokenizer.
- Configured a maximum chunk size of 220 tokens with an overlap of 35 tokens.
- Preserved document identifiers, source filenames, page numbers and character offsets.
- Added validation to ensure chunks remain within the configured token limit.

### Step 3: Embedding Generation

- Used `sentence-transformers/all-MiniLM-L6-v2` to generate dense vector embeddings.
- Generated 384-dimensional embeddings using CPU execution.
- Used normalized embeddings for cosine-similarity-based retrieval.
- Stored embeddings separately from their corresponding metadata.
- Added validation for embedding dimensions, finite values, vector normalization and metadata alignment.

### Upcoming Steps

- Implement vector similarity search.
- Build a retrieval pipeline to identify relevant research passages.
- Integrate a language model for context-grounded answer generation.
- Develop an interface for interacting with the research assistant.
- Evaluate retrieval relevance and answer quality.

## Project Structure

```text
medical-research-assistant/
│
├── data/
│   ├── raw_pdfs/
│   ├── processed/
│   │   ├── pages.jsonl
│   │   ├── chunks.jsonl
│   │   ├── embeddings.npy
│   │   ├── embedding_metadata.jsonl
│   │   ├── embedding_run.json
│   │   └── extraction_report.csv
│   ├── ATTRIBUTION.md
│   ├── README.md
│   └── paper_catalog.csv
│
├── src/
│   ├── ingestion/
│   │   └── extract_pdfs.py
│   ├── chunking/
│   │   └── create_chunks.py
│   └── embeddings/
│       ├── check_model.py
│       ├── generate_embeddings.py
│       └── inspect_embeddings.py
│
├── tests/
│   ├── test_chunking.py
│   └── test_embeddings.py
│
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd medical-research-assistant
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify the embedding model

```bash
python -m src.embeddings.check_model
```

### 5. Generate embeddings

```bash
python -m src.embeddings.generate_embeddings
```

### 6. Inspect generated embeddings

```bash
python -m src.embeddings.inspect_embeddings
```

Note: The embedding model is downloaded automatically from Hugging Face on its first run. Internet access is required for the initial download.

## Running Tests

Run the complete unit test suite:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

The tests cover:

- Empty and short text handling.
- Token-aware chunk generation.
- Chunk overlap and offset validation.
- Invalid chunking configurations.
- JSONL record validation.
- Embedding matrix dimensions.
- Metadata and vector alignment.
- Finite embedding values and unit-vector normalization.

## Research Data and Attribution

This project currently uses five open-access research papers related to diabetes prediction and machine learning.

The original papers and processed research data are accompanied by licensing and attribution information in [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md).

Individual papers have different reuse conditions. In particular, one paper is licensed under CC BY-NC 4.0, which restricts commercial reuse.

## Project Status

**In Progress**

PDF extraction, token-aware chunking, and embedding generation have been implemented and tested. Semantic retrieval, RAG-based answer generation, and the user interface are planned for subsequent development.

## License

The project's source code and research materials are subject to their respective licensing terms. Refer to `data/ATTRIBUTION.md` for the research-paper licenses and attribution requirements.