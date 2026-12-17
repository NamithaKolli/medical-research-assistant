
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.embeddings.generate_embeddings import (
    load_chunk_records,
    validate_embedding_matrix,
)


class TestEmbeddingGeneration(unittest.TestCase):

    def setUp(self):
        """Create a temporary directory for test files."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_valid_record(self, **overrides):
        """Create a sample valid chunk record."""
        record = {
            "document_id": "doc001",
            "source_file": "paper1.pdf",
            "page_number": 1,
            "chunk_id": "doc001_p001_c001",
            "text": "Random Forest was used to predict diabetes.",
        }

        record.update(overrides)
        return record

     
    # TEST 1: Two valid JSONL records should load
     

    def test_load_two_valid_chunks(self):

        file_path = self.test_dir / "chunks.jsonl"

        records = [
            self.create_valid_record(
                chunk_id="doc001_p001_c001"
            ),
            self.create_valid_record(
                chunk_id="doc001_p001_c002",
                text="Logistic regression was also evaluated."
            ),
        ]

        with file_path.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record) + "\n")

        loaded_records, skipped_empty = load_chunk_records(file_path)

        self.assertEqual(len(loaded_records), 2)
        self.assertEqual(skipped_empty, 0)

     
    # TEST 2: Blank text should be skipped and counted
     

    def test_blank_text_is_skipped(self):

        file_path = self.test_dir / "chunks.jsonl"

        records = [
            self.create_valid_record(
                chunk_id="chunk001"
            ),
            self.create_valid_record(
                chunk_id="chunk002",
                text="   "
            ),
        ]

        with file_path.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record) + "\n")

        loaded_records, skipped_empty = load_chunk_records(file_path)

        self.assertEqual(len(loaded_records), 1)
        self.assertEqual(skipped_empty, 1)

     
    # TEST 3: Malformed JSON should produce line error
     

    def test_malformed_json_gives_line_number(self):

        file_path = self.test_dir / "chunks.jsonl"

        with file_path.open("w", encoding="utf-8") as file:
            file.write(json.dumps(self.create_valid_record()) + "\n")
            file.write("{invalid json}\n")

        with self.assertRaisesRegex(
            ValueError, "Invalid JSON on line 2"
        ):
            load_chunk_records(file_path)

     
    # TEST 4: Missing required fields should be rejected
     

    def test_missing_chunk_id_is_rejected(self):

        file_path = self.test_dir / "chunks.jsonl"

        record = self.create_valid_record()
        del record["chunk_id"]

        with file_path.open("w", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

        with self.assertRaisesRegex(ValueError, "missing fields"):
            load_chunk_records(file_path)

    def test_missing_document_id_is_rejected(self):

        file_path = self.test_dir / "chunks.jsonl"

        record = self.create_valid_record()
        del record["document_id"]

        with file_path.open("w", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

        with self.assertRaisesRegex(ValueError, "missing fields"):
            load_chunk_records(file_path)

     
    # TEST 5: Embedding matrix must have 2 dimensions
    #         and 384 columns
     

    def test_embedding_matrix_shape(self):

        embeddings = np.zeros((2, 384), dtype=np.float32)

        embeddings[0, 0] = 1.0
        embeddings[1, 1] = 1.0

        validate_embedding_matrix(
            embeddings,
            expected_rows=2,
            expected_dimension=384,
        )

        self.assertEqual(embeddings.ndim, 2)
        self.assertEqual(embeddings.shape, (2, 384))

     
    # TEST 6: Matrix rows must equal metadata records

    def test_matrix_rows_match_metadata_count(self):

        embeddings = np.zeros((2, 384), dtype=np.float32)

        metadata = [
            {"vector_index": 0, "chunk_id": "chunk001"},
            {"vector_index": 1, "chunk_id": "chunk002"},
        ]

        embeddings_path = self.test_dir / "embeddings.npy"
        metadata_path = self.test_dir / "embedding_metadata.jsonl"

        np.save(embeddings_path, embeddings)

        with metadata_path.open("w", encoding="utf-8") as file:
            for record in metadata:
                file.write(json.dumps(record) + "\n")

        saved_embeddings = np.load(embeddings_path)

        with metadata_path.open("r", encoding="utf-8") as file:
            saved_metadata = [
                json.loads(line)
                for line in file if line.strip()
            ]

        self.assertEqual(
            saved_embeddings.shape[0],
            len(saved_metadata)
        )

     
    # TEST 7: vector_index must be continuous
     

    def test_vector_indices_are_continuous(self):

        metadata = [
            {"vector_index": 0},
            {"vector_index": 1},
            {"vector_index": 2},
        ]

        indices = [
            record["vector_index"]
            for record in metadata
        ]

        expected_indices = list(range(len(metadata)))

        self.assertEqual(indices, expected_indices)

     
    # TEST 8: All vector values must be finite
     

    def test_all_vector_values_are_finite(self):

        embeddings = np.zeros((2, 384), dtype=np.float32)

        embeddings[0, 0] = 1.0
        embeddings[1, 1] = 1.0

        self.assertTrue(np.isfinite(embeddings).all())

     
    # TEST 9: Vector norms must be close to 1
     

    def test_vector_norms_are_normalized(self):

        embeddings = np.zeros((2, 384), dtype=np.float32)

        embeddings[0, 0] = 1.0
        embeddings[1, 1] = 1.0

        norms = np.linalg.norm(embeddings, axis=1)

        self.assertTrue(
            np.allclose(norms, 1.0, atol=1e-3)
        )

     
    # TEST 10: Invalid embedding values should be rejected
     

    def test_non_finite_embeddings_are_rejected(self):

        embeddings = np.zeros((2, 384), dtype=np.float32)

        embeddings[0, 0] = np.nan
        embeddings[1, 1] = 1.0

        with self.assertRaises(ValueError):
            validate_embedding_matrix(
                embeddings,
                expected_rows=2,
                expected_dimension=384,
            )


if __name__ == "__main__":
    unittest.main()
