import unittest
 
import faiss
import numpy as np
 
from src.retrieval.build_index import validate_inputs
 
 
class TestFaissIndexValidation(unittest.TestCase):
    def setUp(self):
        self.embeddings = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.metadata = [
            {
                "vector_index": i,
                "chunk_id": f"chunk{i}",
                "document_id": "doc1",
                "source_file": "paper1.pdf",
                "page_number": i + 1,
                "text": f"Synthetic test passage {i}",
            }
            for i in range(3)
        ]
        self.run_info = {"embedding_dimension": 3}

    def test_valid_inputs_are_accepted(self):
        rows, dimension = validate_inputs(
            self.embeddings, self.metadata, self.run_info
        )
        self.assertEqual(rows, 3)
        self.assertEqual(dimension, 3)
 
    def test_metadata_count_must_match_vectors(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_inputs(
                self.embeddings, self.metadata[:2], self.run_info
            )
 
    def test_vector_index_must_match_metadata_order(self):
        bad_metadata = [dict(item) for item in self.metadata]
        bad_metadata[1]["vector_index"] = 7
        with self.assertRaisesRegex(ValueError, "continuous"):
            validate_inputs(self.embeddings, bad_metadata, self.run_info)
 
    def test_vectors_must_be_normalized(self):
        bad = self.embeddings.copy()
        bad[0] = [2.0, 0.0, 0.0]
        with self.assertRaisesRegex(ValueError, "not L2-normalized"):
            validate_inputs(bad, self.metadata, self.run_info)
 
    def test_faiss_inner_product_returns_correct_top_id(self):
        index = faiss.IndexFlatIP(3)
        index.add(self.embeddings)
        query = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
        scores, ids = index.search(query, 1)
        self.assertEqual(int(ids[0][0]), 1)
        self.assertAlmostEqual(float(scores[0][0]), 1.0, places=6)
 
 
if __name__ == "__main__":
    unittest.main()
