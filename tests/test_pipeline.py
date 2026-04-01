from __future__ import annotations

from pathlib import Path
import unittest

from src.pipeline import run_pipeline


class TicketClassificationPipelineTestCase(unittest.TestCase):
    def test_pipeline_outputs_expected_contract(self) -> None:
        result = run_pipeline(Path(__file__).resolve().parents[1])
        self.assertIn("selected_model", result)
        self.assertIn("candidate_results", result)
        self.assertIn("selected_model_macro_f1", result)
        self.assertGreater(result["dataset_rows"], 100)
        self.assertGreaterEqual(result["selected_model_macro_f1"], 0.9)


if __name__ == "__main__":
    unittest.main()
