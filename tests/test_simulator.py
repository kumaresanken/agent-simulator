import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app import simulator
from app.main import app


class SimulatorLogicTests(unittest.TestCase):
    def test_independent_reviews_tracks_round_number(self):
        state = {
            "product_info": "Product: Demo TV\nPrice: ₹30000\nDescription: A 4K TV",
            "initial_reviews": {},
            "current_reviews": {},
            "final_report": {},
            "round_number": 0,
            "max_rounds": 0,
        }

        with patch("app.simulator.ask_agent", return_value="review text"):
            result = simulator.independent_reviews(state)

        self.assertEqual(result["round_number"], 1)
        self.assertIn("budget_buyer", result["initial_reviews"])

    def test_after_independent_reviews_skips_discussion_when_max_rounds_zero(self):
        state = {
            "product_info": "Product: Demo TV",
            "initial_reviews": {},
            "current_reviews": {},
            "final_report": {},
            "round_number": 0,
            "max_rounds": 0,
        }

        self.assertEqual(simulator.after_independent_reviews(state), "create_report")

    def test_analyse_image_endpoint_accepts_uploaded_file(self):
        client = TestClient(app)
        payload = b"fake-image-bytes"

        with patch("app.main.analyze_all_personas", new_callable=AsyncMock) as mock_analyze:
            mock_analyze.return_value = [{"persona": "customer", "analysis": "looks good"}]

            response = client.post(
                "/analyse-image",
                files={"file": ("product.png", payload, "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [{"persona": "customer", "analysis": "looks good"}])
        mock_analyze.assert_awaited_once_with(payload)


if __name__ == "__main__":
    unittest.main()
