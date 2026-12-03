import io
import unittest
from app import app

class ApiSmokeTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_homepage(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"BridgeGuard", response.data)

    def test_health_shape(self):
        response = self.client.get("/health")
        self.assertIn(response.status_code, (200, 503))
        self.assertIn("model_loaded", response.get_json())

    def test_predict_requires_image(self):
        response = self.client.post("/predict", data={})
        # If model is absent, readiness check is returned first (503).
        self.assertIn(response.status_code, (400, 503))

if __name__ == "__main__":
    unittest.main()
