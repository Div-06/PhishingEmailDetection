"""
test_pipeline.py
----------------
Unit and integration tests for Phishing Email Detection System.
Uses Python's built-in unittest framework (zero extra dependencies).
"""

import json
import unittest

from src.preprocessing import preprocess_text, TextPreprocessor
from src.feature_extraction import (
    extract_urls,
    count_urls,
    has_ip_address,
    avg_url_length,
    has_https,
    extract_handcrafted_features,
)
from src.predict import predict_email
from app import app


class TestPhishingDetection(unittest.TestCase):

    def test_preprocessing(self):
        cleaner = TextPreprocessor()
        raw = "URGENT! Verify your bank account immediately at http://192.168.1.1/login"
        cleaned = cleaner.clean(raw)
        self.assertIsInstance(cleaned, str)
        # Phishing signal keywords are preserved
        self.assertTrue("verify" in cleaned or "account" in cleaned or "bank" in cleaned)

    def test_url_extraction(self):
        sample = "Please click http://192.168.1.1/login?token=abc123xyz and check www.google.com/test."
        urls = extract_urls(sample)
        self.assertEqual(len(urls), 2)
        self.assertEqual(urls[0], "http://192.168.1.1/login?token=abc123xyz")
        self.assertEqual(urls[1], "www.google.com/test")
        self.assertEqual(count_urls(sample), 2)
        self.assertEqual(has_ip_address(sample), 1)
        self.assertGreater(avg_url_length(sample), 15)
        self.assertEqual(has_https(sample), 0)

    def test_handcrafted_features(self):
        sample = "URGENT! Your PayPal account suspended: http://bit.ly/xyz123"
        feats = extract_handcrafted_features(sample)
        self.assertGreaterEqual(feats["Urgent Keywords Found"], 2)
        self.assertTrue(feats["URL Shortener Detected"])
        self.assertEqual(feats["Number of URLs"], 1)

    def test_predictions(self):
        phishing_sample = (
            "Your bank account has been suspended due to suspicious activity. "
            "Click here immediately to verify: http://192.168.1.45/login?token=abc123xyz "
            "Failure to act within 24 hours will result in permanent account closure. URGENT!"
        )
        result = predict_email(phishing_sample)
        self.assertEqual(result["label"], "Phishing")
        self.assertEqual(result["prediction"], 1)
        self.assertGreater(result["confidence"], 0.5)

        safe_sample = (
            "Hi Sarah, just a friendly reminder about our team meeting tomorrow at 10 AM. "
            "Please review the attached agenda and come prepared with your project updates."
        )
        result_safe = predict_email(safe_sample)
        self.assertEqual(result_safe["label"], "Safe")
        self.assertEqual(result_safe["prediction"], 0)
        self.assertGreater(result_safe["confidence"], 0.5)

    def test_flask_endpoints(self):
        client = app.test_client()

        # Index page
        r = client.get("/")
        self.assertEqual(r.status_code, 200)

        # Health endpoint
        r = client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["status"], "ok")

        # Prediction JSON
        r = client.post(
            "/predict",
            data=json.dumps({"email_text": "URGENT! Click http://192.168.1.1/login to verify your account"}),
            content_type="application/json",
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["label"], "Phishing")

        # Prediction Form data
        r = client.post(
            "/predict",
            data={"email_text": "Team meeting notes from yesterday's discussion."},
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["label"], "Safe")

        # Too short text returns 400
        r = client.post("/predict", data=json.dumps({"email_text": "hi"}), content_type="application/json")
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main()
