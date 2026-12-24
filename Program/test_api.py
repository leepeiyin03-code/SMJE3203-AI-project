"""Integration checks for local prediction, real replay data and API boundaries."""

import csv
import http.client
import json
import math
import threading
import unittest

from serve_api import ROOT, MAX_BODY_BYTES, ReplayStore, create_server, predict_worn


class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = ReplayStore()
        cls.server = create_server(port=0, store=cls.store)
        cls.port = cls.server.server_port
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        raw = response.read()
        result = json.loads(raw) if "application/json" in response.getheader("Content-Type", "") and raw else raw
        status, returned_headers = response.status, dict(response.getheaders())
        connection.close()
        return status, result, returned_headers

    def post(self, value, headers=None):
        return self.request("POST", "/api/predict", json.dumps(value), headers or {"Content-Type": "application/json"})

    def test_all_saved_probabilities_match_portable_api_math(self):
        largest = 0
        for window in self.store.windows:
            probability = predict_worn(self.store.model, window["features"])
            self.assertTrue(math.isfinite(probability))
            largest = max(largest, abs(probability - window["probability"]))
        self.assertLess(largest, 1e-10)
        self.assertEqual(len(self.store.windows), 505)

    def test_health_dashboard_and_model(self):
        status, health, headers = self.request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["mode"], "historical-replay")
        self.assertEqual(health["experiments"], 14)
        self.assertEqual(health["windows"], 505)
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        status, dashboard, _ = self.request("GET", "/api/dashboard")
        self.assertEqual(status, 200)
        self.assertEqual(dashboard, self.store.dashboard)
        status, model, _ = self.request("GET", "/api/model")
        self.assertEqual(status, 200)
        self.assertEqual(model["feature_names"], self.store.model["features"])
        self.assertEqual(model["feature_count"], 36)
        self.assertEqual(model["calibration"], "uncalibrated")

    def test_inventory_and_paginated_source_telemetry_preserve_gaps(self):
        status, inventory, _ = self.request("GET", "/api/experiments")
        self.assertEqual(status, 200)
        entries = inventory["experiments"]
        self.assertEqual(len(entries), 14)
        self.assertEqual([entry["experiment_id"] for entry in entries], sorted(self.store.inventory))
        self.assertEqual(sum(entry["reading_count"] for entry in entries), 12522)
        self.assertEqual(sum(entry["window_count"] for entry in entries), 505)
        with (ROOT / "Dataset" / "cleaned" / "cleaned_readings.csv").open(newline="", encoding="utf-8-sig") as source:
            raw = [row for row in csv.DictReader(source) if int(row["experiment_id"]) == 2]
        combined = []
        offset = 0
        while offset is not None:
            status, page, _ = self.request("GET", f"/api/experiments/2/readings?offset={offset}&limit=37")
            self.assertEqual(status, 200)
            self.assertEqual(page["sample_interval_seconds"], .1)
            self.assertEqual(page["total"], len(raw))
            combined.extend(page["readings"])
            offset = page["next_offset"]
        self.assertEqual([row["sample_index"] for row in combined], [int(row["sample_index"]) for row in raw])
        self.assertTrue(any(b["sample_index"] - a["sample_index"] > 1 for a, b in zip(combined, combined[1:])))
        for reading, original in zip(combined, raw, strict=True):
            self.assertAlmostEqual(reading["time_seconds"], int(original["sample_index"]) * .1)
            self.assertEqual(reading["stage"], original["machining_process"])
            self.assertEqual(reading["position"]["x"], float(original["X1_ActualPosition"]))
            self.assertEqual(reading["spindle_current"], float(original["S1_CurrentFeedback"]))
        status, beyond, _ = self.request("GET", "/api/experiments/2/readings?offset=999999&limit=1")
        self.assertEqual(status, 200)
        self.assertEqual(beyond["readings"], [])
        self.assertIsNone(beyond["next_offset"])

    def test_window_filters_and_missing_experiment(self):
        status, payload, _ = self.request("GET", "/api/windows?experiment_id=17&split=test")
        self.assertEqual(status, 200)
        self.assertEqual(len(payload["windows"]), 50)
        self.assertTrue(all(window["experiment_id"] == 17 and window["split"] == "test" for window in payload["windows"]))
        self.assertEqual(self.request("GET", "/api/windows?split=unknown")[0], 400)
        self.assertEqual(self.request("GET", "/api/experiments/99/readings")[0], 404)
        self.assertEqual(self.request("GET", "/api/experiments/4/readings")[0], 404)
        self.assertEqual(self.request("GET", "/api/windows?experiment_id=99")[0], 404)
        for query in ("limit=0", "limit=1001", "limit=foo", "offset=-1", "offset=0.5", "limit=1&limit=2", "unexpected=true"):
            self.assertEqual(self.request("GET", f"/api/experiments/1/readings?{query}")[0], 400, query)

    def test_predict_saved_and_named_feature_inputs(self):
        window = self.store.windows[100]
        status, prediction, _ = self.post({"window_id": window["id"]})
        self.assertEqual(status, 200)
        self.assertAlmostEqual(prediction["probability_worn"], window["probability"], places=12)
        self.assertEqual(prediction["source"], "saved-window")
        self.assertEqual(prediction["predicted_label"], int(window["probability"] >= .5))
        named = dict(zip(self.store.model["features"], window["features"], strict=True))
        status, direct, _ = self.post({"features": named})
        self.assertEqual(status, 200)
        self.assertAlmostEqual(direct["probability_worn"], prediction["probability_worn"], places=12)
        self.assertEqual(direct["source"], "provided-features")
        self.assertNotIn("window_id", direct)

    def test_invalid_prediction_bodies_are_rejected(self):
        names = self.store.model["features"]
        values = self.store.windows[0]["features"]
        valid = dict(zip(names, values, strict=True))
        for value in ({}, [], {"features": []}, {"window_id": 1}, {"window_id": ""},
                      {"features": valid, "window_id": "x"}, {"features": valid, "tool_worn": 1}):
            self.assertEqual(self.post(value)[0], 400, value)
        for invalid in (True, "5", None, float("nan"), float("inf")):
            body = dict(valid)
            body[names[0]] = invalid
            self.assertEqual(self.post({"features": body})[0], 400)
        body = dict(valid)
        body.pop(names[0])
        self.assertEqual(self.post({"features": body})[0], 400)
        body = {**valid, "experiment_id": 17}
        self.assertEqual(self.post({"features": body})[0], 400)
        self.assertEqual(self.post({"window_id": "missing"})[0], 404)
        self.assertEqual(self.request("POST", "/api/predict", '{"window_id":"x","window_id":"y"}', {"Content-Type": "application/json"})[0], 400)
        self.assertEqual(self.request("POST", "/api/predict", "not json", {"Content-Type": "application/json"})[0], 400)
        self.assertEqual(self.request("POST", "/api/predict", "{}", {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("POST", "/api/predict", " " * (MAX_BODY_BYTES + 1), {"Content-Type": "application/json"})[0], 413)

    def test_foreign_origin_host_and_static_traversal(self):
        self.assertEqual(self.request("GET", "/api/health", headers={"Origin": "https://example.com"})[0], 403)
        self.assertEqual(self.request("GET", "/api/health", headers={"Origin": "null"})[0], 403)
        self.assertEqual(self.request("GET", "/api/health", headers={"Host": "attacker.example"})[0], 403)
        self.assertEqual(self.request("GET", "/api/health", headers={"Origin": f"http://localhost:{self.port}"})[0], 200)
        self.assertEqual(self.request("OPTIONS", "/api/predict")[0], 405)
        for path in ("/../Program/train_ann.py", "/%2e%2e/Program/train_ann.py", "/%5c..%5cProgram%5ctrain_ann.py", "/Program/", "/Results/dashboard-data.json"):
            self.assertEqual(self.request("GET", path)[0], 404, path)
        status, html, _ = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"CNC Digital Twin", html)
        self.assertEqual(self.request("GET", "/api/not-a-route")[0], 404)


if __name__ == "__main__":
    unittest.main()
