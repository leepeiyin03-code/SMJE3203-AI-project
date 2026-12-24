"""Local, read-only CNC model and historical-replay HTTP API.

Run: python Program/serve_api.py --port 8000
Only the Python standard library is required. See API.md for the contract.
"""

import argparse
import csv
import json
import math
import mimetypes
import re
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent
MAX_BODY_BYTES = 256 * 1024
SAMPLE_INTERVAL = 0.1


class APIError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message
        super().__init__(message)


def sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1 + exponential)


def predict_worn(model, features):
    """Apply the exported scaler and mean the three dense ANN probabilities."""
    if len(features) != len(model["features"]):
        raise ValueError("Incorrect number of features")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) for value in features):
        raise ValueError("Feature values must be finite numbers")
    scaled = [(value - mean) / scale for value, mean, scale in
              zip(features, model["mean"], model["scale"], strict=True)]
    probabilities = []
    for member in model["members"]:
        layer = scaled
        for index, (weights, biases) in enumerate(zip(member["coefs"], member["intercepts"], strict=True)):
            last = index == len(member["coefs"]) - 1
            next_layer = []
            for output, offset in enumerate(biases):
                value = offset + sum(layer[input_] * weights[input_][output] for input_ in range(len(layer)))
                if not math.isfinite(value):
                    raise ValueError("Feature magnitude exceeds the model's numeric range")
                next_layer.append(sigmoid(value) if last else max(0, value))
            layer = next_layer
        probabilities.append(layer[0])
    return sum(probabilities) / len(probabilities)


class ReplayStore:
    """Immutable model and telemetry loaded once; requests never train or write."""
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self.static = (self.root / "Dashboard" / "dist").resolve()
        self.dashboard = json.loads((self.root / "Results" / "dashboard-data.json").read_text(encoding="utf-8"))
        self.model = self.dashboard["model"]
        self.windows = self.dashboard["windows"]
        self.by_window = {row["id"]: row for row in self.windows}
        if len(self.by_window) != len(self.windows):
            raise ValueError("Duplicate model window IDs")
        if not self.model["members"] or len(self.model["features"]) != len(set(self.model["features"])):
            raise ValueError("Missing members or duplicate model features")
        if not all(math.isfinite(x) and x > 0 for x in self.model["scale"]):
            raise ValueError("Invalid exported scaler")
        # Fail startup if a model export and its saved predictions disagree.
        if any(abs(predict_worn(self.model, window["features"]) - window["probability"]) > 1e-10
               for window in self.windows):
            raise ValueError("Portable API predictions disagree with the saved model")
        self.readings = defaultdict(list)
        self.inventory = {}
        with (self.root / "Dataset" / "cleaned" / "cleaned_readings.csv").open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                experiment = int(row["experiment_id"])
                index = int(row["sample_index"])
                reading = {
                    "sample_index": index, "time_seconds": round(index * SAMPLE_INTERVAL, 10),
                    "stage": row["machining_process"],
                    "position": {axis: float(row[f"{axis.upper()}1_ActualPosition"]) for axis in ("x", "y", "z")},
                    "spindle_velocity": float(row["S1_ActualVelocity"]),
                    "spindle_current": float(row["S1_CurrentFeedback"]),
                    "spindle_power": float(row["S1_OutputPower"]),
                    "feedrate": float(row["feedrate"]), "clamp_pressure": float(row["clamp_pressure"]),
                }
                values = [*reading["position"].values(), reading["spindle_velocity"], reading["spindle_current"],
                          reading["spindle_power"], reading["feedrate"], reading["clamp_pressure"]]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("Non-finite replay measurement")
                self.readings[experiment].append(reading)
                self.inventory.setdefault(experiment, {"experiment_id": experiment, "split": row["split"],
                                                       "label": int(row["tool_worn"])})
        for experiment, rows in self.readings.items():
            indices = [row["sample_index"] for row in rows]
            if indices != sorted(set(indices)):
                raise ValueError("Replay indices must be unique and ordered")
            self.inventory[experiment].update(reading_count=len(rows),
                window_count=sum(row["experiment_id"] == experiment for row in self.windows),
                first_sample=indices[0], last_sample=indices[-1])

    def prediction(self, request):
        if not isinstance(request, dict) or set(request) not in ({"features"}, {"window_id"}):
            raise APIError(400, "invalid_request", "Provide exactly one of features or window_id.")
        window_id = None
        if "window_id" in request:
            window_id = request["window_id"]
            if not isinstance(window_id, str) or not window_id or len(window_id) > 100:
                raise APIError(400, "invalid_window_id", "window_id must be a nonempty string.")
            window = self.by_window.get(window_id)
            if window is None:
                raise APIError(404, "window_not_found", "The saved window does not exist.")
            features = window["features"]
        else:
            named = request["features"]
            if not isinstance(named, dict):
                raise APIError(400, "invalid_features", "features must be an object of named numeric inputs.")
            missing = sorted(set(self.model["features"]) - set(named))
            extra = sorted(set(named) - set(self.model["features"]))
            if missing or extra:
                raise APIError(400, "feature_schema_mismatch", f"Missing features: {missing}; unexpected features: {extra}.")
            features = [named[name] for name in self.model["features"]]
        try:
            probability = predict_worn(self.model, features)
        except (ValueError, TypeError, OverflowError) as error:
            raise APIError(400, "invalid_feature_values", str(error)) from error
        threshold = self.model["threshold"]
        label = int(probability >= threshold)
        result = {"probability_worn": probability, "predicted_label": label,
                  "predicted_condition": "worn" if label else "unworn", "threshold": threshold,
                  "model_name": self.dashboard["selected"]["name"],
                  "source": "saved-window" if window_id is not None else "provided-features"}
        if window_id is not None:
            result["window_id"] = window_id
        return result


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        server_version = "CNCReplayAPI/1.0"

        def reply(self, status, payload, content_type="application/json; charset=utf-8", extra_headers=None):
            body = (json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
                    if content_type.startswith("application/json") else payload)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            for name, value in (extra_headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def error(self, error):
            self.reply(error.status, {"error": {"code": error.code, "message": error.message}})

        def check_local_request(self):
            port = self.server.server_port
            allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if self.headers.get("Host", "") not in allowed:
                raise APIError(403, "host_forbidden", "Use this API through its loopback address.")
            origin = self.headers.get("Origin")
            if origin is not None and origin not in {f"http://{host}" for host in allowed}:
                raise APIError(403, "origin_forbidden", "Cross-origin API access is disabled.")

        @staticmethod
        def parameters(query, allowed):
            values = parse_qs(query, keep_blank_values=True)
            if set(values) - set(allowed) or any(len(value) != 1 for value in values.values()):
                raise APIError(400, "invalid_query", "Unknown or duplicate query parameter.")
            return {key: value[0] for key, value in values.items()}

        @staticmethod
        def integer(value, name, minimum=0, maximum=None):
            if not re.fullmatch(r"\d+", str(value)):
                raise APIError(400, "invalid_query", f"{name} must be an integer.")
            try:
                parsed = int(value)
            except ValueError as error:
                raise APIError(400, "invalid_query", f"{name} is too large.") from error
            if parsed < minimum or (maximum is not None and parsed > maximum):
                raise APIError(400, "invalid_query", f"{name} is outside the allowed range.")
            return parsed

        def do_GET(self):
            try:
                self.check_local_request()
                parsed = urlsplit(self.path)
                path = parsed.path
                if path == "/api/health":
                    self.parameters(parsed.query, [])
                    self.reply(200, {"status": "ok", "mode": "historical-replay", "api_version": "1.0",
                                     "experiments": len(store.inventory), "windows": len(store.windows)})
                elif path == "/api/dashboard":
                    self.parameters(parsed.query, [])
                    self.reply(200, store.dashboard)
                elif path == "/api/model":
                    self.parameters(parsed.query, [])
                    self.reply(200, {**store.dashboard["selected"], "feature_names": store.model["features"],
                                     "feature_count": len(store.model["features"]), "threshold": store.model["threshold"],
                                     "calibration": "uncalibrated"})
                elif path == "/api/experiments":
                    self.parameters(parsed.query, [])
                    self.reply(200, {"experiments": [store.inventory[key] for key in sorted(store.inventory)]})
                elif match := re.fullmatch(r"/api/experiments/(\d+)/readings", path):
                    experiment = self.integer(match[1], "experiment_id", 1)
                    if experiment not in store.inventory:
                        raise APIError(404, "experiment_not_found", "No cleaned replay readings for that experiment.")
                    values = self.parameters(parsed.query, ["offset", "limit"])
                    offset = self.integer(values.get("offset", "0"), "offset")
                    limit = self.integer(values.get("limit", "500"), "limit", 1, 1000)
                    rows = store.readings[experiment]
                    end = min(offset + limit, len(rows))
                    self.reply(200, {"experiment_id": experiment, "split": store.inventory[experiment]["split"],
                                     "label": store.inventory[experiment]["label"], "sample_interval_seconds": SAMPLE_INTERVAL,
                                     "total": len(rows), "offset": offset, "limit": limit,
                                     "next_offset": end if end < len(rows) else None, "readings": rows[offset:end]})
                elif path == "/api/windows":
                    values = self.parameters(parsed.query, ["experiment_id", "split"])
                    experiment = self.integer(values["experiment_id"], "experiment_id", 1) if "experiment_id" in values else None
                    if experiment is not None and experiment not in store.inventory:
                        raise APIError(404, "experiment_not_found", "The cleaned experiment does not exist.")
                    split = values.get("split")
                    if split is not None and split not in ("train", "validation", "test"):
                        raise APIError(400, "invalid_query", "split must be train, validation or test.")
                    self.reply(200, {"windows": [row for row in store.windows
                        if (experiment is None or row["experiment_id"] == experiment)
                        and (split is None or row["split"] == split)]})
                elif path.startswith("/api/") or path == "/api":
                    raise APIError(404, "route_not_found", "API route not found.")
                else:
                    self.serve_static(path)
            except APIError as error:
                self.error(error)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (ValueError, OverflowError):
                self.error(APIError(400, "invalid_request", "The URL or request values are invalid."))

        def serve_static(self, path):
            decoded = unquote(path)
            if "\\" in decoded or "\x00" in decoded or ".." in decoded.split("/"):
                raise APIError(404, "file_not_found", "File not found.")
            candidate = (store.static / (decoded.lstrip("/") or "index.html")).resolve()
            if not candidate.is_relative_to(store.static) or not candidate.is_file():
                raise APIError(404, "file_not_found", "File not found.")
            mime = {".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".json": "application/json"}.get(candidate.suffix)
            mime = mime or mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
            # JSON files are already serialized bytes, unlike API payload objects.
            if mime == "application/json":
                self.reply(200, json.loads(candidate.read_text(encoding="utf-8")))
            else:
                self.reply(200, candidate.read_bytes(), mime + ("; charset=utf-8" if mime.startswith("text/") else ""))

        def do_POST(self):
            self.close_connection = True
            try:
                self.check_local_request()
                parsed = urlsplit(self.path)
                if parsed.path != "/api/predict":
                    raise APIError(404, "route_not_found", "API route not found.")
                self.parameters(parsed.query, [])
                if self.headers.get("Transfer-Encoding"):
                    raise APIError(400, "unsupported_transfer", "Chunked request bodies are not supported.")
                lengths = self.headers.get_all("Content-Length", [])
                if len(lengths) != 1 or not lengths[0].isdigit():
                    raise APIError(411, "length_required", "One valid Content-Length header is required.")
                if len(lengths[0]) > 8:
                    raise APIError(413, "body_too_large", "Request body exceeds 256 KiB.")
                length = int(lengths[0])
                if length > MAX_BODY_BYTES:
                    raise APIError(413, "body_too_large", "Request body exceeds 256 KiB.")
                if self.headers.get_content_type() != "application/json":
                    raise APIError(415, "unsupported_media_type", "Use Content-Type: application/json.")
                self.connection.settimeout(5)
                payload = self.rfile.read(length)
                if len(payload) != length:
                    raise APIError(400, "invalid_body", "Request body is incomplete.")
                try:
                    request = json.loads(payload.decode("utf-8"), parse_constant=reject_constant, object_pairs_hook=strict_object)
                except (UnicodeDecodeError, ValueError, RecursionError) as error:
                    raise APIError(400, "invalid_json", "Body must be valid finite JSON without duplicate keys.") from error
                self.reply(200, store.prediction(request))
            except APIError as error:
                self.error(error)
            except (TimeoutError, BrokenPipeError, ConnectionResetError):
                pass

        def do_OPTIONS(self):
            self.error(APIError(405, "method_not_allowed", "Cross-origin requests are not enabled."))

        def do_HEAD(self):
            self.error(APIError(405, "method_not_allowed", "Use GET for this local API."))

    return Handler


def create_server(port=8000, root=ROOT, store=None):
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(store or ReplayStore(root)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("port must be from 0 to 65535")
    try:
        server = create_server(args.port)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Cannot start API: {error}\nRun dataset preparation and ANN training first.\n")
    print(f"CNC historical replay API and dashboard: http://127.0.0.1:{server.server_port}", flush=True)
    print("Loopback only. No live machine connection or machine-control endpoints. Ctrl+C stops the server.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
