"""Validate the trained model export and refresh the dashboard's static data."""

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    source = ROOT / "Results" / "dashboard-data.json"
    if not source.is_file():
        raise SystemExit("Run Program/train_ann.py first to create Results/dashboard-data.json.")
    data = json.loads(source.read_text(encoding="utf-8"))
    if not data.get("model", {}).get("members") or not data.get("windows"):
        raise SystemExit("The trained model export is incomplete.")
    target = ROOT / "Dashboard" / "dist" / "data.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    print(f"Dashboard ready: {len(data['windows'])} windows, {len(data['model']['features'])} model inputs")
    print("Preview: python -m http.server 8765 --bind 127.0.0.1 --directory Dashboard/dist")


if __name__ == "__main__":
    main()
