import csv
import math
import re
from collections import Counter
from pathlib import Path

INPUTS = ("X1_ActualAcceleration", "S1_CurrentFeedback", "S1_ActualVelocity")
# Keep an unworn/worn pair with matching feed rate and clamp pressure in each evaluation set.
EVALUATION = {11: "validation", 13: "validation", 9: "validation",
              17: "test", 18: "test", 10: "test"}
OUTPUT = Path("my_cnc_features.csv")
DATASET = Path(__file__).resolve().parent.parent / "Dataset"


def main():
    counts = Counter()
    experiment_counts = Counter()
    output_rows = []
    with (DATASET / "train.csv").open(newline="", encoding="utf-8-sig") as source:
        labels = list(csv.DictReader(source))
    for label in labels:
        if label["machining_finalized"].strip().lower() != "yes":
            continue
        experiment_id = int(label["No"])
        condition = label["tool_condition"].strip().lower()
        split = EVALUATION.get(experiment_id, "train")
        filename = f"experiment_{experiment_id:02d}.csv"
        experiment_counts[split, condition] += 1
        with (DATASET / filename).open(newline="", encoding="utf-8-sig") as source:
            samples = csv.DictReader(source)
            for index, sample in enumerate(samples):
                stage = sample["Machining_Process"].strip()
                if not re.fullmatch(r"Layer\s+\d+\s+(Up|Down)", stage, re.IGNORECASE):
                    continue
                values = tuple(float(sample[column]) for column in INPUTS)
                if not all(math.isfinite(value) for value in values):
                    raise ValueError(f"Invalid reading in {filename} at sample {index}")
                output_rows.append((experiment_id, split, condition, index, stage, *values))
                counts[split, condition] += 1

    if len({row[0] for row in output_rows}) != 14:
        raise ValueError("Expected cutting data for all 14 completed experiments.")
    assignments = {(row[0], row[1]) for row in output_rows}
    if len(assignments) != 14:
        raise ValueError("An experiment appears in more than one split.")
    for split in ("train", "validation", "test"):
        print(split, [(condition, experiment_counts[split, condition], counts[split, condition])
                      for condition in ("unworn", "worn")])
    with OUTPUT.open("x", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(("experiment_id", "split", "tool_condition", "sample_index",
                         "machining_process", *INPUTS))
        writer.writerows(output_rows)
    print(f"Saved {len(output_rows)} readings to {OUTPUT}")


if __name__ == "__main__":
    main()
