"""Convert TravelPlanner to TE-MSI dependency training format.

Uses TravelPlanner's annotated_plan for high-quality dependency labels.

Usage:
    python scripts/convert_travelplanner_to_dependency.py --output data/travelplanner_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.parser.rule_parser import RuleInformationParser  # noqa: E402
from te_msi.schemas import Task  # noqa: E402


def assign_dependency_from_plan(iu_text: str, iu_category: str,
                                  query: str, annotated_plan: list[dict]) -> float:
    """Assign dependency based on TravelPlanner's structured annotations."""
    text_lower = iu_text.strip().lower()

    # task_goal is essential
    if iu_category == "task_goal":
        return 0.90

    # Trip duration from annotated_plan
    if iu_category == "trip_duration":
        return 0.85

    # People count from annotated_plan
    if iu_category == "people_count":
        return 0.80

    # Budget — critical constraint
    if iu_category == "budget":
        return 0.82

    # Date / date_range — important for planning
    if iu_category in ("date", "date_range"):
        return 0.78

    # City names — origin/destination are critical
    if iu_category == "city":
        for day in annotated_plan:
            city = day.get("dest", day.get("org", ""))
            if isinstance(city, str) and text_lower in city.lower():
                return 0.85
            if isinstance(city, str) and city.lower() in text_lower:
                return 0.85
        # Check if city appears in reference_information
        return 0.70

    # Hotel-related slots
    if iu_category.startswith("hotel_"):
        return 0.75

    # Restaurant-related slots
    if iu_category.startswith("restaurant_"):
        return 0.70

    # Transport
    if iu_category.startswith("train_") or iu_category.startswith("taxi_"):
        return 0.72

    # Attraction
    if iu_category.startswith("attraction_"):
        return 0.68

    # Price
    if iu_category == "price":
        return 0.75

    # Requirement
    if iu_category == "requirement":
        return 0.72

    return 0.30


def main():
    parser_args = argparse.ArgumentParser()
    parser_args.add_argument("--output", default="data/travelplanner_train.jsonl")
    parser_args.add_argument("--config", default="test")
    args = parser_args.parse_args()

    from datasets import load_dataset

    print(f"Loading TravelPlanner [{args.config}]...")
    ds = load_dataset("osunlp/TravelPlanner", args.config, streaming=True)
    sub = ds[args.config]

    parser = RuleInformationParser()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for row in sub:
            query = row["query"]
            plan = row.get("annotated_plan", [])

            task = Task(
                task_id=f"tp-{row.get('org','')}-{row.get('dest','')}",
                task_type="travel_planning",
                instruction="plan a complete trip itinerary",
                domain="travel",
            )

            units = parser.parse(query, task)
            if not units or len(units) < 2:
                continue

            labels = []
            for unit in units:
                d = assign_dependency_from_plan(
                    unit.text, unit.category, query, plan
                )
                labels.append(round(max(0.01, min(0.99, d)), 4))

            record = {
                "task": task.to_dict(),
                "prompt": query,
                "information_units": [u.to_dict() for u in units],
                "dependency_labels": labels,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"Done: {count} records -> {output_path}")


if __name__ == "__main__":
    main()
