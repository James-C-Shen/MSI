"""Convert MultiWOZ 2.4 tourism dialogues to TE-MSI dependency training format.

Each user turn is parsed into InformationUnits using the travel parser.
Dependency labels are derived from MultiWOZ belief state annotations:
  - Slots appearing in the belief value summary for this turn → HIGH dependency
  - Task-related phrases → HIGH dependency
  - Greetings / filler → LOW dependency

Usage:
    python scripts/convert_multiwoz_to_dependency.py \
        --mwz-dir data/MultiWOZ2.4/data/mwz24 \
        --output data/multiwoz_train.jsonl \
        --max-dialogues 500
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from te_msi.parser.rule_parser import RuleInformationParser  # noqa: E402
from te_msi.schemas import Task  # noqa: E402

# Non-tourism domains to skip
NON_TOURISM = {"police", "hospital"}

# Maps MultiWOZ slot names to our parser categories
SLOT_TO_CATEGORY = defaultdict(
    lambda: "slot_value",
    {
        "stars": "hotel_stars",
        "pricerange": "price",
        "internet": "hotel_feature",
        "parking": "hotel_feature",
        "type": "attraction_type",
        "area": "area",
        "food": "restaurant_food",
        "name": "name",
        "book day": "day",
        "book people": "book_people",
        "book stay": "book_stay",
        "book time": "book_time",
        "departure": "departure",
        "destination": "destination",
        "arriveBy": "arrive_by",
        "leaveAt": "leave_at",
        "day": "day",
    },
)


def extract_user_turns(mwz_data_path: str, max_dialogues: int):
    """Extract all user turns from tourism dialogues."""
    with open(mwz_data_path, encoding="utf-8") as f:
        data = json.load(f)

    turns = []
    count = 0
    for dial_id, dialogue in data.items():
        # Check domain
        goal = dialogue.get("goal", {})
        domains = {k for k, v in goal.items() if v and k not in
                   ("eod", "topic", "messageLen", "message")}
        if not domains or domains == NON_TOURISM:
            continue
        tourism_domains = domains - NON_TOURISM
        if not tourism_domains:
            continue

        count += 1
        if count > max_dialogues:
            break

        log = dialogue["log"]
        for i in range(0, len(log), 2):  # even = user turns
            user_turn = log[i]["text"]
            # Get belief state from next system turn if available
            sys_idx = i + 1
            bvs = []
            domain = "mixed"
            if sys_idx < len(log):
                metadata = log[sys_idx].get("metadata", {})
                if metadata:
                    for dom, dom_state in metadata.items():
                        if dom not in NON_TOURISM:
                            # Extract filled semi slots
                            for slot, val in dom_state.get("semi", {}).items():
                                if val and val not in ("not mentioned",):
                                    bvs.append((dom, slot, str(val)))
                            # Extract booked slots
                            for slot, val in dom_state.get("book", {}).items():
                                if val and slot != "booked":
                                    bvs.append((dom, slot, str(val)))
                domain = log[sys_idx - 1].get("domain", "mixed")

            turns.append({
                "dialogue_id": dial_id,
                "turn_idx": i // 2,
                "domain": domain,
                "text": user_turn,
                "belief_values": bvs,  # [(domain, slot, value), ...]
            })

    return turns


def assign_dependency_from_belief(iu_text: str, iu_category: str,
                                   belief_values: list[tuple[str, str, str]],
                                   text: str) -> float:
    """Assign dependency score based on whether the IU matches a belief slot."""
    text_lower = iu_text.strip().lower()

    # task_goal is always essential
    if iu_category == "task_goal":
        return 0.90

    # Greetings / filler
    if iu_category in ("content",) and len(iu_text.split()) <= 3:
        if any(w in text_lower for w in ("hello", "hi", "bye", "goodbye",
                                          "thank", "thanks", "ok", "okay",
                                          "yes", "no", "great", "good")):
            return 0.02

    # Check if this IU corresponds to a filled belief state slot
    for dom, slot, value in bvs:
        val_lower = value.lower()
        # Direct match with belief value
        if text_lower == val_lower or val_lower in text_lower or text_lower in val_lower:
            return 0.85
        # Slot name match in category
        cat_slot = SLOT_TO_CATEGORY.get(slot, "")
        if cat_slot and cat_slot in iu_category and text_lower in text.lower():
            return 0.70

    # Numbers in text might be book_people / book_stay etc.
    if iu_category in ("book_people", "book_stay", "book_time", "people",):
        return 0.80

    # Day / time / city → moderate to high
    if iu_category in ("day", "specific_time"):
        return 0.55
    if iu_category == "city":
        return 0.50
    if iu_category in ("price", "hotel_stars", "restaurant_food", "attraction_type",
                        "hotel_feature", "departure", "destination"):
        return 0.65

    # Default
    return 0.30


def convert_turn(turn: dict, parser: RuleInformationParser) -> dict | None:
    """Convert one MultiWOZ user turn to a TE-MSI training record."""
    text = turn["text"]
    if len(text.split()) < 3:
        return None  # skip very short turns

    task = Task(
        task_id=f"mwz-{turn['dialogue_id']}-t{turn['turn_idx']}",
        task_type="travel_planning",
        instruction="help the user plan their trip",
        domain="travel",
    )

    units = parser.parse(text, task)
    if not units or len(units) == 0:
        return None

    labels = []
    for unit in units:
        d = assign_dependency_from_belief(
            unit.text, unit.category,
            belief_values=turn["belief_values"],
            text=text,
        )
        labels.append(round(max(0.01, min(0.99, d)), 4))

    return {
        "task": task.to_dict(),
        "prompt": text,
        "information_units": [u.to_dict() for u in units],
        "dependency_labels": labels,
    }


def main():
    parser_args = argparse.ArgumentParser(
        description="Convert MultiWOZ 2.4 to TE-MSI dependency format"
    )
    parser_args.add_argument("--mwz-dir", default="data/MultiWOZ2.4/data/mwz24")
    parser_args.add_argument("--output", default="data/multiwoz_train.jsonl")
    parser_args.add_argument("--max-dialogues", type=int, default=500)
    args = parser_args.parse_args()

    mwz_path = Path(args.mwz_dir) / "data.json"
    if not mwz_path.exists():
        print(f"ERROR: {mwz_path} not found. Run create_data.py first.")
        sys.exit(1)

    print(f"Extracting user turns from {mwz_path} (max {args.max_dialogues} dialogues)...")
    turns = extract_user_turns(str(mwz_path), args.max_dialogues)
    print(f"  {len(turns)} user turns extracted")

    print("Parsing with travel parser + assigning dependency labels...")
    parser = RuleInformationParser()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for turn in turns:
            try:
                record = convert_turn(turn, parser)
            except Exception:
                continue
            if record is None:
                continue
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
            if count % 500 == 0:
                print(f"  {count} records written...")

    print(f"Done: {count} records -> {output_path}")


if __name__ == "__main__":
    main()
