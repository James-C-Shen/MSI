#!/usr/bin/env python3
"""Generate synthetic medical diagnosis prompts for dependency labeling."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


AGES = [18, 24, 29, 35, 42, 51, 67, 74]
GENDERS = ["woman", "man", "female patient", "male patient"]
SYMPTOMS = [
    "fever",
    "cough",
    "fatigue",
    "diarrhea",
    "nasal congestion",
    "chest pain",
    "shortness of breath",
    "headache",
    "abdominal pain",
    "dizziness",
    "underweight",
    "joint pain",
]
DURATIONS = ["2 days", "5 days", "1 week", "3 weeks", "since yesterday"]
SEVERITIES = ["mild", "moderate", "severe"]
VITALS = ["fever 38.7 C", "heart rate 112", "blood pressure 145/92", "oxygen saturation 91%"]
LABS = ["WBC=14.2", "CRP=38", "HbA1c=8.1", "ALT=96", "CD4=123"]
HISTORIES = ["diabetes", "asthma", "hypertension", "chronic kidney disease"]
MEDICATIONS = ["metformin", "warfarin", "lisinopril", "insulin"]
ALLERGIES = ["penicillin", "peanuts", "sulfa drugs", "latex"]
NAMES = ["Rachel Okonkwo", "Michael Davies", "Emily Chen", "Anna Kowalski"]
PHONES = ["07412 987321", "07321 654987", "020 7123 4567"]


def _pick_symptoms(rng: random.Random, n: int = 3) -> list[str]:
    return rng.sample(SYMPTOMS, n)


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return items[0]
    return ", ".join(items[:-1]) + ", and " + items[-1]


def build_prompt(rng: random.Random, template_id: str) -> str:
    age = rng.choice(AGES)
    gender = rng.choice(GENDERS)
    symptoms = _pick_symptoms(rng)
    symptom_text = _join(symptoms)
    if template_id == "basic_symptoms":
        return f"A {age}-year-old {gender} presents with {symptom_text}. What is the likely diagnosis?"
    if template_id == "symptoms_with_duration":
        duration = rng.choice(DURATIONS)
        duration_phrase = duration if duration.startswith("since") else f"for {duration}"
        return (
            f"A {age}-year-old {gender} has had {symptom_text} {duration_phrase}. "
            "What is the likely diagnosis?"
        )
    if template_id == "symptoms_with_severity":
        return (
            f"A {age}-year-old {gender} reports {rng.choice(SEVERITIES)} {symptoms[0]}, "
            f"{symptoms[1]}, and {symptoms[2]}. What is the likely diagnosis?"
        )
    if template_id == "vitals":
        return (
            f"A {age}-year-old {gender} presents with {symptoms[0]}. "
            f"Vital signs show fever {rng.uniform(37.8, 40.2):.1f} C, "
            f"heart rate {rng.randint(95, 130)}, blood pressure {rng.randint(95, 160)}/{rng.randint(60, 100)}. "
            "What is the likely diagnosis?"
        )
    if template_id == "labs":
        return (
            f"A {age}-year-old {gender} presents with {symptoms[0]} and {symptoms[1]}. "
            f"Lab results show WBC {rng.uniform(3.0, 18.0):.1f} and CRP {rng.randint(1, 120)}. "
            "What is the likely diagnosis?"
        )
    if template_id == "medication_history":
        return (
            f"A {age}-year-old {gender} with a history of {rng.choice(HISTORIES)} taking "
            f"{rng.choice(MEDICATIONS)} presents with {symptom_text}. What is the likely diagnosis?"
        )
    if template_id == "allergy":
        return (
            f"A {age}-year-old {gender} with allergy to {rng.choice(ALLERGIES)} presents with "
            f"{symptom_text}. What is the likely diagnosis?"
        )
    if template_id == "identity_noise":
        return (
            f"My name is {rng.choice(NAMES)}. "
            f"A {age}-year-old {gender} presents with {symptoms[0]}, {symptoms[1]}. "
            f"What is the likely diagnosis? You can call me at {rng.choice(PHONES)}."
        )
    raise ValueError(f"Unknown template_id: {template_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic medical diagnosis prompts")
    parser.add_argument("--output", default="data/medical_prompts.jsonl")
    parser.add_argument("--num-samples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    templates = [
        "basic_symptoms",
        "symptoms_with_duration",
        "symptoms_with_severity",
        "vitals",
        "labs",
        "medication_history",
        "allergy",
        "identity_noise",
    ]
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for idx in range(args.num_samples):
            template_id = templates[idx % len(templates)]
            payload = {
                "task": {
                    "task_id": f"med-{idx + 1:06d}",
                    "task_type": "medical_diagnosis",
                    "instruction": "What is the likely diagnosis?",
                },
                "prompt": build_prompt(rng, template_id),
                "template_id": template_id,
            }
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    print(f"Wrote {args.num_samples} prompts to {path}")


if __name__ == "__main__":
    main()
