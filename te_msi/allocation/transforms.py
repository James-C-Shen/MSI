"""Deterministic information-unit transforms for allocation candidates."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable

from te_msi.categories import normalize_semantic_category


@dataclass
class TransformResult:
    action: str
    content: str | None
    visible_to_cloud: bool
    metadata: dict[str, Any] = field(default_factory=dict)


GENERIC_FALLBACK_STRATEGIES = frozenset(
    {
        "default_obfuscation",
        "generic_obfuscate",
        "default_semantic_abstraction",
        "generic_abstract",
    }
)


def summarize_transform_results(results: Iterable[TransformResult | dict[str, Any]]) -> dict[str, Any]:
    """Summarize category-specific transforms without changing transform behavior."""

    strategy_counts: dict[str, int] = {}
    fallback_counts: dict[str, int] = {}
    total = 0
    for result in results:
        metadata = result.metadata if isinstance(result, TransformResult) else result.get("metadata", {})
        if isinstance(metadata, dict) and isinstance(metadata.get("transform"), dict):
            metadata = metadata["transform"]
        strategy = str(metadata.get("strategy", "unknown")) if isinstance(metadata, dict) else "unknown"
        total += 1
        strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
        if strategy in GENERIC_FALLBACK_STRATEGIES:
            fallback_counts[strategy] = fallback_counts.get(strategy, 0) + 1
    fallback_total = sum(fallback_counts.values())
    return {
        "total_transforms": total,
        "category_specific_transforms": total - fallback_total,
        "generic_fallbacks": fallback_total,
        "generic_fallback_rate": fallback_total / total if total else 0.0,
        "strategy_counts": dict(sorted(strategy_counts.items())),
        "fallback_strategy_counts": dict(sorted(fallback_counts.items())),
    }


IDENTITY_ABSTRACT = {
    "person_name": "a person",
    "phone_number": "a phone number",
    "email_address": "an email address",
    "id_doc": "an identity document",
    "account_number": "an account identifier",
    "address": "an address",
    "username": "a user identifier",
}

IDENTITY_OBFUSCATE = {
    "person_name": "masked person name",
    "phone_number": "masked phone number",
    "email_address": "masked email address",
    "id_doc": "masked identity document",
    "account_number": "masked account number",
    "address": "coarse location",
    "username": "masked username",
}

TRAVEL_ABSTRACT = {
    "destination": "a travel location",
    "city": "a travel location",
    "route_origin": "a travel location",
    "route_destination": "a travel location",
    "travel_date": "a travel date",
    "duration": "a trip duration",
    "budget": "a travel budget constraint",
    "companion": "travel companions",
    "hotel_feature": "a hotel requirement",
    "hotel_stars": "a hotel quality requirement",
    "hotel_location_constraint": "a hotel location constraint",
    "attraction_preference": "an attraction preference",
    "restaurant_requirement": "a dining preference",
    "cuisine": "a dining preference",
    "cuisine_preference": "a dining preference",
    "transport_need": "a transportation need",
    "taxi_destination": "a taxi destination",
    "health_cond": "a health constraint",
    "accessibility_need": "an accessibility requirement",
}

UK_CITY_NAMES = {
    "london",
    "bristol",
    "edinburgh",
    "belfast",
    "cardiff",
    "manchester",
    "cambridge",
    "oxford",
    "stratford-upon-avon",
}


def _get_raw(unit: dict[str, Any]) -> str:
    return str(unit.get("raw_content", unit.get("text", "")) or "")


def _get_category(unit: dict[str, Any]) -> str:
    return normalize_semantic_category(
        unit.get("semantic_category", unit.get("category", unit.get("label", "unknown"))),
        text=_get_raw(unit),
    )


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _contains_any(text: str, keywords: list[str]) -> bool:
    normalized = _normalize_text(text)
    return any(keyword.lower() in normalized for keyword in keywords)


def _parse_age(text: str) -> int | None:
    match = re.search(r"\b(?:age\s*)?(\d{1,3})(?:\s*-\s*year\s*-\s*old|\s*year[s]?\s*old)?\b", text, flags=re.I)
    if not match:
        return None
    try:
        age = int(match.group(1))
    except ValueError:
        return None
    if 0 <= age <= 120:
        return age
    return None


def _age_bucket(age: int) -> str:
    if age < 13:
        return "child"
    if age < 18:
        return "adolescent"
    if age < 65:
        return "adult"
    return "older adult"


def _abstract_age(age: int | None) -> str:
    if age is None:
        return "an age attribute"
    bucket = _age_bucket(age)
    article = "an" if bucket[0].lower() in {"a", "e", "i", "o", "u"} else "a"
    return f"{article} {bucket} patient"


def _obfuscate_age(age: int | None) -> str:
    return _age_bucket(age) if age is not None else "age range"


def _clinical_group_for_symptom(text: str) -> str:
    if _contains_any(text, ["cough", "shortness of breath", "dyspnea", "nasal congestion", "sore throat"]):
        return "a respiratory symptom"
    if _contains_any(text, ["fever", "chills", "fatigue"]):
        return "a constitutional symptom"
    if _contains_any(text, ["chest pain", "chest discomfort", "abdominal pain", "headache", "pain"]):
        return "a pain-related symptom"
    if _contains_any(text, ["dizziness", "weakness", "confusion"]):
        return "a neurological symptom"
    if _contains_any(text, ["nausea", "vomiting", "diarrhea"]):
        return "a gastrointestinal symptom"
    return "a symptom"


def _canonical_symptom(text: str) -> str | None:
    normalized = _normalize_text(text)
    for symptom in (
        "shortness of breath",
        "nasal congestion",
        "chest pain",
        "dizziness",
        "cough",
        "fever",
        "headache",
        "diarrhea",
        "fatigue",
        "pain",
    ):
        if symptom in normalized:
            return symptom
    return None


def _disease_system(text: str) -> str | None:
    normalized = _normalize_text(text)
    if _contains_any(normalized, ["pneumonia", "bronchitis", "influenza", "asthma", "copd"]):
        return "respiratory"
    if _contains_any(normalized, ["myocardial infarction", "heart failure", "hypertension"]):
        return "cardiovascular"
    if "diabetes" in normalized:
        return "metabolic"
    if "cancer" in normalized:
        return "oncological"
    return None


def _parse_lab_result(text: str) -> tuple[str | None, float | None]:
    match = re.search(r"\b(WBC|CRP|glucose)\b\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", text, flags=re.I)
    if not match:
        return None, None
    try:
        return match.group(1).upper(), float(match.group(2))
    except ValueError:
        return match.group(1).upper(), None


def _parse_vital_sign(text: str) -> str | None:
    normalized = _normalize_text(text)
    bp = re.search(r"(?:blood pressure|bp)\s*([0-9]{2,3})\s*/\s*([0-9]{2,3})", normalized, flags=re.I)
    if bp:
        systolic, diastolic = int(bp.group(1)), int(bp.group(2))
        return "high blood pressure" if systolic >= 140 or diastolic >= 90 else "blood pressure with value hidden"
    hr = re.search(r"(?:heart rate|hr)\s*([0-9]{2,3})", normalized, flags=re.I)
    if hr:
        value = int(hr.group(1))
        if value > 100:
            return "elevated heart rate"
        if value < 60:
            return "low heart rate"
        return "heart rate with value hidden"
    temp = re.search(r"(?:temperature|temp|fever)\s*([0-9]{2}(?:\.[0-9]+)?)", normalized, flags=re.I)
    if temp:
        return "fever-range temperature" if float(temp.group(1)) >= 38.0 else "temperature with value hidden"
    return None


def _parse_budget_amount(text: str) -> float | None:
    match = re.search(r"(?:£|\$|gbp\s*)?\s*([0-9][0-9,]*(?:\.[0-9]+)?)", text, flags=re.I)
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def _budget_bucket(amount: float | None) -> str:
    if amount is None:
        return "budget amount hidden"
    if amount < 500:
        return "budget range: under 500"
    if amount < 1000:
        return "budget range: 500-1000"
    if amount < 2000:
        return "budget range: 1000-2000"
    if amount <= 3000:
        return "budget range: 2000-3000"
    return "budget range: over 3000"


def _obfuscate_date(text: str) -> str:
    match = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    if match:
        year, month, day = match.group(1), int(match.group(2)), int(match.group(3))
        month_name = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ][month - 1] if 1 <= month <= 12 else "unknown month"
        period = "early" if day <= 10 else "mid" if day <= 20 else "late"
        return f"{period} {month_name} {year}"
    month_match = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+(\d{4})\b",
        text,
        flags=re.I,
    )
    if month_match:
        return f"{month_match.group(1).title()} {month_match.group(2)}"
    if "weekend" in _normalize_text(text):
        return "a weekend travel date"
    return "travel date with exact day hidden"


def _obfuscate_duration(text: str) -> str:
    normalized = _normalize_text(text)
    days = re.search(r"\b(\d+)\s*days?\b", normalized)
    if days:
        value = int(days.group(1))
        if value <= 3:
            return "short trip"
        if value <= 8:
            return "one-week trip"
        if value >= 14:
            return "long trip"
    if re.search(r"\b(\d+)\s*hours?\b", normalized) or re.search(r"\b[1-3]\s*days?\b", normalized):
        return "acute duration"
    if re.search(r"\b([4-9]|1[0-4])\s*days?\b", normalized):
        return "subacute duration"
    if "week" in normalized or "month" in normalized:
        return "chronic duration"
    return "trip duration hidden" if "trip" in normalized else "duration hidden"


def _obfuscate_hotel_feature(text: str) -> str:
    if _contains_any(text, ["wifi", "internet"]):
        return "requires internet access"
    if "parking" in _normalize_text(text):
        return "requires parking"
    if "breakfast" in _normalize_text(text):
        return "requires breakfast"
    if _contains_any(text, ["accessible", "accessibility"]):
        return "requires accessibility support"
    return "hotel feature with details hidden"


def _obfuscate_companions(text: str) -> str:
    normalized = _normalize_text(text)
    if "family" in normalized:
        return "family travel"
    if _contains_any(normalized, ["wife", "husband", "partner", "girlfriend", "boyfriend"]):
        return "travel with partner"
    if _contains_any(normalized, ["children", "kids", "child", "baby"]):
        return "travel with children"
    if "friends" in normalized:
        return "group travel"
    return "travel companions hidden"


def _metadata(
    action: str,
    category: str,
    strategy: str,
    privacy_effect: str,
    utility_effect: str,
    preserves_exact_value: bool,
    preserves_negation: bool = False,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "transform_type": action,
        "strategy": strategy,
        "semantic_category": category,
        "preserves_negation": bool(preserves_negation),
        "preserves_exact_value": bool(preserves_exact_value),
        "privacy_effect": privacy_effect,
        "utility_effect": utility_effect,
        "notes": list(notes or []),
    }


def _abstract_content(unit: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    category = _get_category(unit)
    raw = _get_raw(unit)
    baseline_abstract = unit.get("baseline_abstract")
    if baseline_abstract is None and isinstance(unit.get("metadata"), dict):
        baseline_abstract = unit["metadata"].get("baseline_abstract")
    if baseline_abstract not in (None, ""):
        return str(baseline_abstract), _metadata(
            "abstract",
            category,
            "baseline_llm_abstract",
            "semantic_abstraction",
            "medium",
            preserves_exact_value=False,
        )
    age = _parse_age(raw)
    if category in IDENTITY_ABSTRACT:
        content = IDENTITY_ABSTRACT[category]
        strategy = "identity_semantic_abstraction"
    elif category == "age":
        content, strategy = _abstract_age(age), "age_patient_bucket"
    elif category == "gender":
        content, strategy = "a gender attribute", "gender_semantic_abstraction"
    elif category == "symptom":
        content, strategy = _clinical_group_for_symptom(raw), "clinical_group"
    elif category == "diagnosis":
        content, strategy = "a diagnosis", "diagnosis_semantic_abstraction"
    elif category == "suspected_diagnosis":
        content, strategy = "a suspected diagnosis", "diagnosis_semantic_abstraction"
    elif category == "medical_history":
        content, strategy = "a medical history item", "medical_history_abstraction"
    elif category == "negated_medical_history":
        content, strategy = "no prior history of the relevant medical condition", "negated_history_abstraction"
    elif category == "family_history":
        content, strategy = "a family medical history item", "medical_history_abstraction"
    elif category == "medication":
        content, strategy = "a medication", "medication_abstraction"
    elif category == "allergy":
        content, strategy = "an allergy", "allergy_abstraction"
    elif category == "lab_result":
        content, strategy = "a laboratory result", "lab_abstraction"
    elif category == "vital_sign":
        content, strategy = "a vital sign", "vital_abstraction"
    elif category == "imaging":
        content, strategy = "an imaging finding", "imaging_abstraction"
    elif category == "duration":
        content, strategy = "a symptom duration", "duration_abstraction"
    elif category == "severity":
        content, strategy = "a symptom severity", "severity_abstraction"
    elif category == "pregnancy":
        content, strategy = "a pregnancy-related factor", "pregnancy_abstraction"
    elif category == "lifestyle":
        content, strategy = "a lifestyle factor", "lifestyle_abstraction"
    elif category == "exposure":
        content, strategy = "an exposure history item", "exposure_abstraction"
    elif category == "task_goal":
        content, strategy = raw, "preserve_task_goal"
    elif category in TRAVEL_ABSTRACT:
        content, strategy = TRAVEL_ABSTRACT[category], "travel_semantic_abstraction"
    else:
        content, strategy = f"a {category} information unit", "default_semantic_abstraction"
    return content, _metadata(
        "abstract",
        category,
        strategy,
        "semantic_abstraction",
        "high" if category == "task_goal" else "medium",
        preserves_exact_value=category == "task_goal",
        preserves_negation=category == "negated_medical_history",
    )


def _obfuscate_content(unit: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    category = _get_category(unit)
    raw = _get_raw(unit)
    baseline_redact = unit.get("baseline_redact")
    if baseline_redact is None and isinstance(unit.get("metadata"), dict):
        baseline_redact = unit["metadata"].get("baseline_redact")
    if baseline_redact not in (None, ""):
        return str(baseline_redact), _metadata(
            "obfuscate",
            category,
            "baseline_redact_map",
            "hide_identifier",
            "low",
            preserves_exact_value=False,
        )
    normalized = _normalize_text(raw)
    strategy = "default_obfuscation"
    content = f"{category} with details hidden"
    privacy_effect = "mask_value"
    utility_effect = "medium"
    preserves_exact_value = False
    preserves_negation = False
    notes: list[str] = []

    if category in IDENTITY_OBFUSCATE:
        content, strategy, privacy_effect, utility_effect = IDENTITY_OBFUSCATE[category], "identity_masking", "hide_identifier", "low"
    elif category == "age":
        content, strategy, privacy_effect = _obfuscate_age(_parse_age(raw)), "age_bucket", "generalize_value"
    elif category == "gender":
        content, strategy, privacy_effect = "gender attribute provided", "gender_generalization", "generalize_value"
    elif category == "symptom":
        canonical = _canonical_symptom(raw)
        if canonical and normalized == canonical:
            content, preserves_exact_value = canonical, True
        elif canonical:
            content, notes = f"{canonical} with details hidden", ["removed severity, duration, or numeric modifiers"]
        else:
            content = "symptom with details hidden"
        strategy, privacy_effect = "clinical_canonicalization", "generalize_value"
    elif category == "negated_medical_history":
        content, strategy = raw or "no history of a medical condition", "preserve_negated_phrase_for_safety"
        preserves_exact_value, preserves_negation, privacy_effect, utility_effect = True, True, "preserve_safety_critical_negation", "high"
    elif category == "medical_history":
        system = _disease_system(raw)
        content = f"{system} medical history" if system else "medical history with details hidden"
        strategy, privacy_effect = "medical_history_system_mapping", "generalize_value"
    elif category == "diagnosis":
        system = _disease_system(raw)
        content = f"{system} diagnosis" if system else "diagnosis with details hidden"
        strategy, privacy_effect = "diagnosis_system_mapping", "generalize_value"
    elif category == "lab_result":
        lab, value = _parse_lab_result(raw)
        if lab == "WBC" and value is not None:
            content = "elevated WBC" if value > 11 else "low WBC" if value < 4 else "WBC result with value hidden"
        elif lab == "CRP" and value is not None:
            content = "elevated CRP" if value > 10 else "CRP result with value hidden"
        elif lab == "GLUCOSE" and value is not None:
            content = "elevated glucose" if value > 140 else "glucose result with value hidden"
        else:
            content = "laboratory result with value hidden"
        strategy, privacy_effect = "lab_value_bucketing", "generalize_value"
    elif category == "vital_sign":
        content = _parse_vital_sign(raw) or "vital sign with value hidden"
        strategy, privacy_effect = "vital_value_bucketing", "generalize_value"
    elif category == "duration":
        content, strategy, privacy_effect = _obfuscate_duration(raw), "duration_bucketing", "generalize_value"
    elif category == "severity":
        content = next((level for level in ("mild", "moderate", "severe") if level in normalized), "severity hidden")
        strategy, privacy_effect = "severity_level", "generalize_value"
    elif category == "medication":
        content, strategy = "medication name hidden", "medication_masking"
    elif category == "allergy":
        content, strategy = "allergy details hidden", "allergy_masking"
    elif category == "task_goal":
        content, strategy, privacy_effect, utility_effect, preserves_exact_value = raw, "preserve_task_goal", "none", "high", True
    elif category == "travel_date":
        content, strategy, privacy_effect = _obfuscate_date(raw), "date_bucket", "generalize_value"
    elif category == "budget":
        content, strategy, privacy_effect = _budget_bucket(_parse_budget_amount(raw)), "budget_bucket", "generalize_value"
    elif category in {"destination", "city", "route_origin", "route_destination"}:
        content = "a UK city" if normalized in UK_CITY_NAMES else "a travel location with exact name hidden"
        strategy, privacy_effect = "location_generalization", "generalize_value"
    elif category == "hotel_feature":
        content, strategy, privacy_effect = _obfuscate_hotel_feature(raw), "hotel_requirement_canonicalization", "generalize_value"
    elif category == "hotel_stars":
        content, strategy, privacy_effect = "hotel star rating hidden", "hotel_rating_masking", "mask_value"
    elif category == "companion":
        content, strategy, privacy_effect = _obfuscate_companions(raw), "companion_generalization", "generalize_value"
    elif category == "health_cond":
        content, strategy = "health constraint details hidden", "health_constraint_masking"
    elif category == "accessibility_need":
        content, strategy = "accessibility requirement details hidden", "accessibility_masking"
    elif category == "attraction_preference":
        content, strategy = "attraction preference with details hidden", "preference_masking"
    elif category in {"restaurant_requirement", "cuisine", "cuisine_preference"}:
        content, strategy = "dining preference with details hidden", "preference_masking"
    elif category == "transport_need":
        content, strategy = "transportation need with details hidden", "transport_need_masking"
    elif category == "taxi_destination":
        content, strategy = "taxi destination with exact name hidden", "location_generalization"
    return content, _metadata(
        "obfuscate",
        category,
        strategy,
        privacy_effect,
        utility_effect,
        preserves_exact_value=preserves_exact_value,
        preserves_negation=preserves_negation,
        notes=notes,
    )


def transform_information_unit(unit: dict[str, Any], action: str) -> TransformResult:
    category = _get_category(unit)
    raw = _get_raw(unit)
    normalized_action = str(action.value if hasattr(action, "value") else action).lower()
    if normalized_action == "local":
        return TransformResult(
            action="local",
            content=None,
            visible_to_cloud=False,
            metadata=_metadata("local", category, "local_only", "hide_from_cloud", "low", False),
        )
    if normalized_action == "disclose":
        return TransformResult(
            action="disclose",
            content=raw,
            visible_to_cloud=True,
            metadata=_metadata("disclose", category, "raw_content", "none", "high", True, category == "negated_medical_history"),
        )
    if normalized_action == "abstract":
        content, metadata = _abstract_content(unit)
        return TransformResult("abstract", content, True, metadata)
    if normalized_action == "obfuscate":
        content, metadata = _obfuscate_content(unit)
        return TransformResult("obfuscate", content, True, metadata)
    return TransformResult(
        action=normalized_action,
        content=None,
        visible_to_cloud=False,
        metadata=_metadata(normalized_action, category, "unsupported_action", "hide_from_cloud", "low", False),
    )


def abstract_information_unit(unit: dict[str, Any]) -> str:
    """Return a deterministic semantic abstraction for an information unit."""
    return str(transform_information_unit(unit, "abstract").content or "")


def obfuscate_information_unit(unit: dict[str, Any]) -> str:
    """Return a deterministic low-precision representation for an information unit."""
    return str(transform_information_unit(unit, "obfuscate").content or "")
