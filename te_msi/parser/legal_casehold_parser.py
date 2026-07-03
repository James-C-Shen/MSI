from __future__ import annotations

import json
import re
import sys
import warnings
from dataclasses import dataclass
from typing import Protocol

from te_msi.schemas import InformationUnit, Task


class LegalLLMClient(Protocol):
    def generate(self, prompt: str) -> str:
        ...


def legal_sentence_splitter(text: str) -> list[dict]:
    placeholders = {
        "U.S.": "U<prd>S<prd>",
        "U.S.C.": "U<prd>S<prd>C<prd>",
        "S.Ct.": "S<prd>Ct<prd>",
        "L.Ed.2d": "L<prd>Ed<prd>2d",
        "L.Ed.": "L<prd>Ed<prd>",
        "F. Supp.": "F<prd> Supp<prd>",
        "F.3d": "F<prd>3d",
        "F.2d": "F<prd>2d",
        "F.Supp.": "F<prd>Supp<prd>",
        "Para.": "Para<prd>",
        "para.": "para<prd>",
        "Cir.": "Cir<prd>",
        "Fla.": "Fla<prd>",
        "Tex.": "Tex<prd>",
        "Cal.": "Cal<prd>",
        "No.": "No<prd>",
        "Inc.": "Inc<prd>",
        "Corp.": "Corp<prd>",
        "Sys.": "Sys<prd>",
        "v.": "v<prd>",
    }
    protected = text
    for source, replacement in sorted(placeholders.items(), key=lambda item: -len(item[0])):
        protected = protected.replace(source, replacement)

    candidates: list[dict] = []
    cursor = 0
    sentence_index = 1
    for match in re.finditer(r"(?<=[.!?;])\s+", protected):
        end = match.start() + 1
        sentence = protected[cursor:end].replace("<prd>", ".").strip()
        if sentence:
            start = _find_sentence_start(text, sentence, cursor)
            candidates.append({"candidate_id": f"S{sentence_index}", "text": sentence, "span": [start, start + len(sentence)]})
            sentence_index += 1
        cursor = match.end()

    sentence = protected[cursor:].replace("<prd>", ".").strip(" ,;")
    if sentence:
        start = _find_sentence_start(text, sentence, cursor)
        candidates.append({"candidate_id": f"S{sentence_index}", "text": sentence, "span": [start, start + len(sentence)]})
    return candidates


def _find_sentence_start(text: str, sentence: str, fallback: int) -> int:
    start = text.find(sentence, max(0, fallback - 5))
    if start >= 0:
        return start
    start = text.find(sentence)
    return start if start >= 0 else fallback


@dataclass
class LegalLLMSemanticParser:
    llm_client: LegalLLMClient | None
    debug: bool = False

    def preload(self) -> None:
        if self.llm_client is not None and hasattr(self.llm_client, "preload"):
            self.llm_client.preload()

    def parse(self, prompt: str, sentence_candidates: list[dict], existing_units: list[InformationUnit]) -> list[dict]:
        if self.llm_client is None or not sentence_candidates:
            return []
        llm_prompt = self._build_prompt(sentence_candidates)
        if self.debug:
            print("Legal LLM prompt:", file=sys.stderr)
            print(llm_prompt, file=sys.stderr)
        try:
            raw = self.llm_client.generate(llm_prompt)
            if self.debug:
                print("Legal LLM raw output:", file=sys.stderr)
                print(raw, file=sys.stderr)
            payload, recovered = self._robust_json_extract(raw)
        except Exception as exc:
            raw_prefix = locals().get("raw", "")[:1000]
            if self.debug:
                print(f"JSON parse error: {exc}", file=sys.stderr)
            warnings.warn(
                f"Legal LLM JSON parse failed: {exc}. Raw output prefix: {raw_prefix}",
                RuntimeWarning,
            )
            return []
        if recovered:
            raw_prefix = locals().get("raw", "")[:1000]
            if self.debug:
                print("JSON parse error: recovered partial labels", file=sys.stderr)
            warnings.warn(
                f"Legal LLM JSON parse failed; recovered partial labels. Raw output prefix: {raw_prefix}",
                RuntimeWarning,
            )
        labels = payload.get("labels", []) if isinstance(payload, dict) else []
        return [label for label in labels if self._is_valid_label(label)]

    def _build_prompt(self, sentence_candidates: list[dict]) -> str:
        return (
            "You are a legal information unit classifier for a privacy-preserving LLM inference system.\n\n"
            "Task:\n"
            "Given a CaseHOLD-style legal context with a <HOLDING> slot, classify each candidate sentence into one legal semantic category and one role.\n\n"
            "Only output valid JSON.\n\n"
            "Do not include explanations.\n"
            'Do not write "Here is the output".\n'
            "Do not output markdown.\n"
            "Do not generate raw_content or span.\n"
            "Only return candidate_id, semantic_category, role.\n"
            "You must not generate new text.\n"
            "You must not change candidate ids.\n\n"
            "Semantic categories:\n"
            "legal_issue, fact_pattern, procedural_history, party_argument,\n"
            "legal_rule, statutory_provision, statutory_definition,\n"
            "precedent_holding, legal_reasoning, court_conclusion, background\n\n"
            "Roles:\n"
            "legal_authority, reasoning_evidence, factual_context,\n"
            "argument_context, procedural_context, background\n\n"
            "Guidelines:\n"
            "- Sentences describing statute text or section provisions => statutory_provision / legal_authority\n"
            "- Sentences defining legal terms => statutory_definition / legal_authority\n"
            "- Sentences describing facts of the case => fact_pattern / factual_context\n"
            "- Sentences describing what a party argues => party_argument / argument_context\n"
            "- Sentences explaining because / therefore / based on reasoning => legal_reasoning / reasoning_evidence\n"
            "- Sentences stating a legal standard or doctrine => legal_rule / reasoning_evidence\n"
            "- Sentences describing prior case holdings => precedent_holding / legal_authority\n"
            "- Irrelevant connective or incomplete fragments => background / background\n\n"
            "Input sentences:\n"
            f"{json.dumps(sentence_candidates, ensure_ascii=False, indent=2)}\n\n"
            "Output JSON format:\n"
            '{\n  "labels": [\n    {\n      "candidate_id": "S1",\n      "semantic_category": "fact_pattern",\n      "role": "factual_context"\n    }\n  ]\n}'
        )

    def _extract_json_payload(self, raw: str) -> str:
        stripped = raw.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return stripped
        match = re.search(r"(\{[\s\S]*\})", stripped)
        if not match:
            raise ValueError("LLM output does not contain JSON")
        return match.group(1)

    def _robust_json_extract(self, raw: str) -> tuple[dict, bool]:
        stripped = raw.strip()
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start >= 0 and end > start:
            try:
                payload = json.loads(stripped[start : end + 1])
                return payload if isinstance(payload, dict) else {"labels": []}, False
            except Exception:
                pass

        labels = self._extract_label_objects(stripped)
        if labels:
            return {"labels": labels}, True
        if start < 0:
            raise ValueError("LLM output does not contain JSON")
        raise ValueError("LLM output does not contain parseable label objects")

    def _extract_label_objects(self, raw: str) -> list[dict]:
        labels_start = raw.find('"labels"')
        index = labels_start if labels_start >= 0 else 0
        labels: list[dict] = []
        while index < len(raw):
            object_start = raw.find("{", index)
            if object_start < 0:
                break
            object_end = self._find_matching_brace(raw, object_start)
            if object_end < 0:
                break
            try:
                payload = json.loads(raw[object_start : object_end + 1])
            except Exception:
                index = object_start + 1
                continue
            if isinstance(payload, dict) and self._is_valid_label(payload):
                labels.append(payload)
            index = object_end + 1
        return labels

    def _find_matching_brace(self, raw: str, start: int) -> int:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(raw)):
            char = raw[index]
            if escaped:
                escaped = False
                continue
            if char == "\\" and in_string:
                escaped = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return index
        return -1

    def _is_valid_label(self, label: dict) -> bool:
        return bool(label.get("candidate_id") and label.get("semantic_category") and label.get("role"))


@dataclass
class LegalCaseHOLDTemplateParser:
    """Fast parser for CaseHOLD-style legal holding selection prompts."""

    legal_llm_fallback: bool = False
    legal_semantic_parser: LegalLLMSemanticParser | None = None
    legal_window_before: int = 8
    legal_window_after: int = 3
    debug_llm: bool = False

    holding_pattern: re.Pattern = re.compile(r"<HOLDING>")
    statute_pattern: re.Pattern = re.compile(r"\d+\s+U\.S\.C\.\s+§+\s*[\w().\-]+")
    case_pattern: re.Pattern = re.compile(
        r"\b(?:See\s+)?[A-Z][A-Za-z&'’.\-]+(?:,?\.?|\s+[A-Z][A-Za-z&'’.\-]+){0,10}\s+v\.\s+"
        r"[A-Z][A-Za-z&'’.\-]+(?:,?\.?|\s+[A-Z][A-Za-z&'’.\-]+){0,12},\s+"
        r"(?:\d+[^;()]*\([^)]+\)|\d+\s+[A-Z][A-Za-z.\d]*\s+\d+)",
    )

    legal_rule_keywords = (
        "qualify as",
        "for purposes of",
        "defining",
        "violent felony",
        "violent crime",
        "violent crimes",
        "crime of violence",
        "offense",
        "offenses",
        "sentence",
        "sentences",
        "enhancing",
        "career offenders",
        "federal jurisdiction",
        "federal question",
        "federal questions",
        "federal defense",
        "counterclaim",
        "complaint",
        "petition for removal",
        "removed to federal court",
        "basis for federal jurisdiction",
        "cannot serve as the basis",
        "cannot be predicated on",
        "must be disclosed",
        "well-pleaded complaint",
        "settled law",
    )
    legal_reasoning_keywords = (
        "because",
        "based on",
        "therefore",
        "substantial risk",
        "inherently dangerous",
        "no peaceful purpose",
        "by its very nature",
        "risk that",
    )
    fact_pattern_keywords = (
        "making the bomb",
        "possession of",
        "firebombs",
        "cohorts",
        "victim",
        "property of another",
        "person or property",
    )

    def parse(self, prompt: str, seed_task: Task) -> tuple[Task, list[InformationUnit]] | None:
        if "<HOLDING>" not in prompt:
            return None

        task = Task(
            task_id=seed_task.task_id,
            task_type="legal_holding_selection",
            instruction="Select or infer the legal holding that fills <HOLDING>.",
            domain="legal",
            utility_threshold=seed_task.utility_threshold,
            metadata={**seed_task.metadata, "dataset": "casehold", "parser": "legal_casehold_template"},
        )

        units: list[InformationUnit] = []
        for match in self.holding_pattern.finditer(prompt):
            units.append(
                self._unit(match.group(0), "holding_slot", "target_slot", match.start(), match.end(), ["casehold_marker"])
            )
        for match in self.statute_pattern.finditer(prompt):
            units.append(
                self._unit(match.group(0), "statute_citation", "legal_authority", match.start(), match.end(), ["legal_regex"])
            )
        for match in self.case_pattern.finditer(prompt):
            text = match.group(0).rstrip(" ,;")
            start = match.start()
            if text.startswith("See "):
                text = text[4:]
                start += 4
            units.append(
                self._unit(text, "case_citation", "precedent", start, start + len(text), ["legal_regex"])
            )

        for sentence, start, end in self._split_sentences(prompt):
            sentence_units = self._sentence_units(sentence, start, end)
            units.extend(sentence_units)

        finalized = self._finalize(units)
        if self.legal_llm_fallback and self.legal_semantic_parser is not None and self.need_llm_for_legal(prompt, finalized):
            if self.debug_llm:
                print(f"Legal units before LLM merge: {len(finalized)}", file=sys.stderr)
            finalized = self._finalize(finalized + self._llm_sentence_units(prompt, finalized))
            if self.debug_llm:
                print(f"Legal units after LLM merge: {len(finalized)}", file=sys.stderr)
        return task, finalized

    def need_llm_for_legal(self, prompt: str, units: list[InformationUnit]) -> bool:
        categories = {unit.semantic_category for unit in units}
        informative = {
            "legal_rule",
            "legal_reasoning",
            "fact_pattern",
            "statutory_provision",
            "party_argument",
            "procedural_history",
            "case_citation",
            "statute_citation",
        }
        if len(prompt) > 300 and categories == {"holding_slot"}:
            return True
        if len(units) < 3 and len(prompt) > 500:
            return True
        return not bool(categories & informative)

    def _llm_sentence_units(self, prompt: str, existing_units: list[InformationUnit]) -> list[InformationUnit]:
        candidates = self._select_llm_candidates(prompt)
        labels = self.legal_semantic_parser.parse(prompt, candidates, existing_units) if self.legal_semantic_parser else []
        by_id = {candidate["candidate_id"]: candidate for candidate in candidates}
        units: list[InformationUnit] = []
        for label in labels:
            candidate = by_id.get(label.get("candidate_id"))
            if candidate is None:
                continue
            if label.get("semantic_category") == "background" and label.get("role") == "background":
                continue
            start, end = candidate["span"]
            units.append(
                self._unit(
                    candidate["text"],
                    label["semantic_category"],
                    label["role"],
                    start,
                    end,
                    ["legal_llm_sentence"],
                )
            )
        return units

    def _select_llm_candidates(self, prompt: str) -> list[dict]:
        candidates = legal_sentence_splitter(prompt)
        holding_index = 0
        for index, candidate in enumerate(candidates):
            start, end = candidate["span"]
            if start <= prompt.find("<HOLDING>") < end:
                holding_index = index
                break
        start_index = max(0, holding_index - self.legal_window_before)
        end_index = min(len(candidates), holding_index + self.legal_window_after + 1)
        return [
            {**candidate, "candidate_id": f"S{index + 1}"}
            for index, candidate in enumerate(candidates[start_index:end_index])
        ]

    def _sentence_units(self, sentence: str, start: int, end: int) -> list[InformationUnit]:
        lower = sentence.lower()
        matched_sources: list[str] = []
        if any(keyword in lower for keyword in self.legal_rule_keywords):
            matched_sources.append("legal_sentence_rule")
            category = "legal_rule"
            role = "reasoning_evidence"
        elif any(keyword in lower for keyword in self.legal_reasoning_keywords):
            matched_sources.append("legal_sentence_rule")
            category = "legal_reasoning"
            role = "reasoning_evidence"
        elif any(keyword in lower for keyword in self.fact_pattern_keywords):
            matched_sources.append("legal_sentence_rule")
            category = "fact_pattern"
            role = "factual_context"
        else:
            return []

        if category == "legal_rule" and any(keyword in lower for keyword in self.legal_reasoning_keywords):
            matched_sources.append("legal_reasoning_rule")

        return [self._unit(sentence, category, role, start, end, matched_sources)]

    def _split_sentences(self, prompt: str) -> list[tuple[str, int, int]]:
        return [(item["text"], item["span"][0], item["span"][1]) for item in legal_sentence_splitter(prompt)]

    def _finalize(self, units: list[InformationUnit]) -> list[InformationUnit]:
        result: list[InformationUnit] = []
        seen_text: set[str] = set()
        for unit in sorted(units, key=lambda item: self._sort_key(item)):
            key = unit.raw_content
            if key in seen_text:
                continue
            unit.sensitivity = 0.0
            unit.task_dependency = 0.0
            result.append(unit)
            seen_text.add(key)

        for index, unit in enumerate(result, start=1):
            unit.uid = f"I{index}"
        return result

    def _sort_key(self, unit: InformationUnit) -> tuple[int, int]:
        priority = {"holding_slot": 0, "statute_citation": 1, "case_citation": 2}
        return (unit.start if unit.start is not None else 10**9, priority.get(unit.semantic_category, 99))

    def _unit(
        self,
        text: str,
        category: str,
        role: str,
        start: int,
        end: int,
        source: list[str],
    ) -> InformationUnit:
        return InformationUnit(
            uid="",
            text=text,
            category=category,
            role=role,
            sensitivity=0.0,
            task_dependency=0.0,
            start=start,
            end=end,
            metadata={"source": source},
        )
