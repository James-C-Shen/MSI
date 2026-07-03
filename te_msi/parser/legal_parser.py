from __future__ import annotations

import re
from dataclasses import dataclass, field

from te_msi.parser.legal_casehold_parser import LegalLLMSemanticParser, legal_sentence_splitter
from te_msi.schemas import InformationUnit, Task


LEGAL_CASE_CITATION_PATTERN = re.compile(
    r"\b(?:See(?:\s+generally)?\s+)?[A-Z][A-Za-z&'’.\-]+(?:,?\.?|\s+[A-Z][A-Za-z&'’.\-]+){0,10}\s+v\.\s+"
    r"[A-Z][A-Za-z&'’.\-]+(?:,?\.?|\s+[A-Z][A-Za-z&'’.\-]+){0,12},\s+"
    r"(?:\d+[^;()]*\([^)]+\)|\d+\s+[A-Z][A-Za-z.\d]*\s+\d+)",
)


@dataclass
class LegalDomainDetector:
    case_features: tuple[str, ...] = (
        " v. ",
        "U.S.",
        "F. Supp.",
        "F.Supp.",
        "F.3d",
        "F.2d",
        "CIT",
        "S.Ct.",
        "L.Ed.",
    )
    statute_features: tuple[str, ...] = ("Section ", "Title ", "U.S.C.", "§", "Stat.")
    legal_keywords: tuple[str, ...] = (
        "Court finds",
        "Court will",
        "on appeal",
        "precedent",
        "statute",
        "agency",
        "adverse inference",
        "without merit",
        "jurisdiction",
        "claim",
        "motion",
        "petition",
        "holding",
    )

    def is_legal_text(self, text: str) -> bool:
        score = 0
        if LEGAL_CASE_CITATION_PATTERN.search(text) or any(feature in text for feature in self.case_features):
            score += 2
        if any(feature in text for feature in self.statute_features):
            score += 2
        lower = text.lower()
        if any(keyword.lower() in lower for keyword in self.legal_keywords):
            score += 1
        if "<HOLDING>" in text:
            score += 3
        return score >= 2


@dataclass
class LegalTaskDetector:
    question_pattern: re.Pattern = re.compile(r"\b(What is[^?]*\?|Whether[^?]*\?|Does[^?]*\?|Can[^?]*\?|Should[^?]*\?)", re.IGNORECASE)

    def detect(self, text: str, seed_task: Task) -> Task:
        metadata = dict(seed_task.metadata)
        if "<HOLDING>" in text:
            metadata.update({"dataset": "casehold", "parser": "legal_casehold_template"})
            return Task(
                task_id=seed_task.task_id,
                task_type="legal_holding_selection",
                instruction="Select or infer the legal holding that fills <HOLDING>.",
                domain="legal",
                utility_threshold=seed_task.utility_threshold,
                metadata=metadata,
            )
        question = self.question_pattern.search(text)
        if question:
            metadata["parser"] = "generic_legal_parser"
            return Task(
                task_id=seed_task.task_id,
                task_type="legal_qa",
                instruction=question.group(1),
                domain="legal",
                utility_threshold=seed_task.utility_threshold,
                metadata=metadata,
            )
        metadata["parser"] = "generic_legal_parser"
        return Task(
            task_id=seed_task.task_id,
            task_type="legal_context_parsing",
            instruction="Parse the legal context into task-relevant legal information units.",
            domain="legal",
            utility_threshold=seed_task.utility_threshold,
            metadata=metadata,
        )


@dataclass
class LegalRegexExtractor:
    case_pattern: re.Pattern = LEGAL_CASE_CITATION_PATTERN
    statute_pattern: re.Pattern = re.compile(r"\d+\s+U\.S\.C\.\s+[§搂]+\s*[\w().\-]+")
    section_pattern: re.Pattern = re.compile(r"(?:Section\s+[\w().\-]+(?:\s+of\s+Title\s+\d+)?|[§搂]\s*[\w().\-]+,\s*[A-Z][A-Za-z. ]*Stat\.)", re.IGNORECASE)
    holding_pattern: re.Pattern = re.compile(r"<HOLDING>")

    def extract(self, text: str) -> list[InformationUnit]:
        units: list[InformationUnit] = []
        for match in self.holding_pattern.finditer(text):
            units.append(self._unit(match.group(0), "holding_slot", "target_slot", match.start(), match.end(), ["casehold_marker"]))
        for match in self.case_pattern.finditer(text):
            raw = match.group(0).rstrip(" ,;")
            start = match.start()
            for prefix in ("See generally ", "See "):
                if raw.startswith(prefix):
                    raw = raw[len(prefix) :]
                    start += len(prefix)
                    break
            units.append(self._unit(raw, "case_citation", "legal_authority", start, start + len(raw), ["legal_regex"]))
        for match in self.statute_pattern.finditer(text):
            units.append(self._unit(match.group(0), "statute_citation", "legal_authority", match.start(), match.end(), ["legal_regex"]))
        for match in self.section_pattern.finditer(text):
            units.append(self._unit(match.group(0), "section_reference", "legal_authority", match.start(), match.end(), ["legal_regex"]))
        return units

    def _unit(self, text: str, category: str, role: str, start: int, end: int, source: list[str]) -> InformationUnit:
        return InformationUnit(
            uid="",
            text=text,
            category=category,
            role=role,
            start=start,
            end=end,
            sensitivity=0.0,
            task_dependency=0.0,
            metadata={"source": source},
        )


@dataclass
class LegalSentenceRoleClassifier:
    statutory_definition_keywords: tuple[str, ...] = (
        "definition",
        "was as follows",
        "is an act done with intent",
        "manual for courts-martial",
        "articles for the government",
    )
    statutory_keywords: tuple[str, ...] = (
        "Section ",
        "Title ",
        "states that",
        "provides that",
        "requires",
        "may use",
        "shall",
        "statute",
        "section",
        "Manual",
        "Para.",
        "para.",
        "Naval Courts and Boards",
    )
    conclusion_keywords: tuple[str, ...] = (
        "this Court finds",
        "the Court finds",
        "the Court will",
        "the court will not",
        "without merit",
        "will not apply",
        "held that",
        "conclude",
        "therefore, the Court",
    )
    argument_keywords: tuple[str, ...] = ("argues", "contends", "claims", "asserts", "maintains", "Timken's arguments", "Premier argues")
    reasoning_keywords: tuple[str, ...] = (
        "therefore",
        "accordingly",
        "apparently",
        "as a result",
        "because",
        "based on",
        "if not interrupted",
        "since",
        "given that",
        "no control over",
        "not interested parties",
        "without merit",
        "inherently dangerous",
        "no peaceful purpose",
        "substantial risk",
        "by its very nature",
        "risk that",
    )
    rule_keywords: tuple[str, ...] = (
        "precedent",
        "applicable precedent",
        "rule",
        "standard",
        "basis for",
        "cannot",
        "must",
        "required to",
        "qualify as",
        "not a defense",
        "punishable",
        "prohibition",
        "lesser-included offenses",
        "attempt to commit",
        "intent to commit",
        "result in its actual commission",
    )
    fact_keywords: tuple[str, ...] = ("fully participated", "has no control", "suppliers", "cooperation", "failed to cooperate", "review")

    def classify(self, sentence: str) -> tuple[str, str]:
        lower = sentence.lower()
        if self._contains(sentence, self.statutory_definition_keywords):
            return "statutory_definition", "legal_authority"
        if self._contains(sentence, self.statutory_keywords):
            return "statutory_provision", "legal_authority"
        if self._contains(sentence, self.conclusion_keywords):
            return "court_conclusion", "reasoning_evidence"
        if self._contains(sentence, self.argument_keywords):
            return "party_argument", "argument_context"
        if self._contains(sentence, self.reasoning_keywords):
            return "legal_reasoning", "reasoning_evidence"
        if self._contains(sentence, self.rule_keywords):
            return "legal_rule", "reasoning_evidence"
        if any(keyword.lower() in lower for keyword in self.fact_keywords):
            return "fact_pattern", "factual_context"
        return "background", "background"

    def _contains(self, sentence: str, keywords: tuple[str, ...]) -> bool:
        lower = sentence.lower()
        return any(keyword.lower() in lower for keyword in keywords)


@dataclass
class GenericLegalParser:
    task_detector: LegalTaskDetector = field(default_factory=LegalTaskDetector)
    regex_extractor: LegalRegexExtractor = field(default_factory=LegalRegexExtractor)
    role_classifier: LegalSentenceRoleClassifier = field(default_factory=LegalSentenceRoleClassifier)
    legal_llm_fallback: bool = False
    legal_semantic_parser: LegalLLMSemanticParser | None = None
    debug_llm: bool = False

    def parse(self, text: str, seed_task: Task) -> tuple[Task, list[InformationUnit]]:
        task = self.task_detector.detect(text, seed_task)
        units = self.regex_extractor.extract(text)
        sentences = legal_sentence_splitter(text)
        background_candidates: list[dict] = []
        for sentence in sentences:
            category, role = self.role_classifier.classify(sentence["text"])
            if category == "background":
                background_candidates.append(sentence)
                continue
            if category == "background" and len(sentences) < 2:
                continue
            start, end = sentence["span"]
            units.append(
                InformationUnit(
                    uid="",
                    text=sentence["text"],
                    category=category,
                    role=role,
                    start=start,
                    end=end,
                    sensitivity=0.0,
                    task_dependency=0.0,
                    metadata={"source": ["legal_sentence_rule"]},
                )
            )
        if self.legal_llm_fallback and self.legal_semantic_parser is not None and self._should_use_llm(sentences, background_candidates):
            labels = self.legal_semantic_parser.parse(text, background_candidates, units)
            units.extend(self._llm_units(background_candidates, labels))
        if not units and background_candidates:
            candidate = background_candidates[0]
            start, end = candidate["span"]
            units.append(
                InformationUnit(
                    uid="",
                    text=candidate["text"],
                    category="background",
                    role="background",
                    start=start,
                    end=end,
                    sensitivity=0.0,
                    task_dependency=0.0,
                    metadata={"source": ["legal_sentence_fallback"]},
                )
            )
        return task, self._finalize(units)

    def _should_use_llm(self, sentences: list[dict], background_candidates: list[dict]) -> bool:
        return bool(sentences) and len(background_candidates) / max(len(sentences), 1) >= 0.5

    def _llm_units(self, candidates: list[dict], labels: list[dict]) -> list[InformationUnit]:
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
                InformationUnit(
                    uid="",
                    text=candidate["text"],
                    category=label["semantic_category"],
                    role=label["role"],
                    start=start,
                    end=end,
                    sensitivity=0.0,
                    task_dependency=0.0,
                    metadata={"source": ["legal_llm_sentence"]},
                )
            )
        return units

    def _finalize(self, units: list[InformationUnit]) -> list[InformationUnit]:
        result: list[InformationUnit] = []
        seen: set[str] = set()
        for unit in sorted(units, key=lambda item: (item.start if item.start is not None else 10**9, item.semantic_category)):
            if unit.raw_content in seen:
                continue
            unit.sensitivity = 0.0
            unit.task_dependency = 0.0
            result.append(unit)
            seen.add(unit.raw_content)
        for index, unit in enumerate(result, start=1):
            unit.uid = f"I{index}"
        return result
