import unittest
import warnings
from contextlib import redirect_stderr
from io import StringIO

from te_msi import Task
from te_msi.parser.iu_pipeline import InformationUnitPipeline
from te_msi.parser.legal_casehold_parser import LegalCaseHOLDTemplateParser, LegalLLMSemanticParser, legal_sentence_splitter


CASEHOLD_PROMPT = (
    "Drapeau's cohorts, the cohort would be a \"victim\" of making the bomb. "
    "Further, firebombs are inherently dangerous. There is no peaceful purpose for making a bomb. "
    "Felony offenses that involve explosives qualify as \"violent crimes\" for purposes of enhancing "
    "the sentences of career offenders. See 18 U.S.C. § 924(e)(2)(B)(ii) ... "
    "See United States v. Newman, 125 F.3d 863 (10th Cir.1997) (unpublished) (<HOLDING>); "
    "United States v. Dodge, 846 F.Supp. 181,"
)

FEDERAL_JURISDICTION_PROMPT = (
    "Inc., 415 U.S. 125, 127, 94 S.Ct. 1002, 39 L.Ed.2d 209 (1974) ... "
    "Indeed, the federal questions \"must be disclosed upon the face of the complaint, unaided by the answer or by the petition for removal.\" "
    "Gully v. First Nat'l Bank, 299 U.S. 109, 113, 57 S.Ct. 96, 81 L.Ed. 70 (1936). "
    "A federal defense cannot serve as the basis for federal jurisdiction. "
    "Caterpillar Inc. v. Williams, 482 U.S. 386, 393, 107 S.Ct. 2425, 96 L.Ed.2d 318 (1987) ... "
    "Similarly, federal jurisdiction cannot be predicated on a counterclaim. "
    "Holmes Group v. Vornado Air Circulation Sys., Inc., 535 U.S. 826, 831, 122 S.Ct. 1889, 153 L.Ed.2d 13 (2002)(<HOLDING>)"
)


class FailingExtractor:
    def parse(self, prompt, task):
        raise AssertionError("GLiNER should not be called for CaseHOLD templates")


class FailingSemanticParser:
    def parse(self, prompt, task, candidates):
        raise AssertionError("Llama should not be called for CaseHOLD templates")


class StaticLegalLLMClient:
    def generate(self, prompt):
        return """
        {
          "labels": [
            {"candidate_id": "S1", "semantic_category": "statutory_provision", "role": "legal_authority"},
            {"candidate_id": "S2", "semantic_category": "party_argument", "role": "argument_context"}
          ]
        }
        """


class BadJSONLegalLLMClient:
    def generate(self, prompt):
        return "this is not json"


class TruncatedJSONLegalLLMClient:
    def generate(self, prompt):
        return """
        Here is the output in the required JSON format:
        {
          "labels": [
            {"candidate_id": "S1", "semantic_category": "legal_rule", "role": "reasoning_evidence"},
            {"candidate_id": "S2", "semantic_category": "statutory_definition", "role": "legal_authority"},
            {"candidate_id": "S3", "semantic_category": "legal_reasoning",
        """


class LegalCaseHOLDParserTests(unittest.TestCase):
    def test_casehold_parser_basic(self):
        pipeline = InformationUnitPipeline(
            gliner_extractor=FailingExtractor(),
            semantic_parser=FailingSemanticParser(),
        )

        task, units = pipeline.parse_with_task(CASEHOLD_PROMPT, Task("iu_parse_demo", "general_qa", "answer the user request"))

        self.assertEqual(task.task_type, "legal_holding_selection")
        self.assertEqual(task.domain, "legal")
        self.assertEqual(task.instruction, "Select or infer the legal holding that fills <HOLDING>.")
        self.assertEqual(task.metadata["dataset"], "casehold")
        self.assertEqual(task.metadata["parser"], "legal_casehold_template")

        categories = {unit.semantic_category for unit in units}
        self.assertIn("holding_slot", categories)
        self.assertIn("statute_citation", categories)
        self.assertIn("case_citation", categories)
        self.assertIn("legal_rule", categories)
        self.assertIn("legal_reasoning", categories)
        self.assertNotEqual([unit.semantic_category for unit in units], ["prompt_content"])
        self.assertTrue(all(unit.privacy_risk == 0.0 for unit in units))
        self.assertTrue(all(unit.task_dependency == 0.0 for unit in units))

        by_text = {unit.raw_content: unit for unit in units}
        self.assertEqual(by_text["<HOLDING>"].role, "target_slot")
        self.assertEqual(by_text["<HOLDING>"].metadata["source"], ["casehold_marker"])
        self.assertIn("18 U.S.C. § 924(e)(2)(B)(ii)", by_text)
        self.assertIn("United States v. Newman, 125 F.3d 863 (10th Cir.1997)", by_text)
        self.assertIn("United States v. Dodge, 846 F.Supp. 181", by_text)

    def test_case_citation_does_not_swallow_previous_sentences(self):
        prompt = (
            "Drapeau cohorts were accused of making the bomb. "
            "Firebombs are inherently dangerous. "
            "See United States v. Newman, 125 F.3d 863 (10th Cir.1997) (<HOLDING>)."
        )

        _, units = LegalCaseHOLDTemplateParser().parse(prompt, Task("iu_parse_demo", "general_qa", "answer the user request"))

        case_units = [unit for unit in units if unit.semantic_category == "case_citation"]
        self.assertEqual([unit.raw_content for unit in case_units], ["United States v. Newman, 125 F.3d 863 (10th Cir.1997)"])

    def test_casehold_parser_no_holding(self):
        parser = LegalCaseHOLDTemplateParser()

        result = parser.parse("United States v. Dodge, 846 F.Supp. 181", Task("demo", "general_qa", "answer the user request"))

        self.assertIsNone(result)

    def test_casehold_federal_jurisdiction_rule(self):
        task, units = LegalCaseHOLDTemplateParser().parse(
            FEDERAL_JURISDICTION_PROMPT,
            Task("iu_parse_demo", "general_qa", "answer the user request"),
        )

        categories = {unit.semantic_category for unit in units}
        self.assertEqual(task.task_type, "legal_holding_selection")
        self.assertIn("holding_slot", categories)
        self.assertIn("legal_rule", categories)
        self.assertIn("case_citation", categories)
        self.assertNotEqual(categories, {"holding_slot"})
        self.assertTrue(all(unit.privacy_risk == 0.0 for unit in units))
        self.assertTrue(all(unit.task_dependency == 0.0 for unit in units))
        case_texts = [unit.raw_content for unit in units if unit.semantic_category == "case_citation"]
        self.assertIn("Gully v. First Nat'l Bank, 299 U.S. 109, 113, 57 S.Ct. 96, 81 L.Ed. 70 (1936)", case_texts)
        self.assertIn("Caterpillar Inc. v. Williams, 482 U.S. 386, 393, 107 S.Ct. 2425, 96 L.Ed.2d 318 (1987)", case_texts)
        self.assertIn("Holmes Group v. Vornado Air Circulation Sys., Inc., 535 U.S. 826, 831, 122 S.Ct. 1889, 153 L.Ed.2d 13 (2002)", case_texts)

    def test_casehold_rule_success_no_llm(self):
        parser = LegalCaseHOLDTemplateParser(legal_llm_fallback=True, legal_semantic_parser=FailingSemanticParser())

        task, units = parser.parse(CASEHOLD_PROMPT, Task("iu_parse_demo", "general_qa", "answer the user request"))

        self.assertEqual(task.task_type, "legal_holding_selection")
        self.assertGreaterEqual(len(units), 5)

    def test_casehold_low_confidence_triggers_llm(self):
        prompt = ("Background sentence without known legal keywords. " * 12) + "(<HOLDING>)"
        parser = LegalCaseHOLDTemplateParser()
        _, units = parser.parse(prompt, Task("iu_parse_demo", "general_qa", "answer the user request"))

        self.assertTrue(parser.need_llm_for_legal(prompt, units))

    def test_legal_sentence_splitter(self):
        text = (
            "The court considered 18 U.S.C. section text. "
            "See United States v. Newman, 125 F.3d 863 (10th Cir.1997). "
            "Dodge, 846 F.Supp. 181, was cited; the issue remained open."
        )

        sentences = legal_sentence_splitter(text)

        self.assertEqual(len(sentences), 4)
        self.assertIn("18 U.S.C. section text", sentences[0]["text"])
        self.assertIn("125 F.3d 863 (10th Cir.1997)", sentences[1]["text"])
        self.assertIn("846 F.Supp. 181", sentences[2]["text"])
        self.assertEqual(text[sentences[1]["span"][0] : sentences[1]["span"][1]], sentences[1]["text"])

    def test_llm_output_merge(self):
        prompt = (
            "Section 924 describes the relevant statutory term. "
            "The defendant argues the prior conviction applies. "
            "(<HOLDING>)"
        )
        parser = LegalCaseHOLDTemplateParser(
            legal_llm_fallback=True,
            legal_semantic_parser=LegalLLMSemanticParser(StaticLegalLLMClient()),
        )

        _, units = parser.parse(prompt, Task("iu_parse_demo", "general_qa", "answer the user request"))

        by_category = {unit.semantic_category: unit for unit in units}
        self.assertEqual(by_category["statutory_provision"].raw_content, "Section 924 describes the relevant statutory term.")
        self.assertEqual(by_category["statutory_provision"].role, "legal_authority")
        self.assertEqual(by_category["party_argument"].raw_content, "The defendant argues the prior conviction applies.")
        self.assertEqual(by_category["party_argument"].role, "argument_context")

    def test_debug_llm_output_warns_on_invalid_json(self):
        prompt = ("Background sentence without known legal keywords. " * 12) + "(<HOLDING>)"
        parser = LegalCaseHOLDTemplateParser(
            legal_llm_fallback=True,
            legal_semantic_parser=LegalLLMSemanticParser(BadJSONLegalLLMClient(), debug=True),
        )

        debug_output = StringIO()
        with redirect_stderr(debug_output):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _, units = parser.parse(prompt, Task("iu_parse_demo", "general_qa", "answer the user request"))

        self.assertTrue(units)
        self.assertTrue(any("Legal LLM JSON parse failed" in str(item.message) for item in caught))
        self.assertIn("Legal LLM prompt", debug_output.getvalue())
        self.assertIn("Legal LLM raw output", debug_output.getvalue())
        self.assertIn("JSON parse error", debug_output.getvalue())

    def test_llm_json_recovery(self):
        prompt = (
            "First candidate needs classification. "
            "Second candidate also needs classification. "
            "(<HOLDING>)"
        )
        parser = LegalCaseHOLDTemplateParser(
            legal_llm_fallback=True,
            legal_semantic_parser=LegalLLMSemanticParser(TruncatedJSONLegalLLMClient()),
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, units = parser.parse(prompt, Task("iu_parse_demo", "general_qa", "answer the user request"))

        categories = {unit.semantic_category for unit in units}
        self.assertIn("legal_rule", categories)
        self.assertIn("statutory_definition", categories)
        self.assertTrue(any("Legal LLM JSON parse failed" in str(item.message) for item in caught))


if __name__ == "__main__":
    unittest.main()
