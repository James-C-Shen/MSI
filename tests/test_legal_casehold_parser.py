import unittest

from te_msi import Task
from te_msi.parser.iu_pipeline import InformationUnitPipeline
from te_msi.parser.legal_casehold_parser import LegalCaseHOLDTemplateParser


CASEHOLD_PROMPT = (
    "Drapeau's cohorts, the cohort would be a \"victim\" of making the bomb. "
    "Further, firebombs are inherently dangerous. There is no peaceful purpose for making a bomb. "
    "Felony offenses that involve explosives qualify as \"violent crimes\" for purposes of enhancing "
    "the sentences of career offenders. See 18 U.S.C. § 924(e)(2)(B)(ii) ... "
    "See United States v. Newman, 125 F.3d 863 (10th Cir.1997) (unpublished) (<HOLDING>); "
    "United States v. Dodge, 846 F.Supp. 181,"
)


class FailingExtractor:
    def parse(self, prompt, task):
        raise AssertionError("GLiNER should not be called for CaseHOLD templates")


class FailingSemanticParser:
    def parse(self, prompt, task, candidates):
        raise AssertionError("Llama should not be called for CaseHOLD templates")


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

    def test_casehold_parser_no_holding(self):
        parser = LegalCaseHOLDTemplateParser()

        result = parser.parse("United States v. Dodge, 846 F.Supp. 181", Task("demo", "general_qa", "answer the user request"))

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
