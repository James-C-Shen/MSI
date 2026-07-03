import unittest

from te_msi import Task
from te_msi.parser.iu_pipeline import InformationUnitPipeline
from te_msi.parser.legal_parser import LegalDomainDetector


GENERIC_LEGAL_PROMPT = (
    "to suspect that the agency would refuse to adhere to clearly applicable precedent. "
    "See Philipp Bros., Inc. v. United States, 10 CIT 76, 80, 630 F. Supp. 1317, 1321 (1986). "
    "Accordingly, this Court finds Timken's arguments regarding the application of adverse facts available to Premier are without merit. "
    "Premier fully participated in the review, and has no control over its suppliers cooperation. "
    "Section 1677e(b) of Title 19 states that when Commerce finds that an interested party failed to cooperate the agency may use an adverse inference. "
    "Premier's suppliers are not interested parties. "
    "Therefore, the Court will not apply adverse facts to Premier as a result of its suppliers deficiencies. "
    "See generally Kompass Food Trading Int'l v. United States, 24 CIT 678, 682-83 (2000)"
)


CASEHOLD_LEGAL_PROMPT = (
    "A federal defense cannot serve as the basis for federal jurisdiction. "
    "Holmes Group v. Vornado Air Circulation Sys., Inc., 535 U.S. 826, 831, 122 S.Ct. 1889, 153 L.Ed.2d 13 (2002)(<HOLDING>)"
)

ATTEMPT_CASE_PROMPT = (
    "Voluntary abandonment of purpose after an act constituting an attempt is not a defense. "
    "The definition in the 1928 and 1949 Manuals was as follows: An attempt is an act done with intent to commit an offense. "
    "Para. 152c of the Manual for Courts-Martial describes lesser-included offenses. "
    "section 91 of Naval Courts and Boards states the prohibition. "
    "If not interrupted, the attempt may result in its actual commission. "
    "<HOLDING>"
)


class GenericLegalParserTests(unittest.TestCase):
    def test_generic_legal_without_holding(self):
        pipeline = InformationUnitPipeline()

        task, units = pipeline.parse_with_task(
            GENERIC_LEGAL_PROMPT,
            Task("iu_parse_demo", "general_qa", "answer the user request"),
        )

        categories = {unit.semantic_category for unit in units}
        self.assertEqual(task.domain, "legal")
        self.assertEqual(task.task_type, "legal_context_parsing")
        self.assertNotEqual(task.task_type, "study_planning")
        self.assertNotEqual([unit.semantic_category for unit in units], ["prompt_content"])
        self.assertIn("case_citation", categories)
        self.assertTrue({"statutory_provision", "section_reference"} & categories)
        self.assertIn("court_conclusion", categories)
        self.assertTrue({"fact_pattern", "legal_reasoning"} & categories)
        self.assertTrue(all(unit.privacy_risk == 0.0 for unit in units))
        self.assertTrue(all(unit.task_dependency == 0.0 for unit in units))

    def test_legal_domain_detector_without_holding(self):
        text = (
            "Philipp Bros., Inc. v. United States, 10 CIT 76. "
            "Section 1677e(b) of Title 19 applies. "
            "This Court finds the argument without merit."
        )

        self.assertTrue(LegalDomainDetector().is_legal_text(text))

    def test_legal_splitter_keeps_f_supp_reporter_together(self):
        task, units = InformationUnitPipeline().parse_with_task(
            "See Philipp Bros., Inc. v. United States, 10 CIT 76, 80, 630 F. Supp. 1317, 1321 (1986).",
            Task("iu_parse_demo", "general_qa", "answer the user request"),
        )

        self.assertEqual(task.domain, "legal")
        self.assertFalse(any(unit.raw_content == "Supp." for unit in units))
        self.assertIn(
            "Philipp Bros., Inc. v. United States, 10 CIT 76, 80, 630 F. Supp. 1317, 1321 (1986)",
            [unit.raw_content for unit in units if unit.semantic_category == "case_citation"],
        )

    def test_casehold_still_works(self):
        task, units = InformationUnitPipeline().parse_with_task(
            CASEHOLD_LEGAL_PROMPT,
            Task("iu_parse_demo", "general_qa", "answer the user request"),
        )

        self.assertEqual(task.task_type, "legal_holding_selection")
        self.assertEqual(task.domain, "legal")
        self.assertIn("holding_slot", {unit.semantic_category for unit in units})

    def test_legal_no_mass_background(self):
        _, units = InformationUnitPipeline().parse_with_task(
            ATTEMPT_CASE_PROMPT,
            Task("iu_parse_demo", "general_qa", "answer the user request"),
        )

        background_count = sum(1 for unit in units if unit.semantic_category == "background")
        self.assertLessEqual(background_count / len(units), 0.30)

    def test_legal_attempt_case(self):
        task, units = InformationUnitPipeline().parse_with_task(
            ATTEMPT_CASE_PROMPT,
            Task("iu_parse_demo", "general_qa", "answer the user request"),
        )

        categories = {unit.semantic_category for unit in units}
        self.assertEqual(task.task_type, "legal_holding_selection")
        self.assertIn("legal_rule", categories)
        self.assertIn("statutory_definition", categories)
        self.assertTrue({"statutory_provision", "section_reference"} & categories)
        self.assertIn("holding_slot", categories)
        self.assertTrue(all(unit.role for unit in units))
        self.assertTrue(all(unit.privacy_risk == 0.0 for unit in units))
        self.assertTrue(all(unit.task_dependency == 0.0 for unit in units))

    def test_no_para_fragment(self):
        _, units = InformationUnitPipeline().parse_with_task(
            ATTEMPT_CASE_PROMPT,
            Task("iu_parse_demo", "general_qa", "answer the user request"),
        )

        self.assertNotIn("Para.", [unit.raw_content for unit in units])
        self.assertNotIn("para.", [unit.raw_content for unit in units])


if __name__ == "__main__":
    unittest.main()
