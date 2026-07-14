import unittest

from te_msi import InformationUnit, Task
from te_msi.parser.iu_pipeline import InformationUnitPipeline


class StaticExtractor:
    def __init__(self, units):
        self.units = units
        self.loaded = False

    def preload(self):
        self.loaded = True

    def parse(self, prompt, task):
        return list(self.units)


class StaticSemanticParser:
    def __init__(self, task, units):
        self.task = task
        self.units = units
        self.loaded = False
        self.seen_candidates = []

    def preload(self):
        self.loaded = True

    def parse(self, prompt, task, candidates):
        self.seen_candidates = list(candidates)
        return self.task, list(self.units)


class FailingGLiNERExtractor:
    def preload(self):
        raise TimeoutError("simulated tokenizer download timeout")

    def parse(self, prompt, task):
        raise AssertionError("failed GLiNER extractor should be disabled after preload failure")


class InformationUnitPipelineTests(unittest.TestCase):
    def test_pipeline_merges_regex_gliner_and_semantic_units(self):
        prompt = "A 51-year-old woman has HbA1c=8.2 and diabetes. What is the likely diagnosis?"
        seed_task = Task("demo", "general_qa", "answer the user request")
        semantic_task = Task("demo", "medical_diagnosis", "What is the likely diagnosis?")
        regex_extractor = StaticExtractor(
            [
                InformationUnit("R1", "51-year-old", "age", start=2, end=13),
                InformationUnit("R2", "HbA1c=8.2", "lab_indicator", start=24, end=33),
            ]
        )
        gliner_extractor = StaticExtractor(
            [
                InformationUnit("G1", "woman", "gender", start=14, end=19),
                InformationUnit("G2", "diabetes", "disease", start=38, end=46),
            ]
        )
        semantic_parser = StaticSemanticParser(
            semantic_task,
            [
                InformationUnit("S1", "HbA1c=8.2", "reasoning_evidence"),
                InformationUnit("S2", "What is the likely diagnosis?", "task_goal"),
            ],
        )
        pipeline = InformationUnitPipeline(
            regex_extractor=regex_extractor,
            gliner_extractor=gliner_extractor,
            semantic_parser=semantic_parser,
        )

        task, units = pipeline.parse_with_task(prompt, seed_task)

        self.assertEqual(task.task_type, "medical_diagnosis")
        self.assertEqual(task.instruction, "What is the likely diagnosis?")
        self.assertEqual(
            [(unit.uid, unit.raw_content, unit.semantic_category) for unit in units],
            [
                ("I1", "51-year-old", "age"),
                ("I2", "woman", "gender"),
                ("I3", "HbA1c=8.2", "reasoning_evidence"),
                ("I4", "diabetes", "diagnosis"),
                ("I5", "What is the likely diagnosis?", "task_goal"),
            ],
        )
        self.assertTrue(all(unit.privacy_risk == 0.0 for unit in units))
        self.assertTrue(all(unit.task_dependency == 0.0 for unit in units))
        diabetes = next(unit for unit in units if unit.raw_content == "diabetes")
        self.assertEqual(diabetes.metadata["original_semantic_category"], "disease")
        self.assertEqual([unit.raw_content for unit in semantic_parser.seen_candidates], ["51-year-old", "woman", "HbA1c=8.2", "diabetes"])

    def test_pipeline_preloads_all_model_backed_components(self):
        pipeline = InformationUnitPipeline(
            regex_extractor=StaticExtractor([]),
            gliner_extractor=StaticExtractor([]),
            semantic_parser=StaticSemanticParser(Task("demo", "general_qa", "answer the user request"), []),
        )

        pipeline.preload()

        self.assertTrue(pipeline.regex_extractor.loaded)
        self.assertTrue(pipeline.gliner_extractor.loaded)
        self.assertTrue(pipeline.semantic_parser.loaded)

    def test_pipeline_deduplicates_category_aliases_at_the_same_span(self):
        prompt = "The patient has hypertension. What is the likely diagnosis?"
        pipeline = InformationUnitPipeline(
            regex_extractor=StaticExtractor(
                [InformationUnit("R1", "hypertension", "diagnosis", start=16, end=28)]
            ),
            gliner_extractor=StaticExtractor(
                [InformationUnit("G1", "hypertension", "disease", start=16, end=28)]
            ),
            semantic_parser=None,
        )

        _, units = pipeline.parse_with_task(
            prompt,
            Task("demo", "medical_diagnosis", "Select the best answer", domain="medical"),
        )

        self.assertEqual(
            [(unit.raw_content, unit.semantic_category) for unit in units],
            [("hypertension", "diagnosis")],
        )

    def test_pipeline_disables_gliner_when_preload_fails(self):
        prompt = "A 51-year-old woman presents the symptoms of cough. What is the likely diagnosis?"
        task = Task("demo", "medical_diagnosis", "What is the likely diagnosis?")
        pipeline = InformationUnitPipeline(
            regex_extractor=StaticExtractor([InformationUnit("R1", "51-year-old", "age", start=2, end=13)]),
            gliner_extractor=FailingGLiNERExtractor(),
            semantic_parser=None,
        )

        pipeline.preload()
        _, units = pipeline.parse_with_task(prompt, task)

        self.assertIsNone(pipeline.gliner_extractor)
        self.assertEqual([(unit.uid, unit.raw_content, unit.semantic_category) for unit in units], [("I1", "51-year-old", "age")])

    def test_legal_structure_and_nested_entity_are_both_preserved(self):
        prompt = (
            "The Michigan courts recognize wrongful discharge. "
            "See Example v. Acme Corporation, 123 U.S. 456 (<HOLDING>)."
        )
        pipeline = InformationUnitPipeline(gliner_extractor=None, semantic_parser=None)

        task, units = pipeline.parse_with_task(prompt, Task("demo", "general_qa", "answer the user request"))

        categories = {unit.semantic_category for unit in units}
        self.assertEqual(task.task_type, "legal_holding_selection")
        self.assertIn("holding_slot", categories)
        self.assertIn("case_citation", categories)
        self.assertIn("organization", categories)
        self.assertIn("Acme Corporation", [unit.raw_content for unit in units])


if __name__ == "__main__":
    unittest.main()
