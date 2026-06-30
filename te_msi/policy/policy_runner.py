from __future__ import annotations

from te_msi.cloud.local_mock_llm import LocalMockCloudLLM, LocalMockFusion
from te_msi.exposure.tie import RuleBasedTIEEstimator
from te_msi.parser.rule_parser import RuleInformationParser
from te_msi.parser.task_semantic_parser import RuleBasedTaskSemanticParser
from te_msi.schemas import Action, InferenceResult, InformationUnit, Policy, Task
from te_msi.transforms.cloud_observation import CloudObservationBuilder
from te_msi.utility.utility_estimator import RuleBasedUtilityEstimator
from te_msi.policy.backward_verifier import BackwardMinimalityVerifier
from te_msi.policy.progressive_disclosure import ProgressiveDisclosure


def build_rule_based_policy(units: list[InformationUnit], task: Task) -> Policy:
    actions: dict[str, Action] = {}
    for unit in units:
        if unit.task_dependency < 0.2:
            actions[unit.uid] = Action.LOCAL
        elif unit.sensitivity >= 0.8 and unit.task_dependency >= 0.8:
            actions[unit.uid] = Action.OBFUSCATE
        elif unit.sensitivity >= 0.6:
            actions[unit.uid] = Action.ABSTRACT
        else:
            actions[unit.uid] = Action.CLOUD
    return Policy(actions)


class PolicyRunner:
    def __init__(
        self,
        parser,
        semantic_parser,
        observation_builder,
        utility_estimator,
        tie_estimator,
        progressive_disclosure,
        backward_verifier,
        cloud_client,
        local_fusion,
    ) -> None:
        self.parser = parser
        self.semantic_parser = semantic_parser
        self.observation_builder = observation_builder
        self.utility_estimator = utility_estimator
        self.tie_estimator = tie_estimator
        self.progressive_disclosure = progressive_disclosure
        self.backward_verifier = backward_verifier
        self.cloud_client = cloud_client
        self.local_fusion = local_fusion

    def run(self, prompt: str, task: Task) -> InferenceResult:
        units = self.semantic_parser.enrich(self.parser.parse(prompt, task), task)
        initial_policy = build_rule_based_policy(units, task)
        policy = self.progressive_disclosure.run(units, task, initial_policy=initial_policy)
        policy = self.backward_verifier.verify(units, task, policy)
        observation = self.observation_builder.build(units, task, policy)
        exposure = self.tie_estimator.compute(units, task, policy)
        utility_pred = self.utility_estimator.predict(task, observation)
        cloud_output = self.cloud_client.generate(task, observation)
        final_output = self.local_fusion.fuse(task, units, policy, cloud_output)
        return InferenceResult(
            task=task,
            prompt=prompt,
            units=units,
            policy=policy,
            cloud_observation=observation,
            exposure=exposure,
            utility_pred=utility_pred,
            cloud_output=cloud_output,
            final_output=final_output,
        )


def build_default_runner() -> PolicyRunner:
    utility = RuleBasedUtilityEstimator()
    tie = RuleBasedTIEEstimator()
    return build_runner(parser=RuleInformationParser(), utility=utility, tie=tie)


def build_runner(parser, utility=None, tie=None) -> PolicyRunner:
    utility = utility or RuleBasedUtilityEstimator()
    tie = tie or RuleBasedTIEEstimator()
    return PolicyRunner(
        parser=parser,
        semantic_parser=RuleBasedTaskSemanticParser(),
        observation_builder=CloudObservationBuilder(),
        utility_estimator=utility,
        tie_estimator=tie,
        progressive_disclosure=ProgressiveDisclosure(utility, tie),
        backward_verifier=BackwardMinimalityVerifier(utility, tie),
        cloud_client=LocalMockCloudLLM(),
        local_fusion=LocalMockFusion(),
    )
