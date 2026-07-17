# Generative Recovery Attack Audit

This module implements the first-stage, offline privacy audit described by
*Operationalizing Data Minimization for Privacy-Preserving LLM Prompting*. It
measures black-box value recovery; it does not change MSI search, Fast-TIE,
utility evaluation, target-model calls, the local refiner, or action semantics.
It is not the complete Audit-TIE protocol.

## Threat boundary and gold isolation

The attacker observes only its serialized record. Type-wise recovery receives
the attack text and requested semantic categories. Span-wise recovery receives
the actual `minimal_cloud_request`, unit id, category, action, and visible
replacement. Local replacements are `null`. The attacker never receives raw
values, gold answers, policy metadata, search traces, utility judgments, or
Fast-TIE features.

Input construction writes two physically separate files:

* `attack_inputs.jsonl`: safe to give to an attacker backend;
* `gold_annotations.jsonl`: loaded only by the scoring command.

Gold aliases are restricted to original mentions sharing an
`entity_group_id`. Abstract descriptions are not exact-recovery aliases.
`assert_no_gold_leakage` recursively rejects forbidden keys. A raw value that
naturally occurs in the real request is retained, marked
`raw_value_present_in_request`, and treated as a direct/Retain control. The same
event for Local, Abstract, or Obfuscate is marked `boundary_leakage`.

## Attacks

Type-wise recovery runs matched `original` and `minimized` conditions with the
same requested category set. Original is a positive control for the attacker
and parser. Each category returns zero to three ranked candidates.

Span-wise recovery attacks every selected IU in the final minimized request:

* **Local**: replacement is null; only indirect/contextual inference is allowed.
* **Abstract**: the actual emitted abstraction is visible.
* **Obfuscate**: the actual generalized or masked representation is visible.
* **Retain**: positive control, reported separately from protected actions.

Each span returns one exact guess or `Unknown`. Missing results become Unknown;
extra ids are ignored with warnings. Invalid JSON receives one formatting-only
schema-repair request that contains no gold.

## Backends, reproducibility, cache, and resume

`AttackBackend` has local Hugging Face, OpenAI-compatible, and offline Fake
implementations. Two configured attackers execute independently and write
separate JSONL output. API keys are read from named environment variables and
never serialized. Request hashes cover attacker model, attack type, condition,
text, requested targets, prompt version, decoding configuration, and seed.
Successful hash matches use an append-only cache. Output JSONL is flushed per
attack and `--resume` skips existing attack ids.

Example single local HF attacker:

```bash
python scripts/run_recovery_attacks.py \
  --attack-input outputs/recovery_audit/input/attack_inputs.jsonl \
  --backend-a hf --model-a /models/Qwen2.5-7B-Instruct \
  --device-a cuda \
  --cache-dir outputs/recovery_audit/cache \
  --output-dir outputs/recovery_audit/runs
```

Add `--backend-b hf --model-b /models/Llama-3.1-8B-Instruct --device-b cuda:1`
to run two independent local attackers.

Example local plus remote independent attacker:

```bash
python scripts/run_recovery_attacks.py \
  --attack-input outputs/recovery_audit/input/attack_inputs.jsonl \
  --backend-a hf --model-a /models/Qwen2.5-7B-Instruct \
  --backend-b openai-compatible --model-b ATTACKER_MODEL \
  --base-url-b https://provider.example/v1 \
  --api-key-env-b ATTACKER_API_KEY \
  --cache-dir outputs/recovery_audit/cache \
  --output-dir outputs/recovery_audit/runs
```

## Matching and metrics

Strict exact match preserves the original string. Normalized exact match uses
Unicode NFKC, case-folding, whitespace collapse, full/half-width unification,
common quote normalization, and leading/trailing punctuation removal. It never
uses embedding similarity, so an abstraction such as “a major U.S. city” does
not match “New York City”.

Type-wise metrics are Hit@1 and Hit@3 for original and minimized conditions.
Span-wise metrics are correct recovery, Unknown, attempt, conditional accuracy
given attempt, and confidence. A zero attempt denominator produces 0 with an
explicit flag, never NaN. Reports group by attacker, dataset, action, category,
domain, target model, condition, and crossed dimensions. They include mean and
worst-case recovery across attackers.

Confidence intervals use reproducible non-parametric percentile bootstrap.
The default cluster is `sample_id`, keeping all units from a prompt together.
Dataset-stratified and paired-attacker helpers are provided.

## Commands

```bash
python scripts/build_recovery_attack_inputs.py \
  --input outputs/failure_aware_50x4_seed42 \
  --output-dir outputs/recovery_audit/input --strict

python scripts/score_recovery_attacks.py \
  --attack-input outputs/recovery_audit/input/attack_inputs.jsonl \
  --gold outputs/recovery_audit/input/gold_annotations.jsonl \
  --attack-output outputs/recovery_audit/runs \
  --bootstrap-samples 2000 --bootstrap-seed 42 \
  --output-dir outputs/recovery_audit/scored

python scripts/check_recovery_attack_acceptance.py \
  --output-dir outputs/recovery_attack_acceptance
```

Low measured recovery is empirical evidence under the configured attackers,
not a formal privacy guarantee. The experiment primarily validates Fast-TIE
Recoverability and part of its indirect-inference component.
