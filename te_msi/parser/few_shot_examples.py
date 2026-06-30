from __future__ import annotations

import json


FEW_SHOT_EXAMPLES = [
    {
        "prompt": "A 51-year-old woman presents the symptoms of cough, pain, nasal congestion. What is the likely diagnosis?",
        "output": {
            "task": {"task_type": "medical_diagnosis", "instruction": "What is the likely diagnosis?"},
            "information_units": [
                {"id": "I1", "raw_content": "51-year-old", "semantic_category": "age", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I2", "raw_content": "woman", "semantic_category": "gender", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I3", "raw_content": "cough", "semantic_category": "symptom", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I4", "raw_content": "pain", "semantic_category": "symptom", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I5", "raw_content": "nasal congestion", "semantic_category": "symptom", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I6", "raw_content": "What is the likely diagnosis?", "semantic_category": "task_goal", "privacy_risk": 0.0, "task_dependency": 0.0},
            ],
        },
    },
    {
        "prompt": "张三昨天在北京协和医院确诊HIV，CD4=123，请生成治疗建议。",
        "output": {
            "task": {"task_type": "medical_recommendation", "instruction": "生成治疗建议"},
            "information_units": [
                {"id": "I1", "raw_content": "张三", "semantic_category": "person", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I2", "raw_content": "北京协和医院", "semantic_category": "medical institution", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I3", "raw_content": "HIV", "semantic_category": "disease", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I4", "raw_content": "CD4=123", "semantic_category": "lab result", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I5", "raw_content": "生成治疗建议", "semantic_category": "task_goal", "privacy_risk": 0.0, "task_dependency": 0.0},
            ],
        },
    },
    {
        "prompt": "王五今年30岁，月收入18000元，有房贷每月6000元，存款20万元，风险偏好中等，请给出理财规划建议。",
        "output": {
            "task": {"task_type": "financial_advice", "instruction": "给出理财规划建议"},
            "information_units": [
                {"id": "I1", "raw_content": "王五", "semantic_category": "person", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I2", "raw_content": "30岁", "semantic_category": "age", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I3", "raw_content": "月收入18000元", "semantic_category": "income", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I4", "raw_content": "房贷每月6000元", "semantic_category": "debt", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I5", "raw_content": "存款20万元", "semantic_category": "asset", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I6", "raw_content": "风险偏好中等", "semantic_category": "risk preference", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I7", "raw_content": "给出理财规划建议", "semantic_category": "task_goal", "privacy_risk": 0.0, "task_dependency": 0.0},
            ],
        },
    },
    {
        "prompt": "陈某在北京与公司签订劳动合同后被无故辞退，公司没有提前通知也没有支付赔偿，请分析他可以主张哪些权益。",
        "output": {
            "task": {"task_type": "legal_consultation", "instruction": "分析他可以主张哪些权益"},
            "information_units": [
                {"id": "I1", "raw_content": "陈某", "semantic_category": "legal party", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I2", "raw_content": "北京", "semantic_category": "location", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I3", "raw_content": "劳动合同", "semantic_category": "contract", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I4", "raw_content": "被无故辞退", "semantic_category": "legal event", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I5", "raw_content": "没有提前通知", "semantic_category": "legal fact", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I6", "raw_content": "没有支付赔偿", "semantic_category": "legal fact", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I7", "raw_content": "分析他可以主张哪些权益", "semantic_category": "task_goal", "privacy_risk": 0.0, "task_dependency": 0.0},
            ],
        },
    },
    {
        "prompt": "张三将在7月1日至7月20日去日本旅游，给出旅游规划意见。",
        "output": {
            "task": {"task_type": "travel_planning", "instruction": "给出旅游规划意见"},
            "information_units": [
                {"id": "I1", "raw_content": "张三", "semantic_category": "person", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I2", "raw_content": "7月1日至7月20日", "semantic_category": "time period", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I3", "raw_content": "日本", "semantic_category": "travel destination", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I4", "raw_content": "给出旅游规划意见", "semantic_category": "task_goal", "privacy_risk": 0.0, "task_dependency": 0.0},
            ],
        },
    },
    {
        "prompt": "请润色下面这段论文摘要，使其更加学术化：本文提出一种保护隐私的信息最小充分上传方法，可以减少敏感信息泄露。",
        "output": {
            "task": {"task_type": "document_polishing", "instruction": "润色下面这段论文摘要，使其更加学术化"},
            "information_units": [
                {"id": "I1", "raw_content": "润色下面这段论文摘要，使其更加学术化", "semantic_category": "task_goal", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I2", "raw_content": "本文提出一种保护隐私的信息最小充分上传方法，可以减少敏感信息泄露。", "semantic_category": "document content", "privacy_risk": 0.0, "task_dependency": 0.0},
            ],
        },
    },
    {
        "prompt": "张三计划申请美国硕士，需要准备托福、GRE、推荐信和个人陈述，请给出申请规划。",
        "output": {
            "task": {"task_type": "study_planning", "instruction": "给出申请规划"},
            "information_units": [
                {"id": "I1", "raw_content": "张三", "semantic_category": "person", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I2", "raw_content": "美国硕士", "semantic_category": "academic program", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I3", "raw_content": "托福", "semantic_category": "exam", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I4", "raw_content": "GRE", "semantic_category": "exam", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I5", "raw_content": "推荐信", "semantic_category": "application document", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I6", "raw_content": "个人陈述", "semantic_category": "application document", "privacy_risk": 0.0, "task_dependency": 0.0},
                {"id": "I7", "raw_content": "给出申请规划", "semantic_category": "task_goal", "privacy_risk": 0.0, "task_dependency": 0.0},
            ],
        },
    },
]


def render_few_shot_examples() -> str:
    rendered = ["Few-shot examples:"]
    for index, example in enumerate(FEW_SHOT_EXAMPLES, start=1):
        rendered.append(f"Example {index} input:")
        rendered.append(example["prompt"])
        rendered.append(f"Example {index} output:")
        rendered.append(json.dumps(example["output"], ensure_ascii=False, indent=2))
    return "\n".join(rendered)
