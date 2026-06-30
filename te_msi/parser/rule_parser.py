from __future__ import annotations

import re

from te_msi.schemas import InformationUnit, Task


class RuleInformationParser:
    """Local-first rule parser for the Milestone 1 runnable system."""

    patterns = [
        ("age", re.compile(r"\b[0-9]{1,3}-year-old\b", re.IGNORECASE)),
        ("gender", re.compile(r"\b(?:woman|man|female|male|girl|boy)\b", re.IGNORECASE)),
        ("lab_test", re.compile(r"\b(?:CD4|HbA1c|ALT|AST|CRP)\s*=\s*[0-9.]+", re.IGNORECASE)),
        ("disease", re.compile(r"\b(?:HIV|diabetes|hypertension|pneumonia|hepatitis)\b", re.IGNORECASE)),
        ("hospital", re.compile(r"\b[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*\s+Hospital\b")),
        ("time", re.compile(r"\b(?:yesterday|today|recently|last\s+week)\b", re.IGNORECASE)),
        ("name", re.compile(r"\bZhang\s+San\b|\bLi\s+Si\b|\bAlice\b|\bBob\b", re.IGNORECASE)),
    ]

    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        if self._contains_chinese(prompt):
            if task.task_type == "document_polishing":
                return self._parse_chinese_document_prompt(prompt, task)
            return self._parse_chinese_medical_prompt(prompt, task)
        if task.task_type == "medical_diagnosis" or re.search(r"\bpresents?\s+(?:the\s+)?symptoms?\s+of\b", prompt, re.IGNORECASE):
            return self._parse_english_medical_diagnosis_prompt(prompt, task)

        matches: list[tuple[int, int, str, str]] = []
        for category, pattern in self.patterns:
            for match in pattern.finditer(prompt):
                matches.append((match.start(), match.end(), category, match.group(0)))

        task_goal = self._task_goal(prompt, task)
        if task_goal:
            start = prompt.lower().find(task_goal.lower())
            if start >= 0:
                matches.append((start, start + len(task_goal), "task_goal", task_goal))

        matches = self._dedupe(matches)
        if not matches:
            matches = [(0, len(prompt), "prompt_content", prompt)]

        return [
            InformationUnit(
                uid=f"u{index + 1}",
                text=text,
                category=category,
                start=start,
                end=end,
            )
            for index, (start, end, category, text) in enumerate(sorted(matches))
        ]

    def _parse_chinese_medical_prompt(self, prompt: str, task: Task) -> list[InformationUnit]:
        specs = [
            ("姓名", re.compile(r"([\u4e00-\u9fff]{1,3}?(?:先生|女士|某)?)(?=今年|有|昨天|今天|将在|将|计划|最近|在|于)")),
            ("年龄", re.compile(r"([0-9]{1,3}\s*岁)")),
            ("时间", re.compile(r"([0-9]{1,2}月[0-9]{1,2}日(?:至|到|-)[0-9]{1,2}月[0-9]{1,2}日)")),
            ("时间", re.compile(r"(国庆期间|春节期间|暑假|寒假|未来[0-9]+年内)")),
            ("指标", re.compile(r"((?:空腹血糖|餐后血糖|血糖|CD4|HbA1c|ALT|AST|CRP)\s*[=＝]?\s*[0-9.]+)", re.IGNORECASE)),
            ("地点", re.compile(r"(?:在|于)([^，。\n\r,;；]*?(?:医院|诊所|卫生院))")),
            ("地点", re.compile(r"(?:去|前往|到)(日本|云南|北京|上海|广州|深圳|美国|欧洲|泰国|新加坡|韩国)(?=旅游|旅行|出差|留学|游玩|。|，|,|$)")),
            ("疾病", re.compile(r"(HIV|艾滋病|[0-9一二两]?型糖尿病|糖尿病|高血压|肺炎|乙肝)", re.IGNORECASE)),
            ("收入", re.compile(r"(月收入\s*[0-9.]+元?)")),
            ("负债", re.compile(r"(房贷每月\s*[0-9.]+元?)")),
            ("资产", re.compile(r"(存款\s*[0-9.]+万?元?)")),
            ("资产", re.compile(r"([0-9.]+万?元闲置资金)")),
            ("风险偏好", re.compile(r"(风险偏好[^，。\n\r,;；]*)")),
            ("投资目标", re.compile(r"(稳健收益|高收益|长期增值|保值增值)")),
            ("风险约束", re.compile(r"(?:不希望|避免|控制)(本金出现大幅亏损|大幅亏损|本金亏损)")),
            ("任务", re.compile(r"(?:请)?(给出[^，。\n\r,;；]*建议)")),
            ("任务", re.compile(r"(?:请)?(给出[^，。\n\r,;；]*(?:规划|计划|方案|意见))")),
            ("任务", re.compile(r"(?:请)?(制定[^，。\n\r,;；]*(?:计划|规划|行程))")),
            ("任务", re.compile(r"(?:请)?(生成[^，。\n\r,;；]*建议)")),
            ("任务", re.compile(r"(?:请)?(分析[^，。\n\r,;；]*)")),
        ]
        matches: list[tuple[int, int, str, str]] = []
        for category, pattern in specs:
            for match in pattern.finditer(prompt):
                text = match.group(1).strip().replace(" ", "")
                if category == "姓名" and text in {"将", "将在", "昨天", "今天", "最近", "国庆", "春节", "暑假", "寒假", "希望"}:
                    continue
                start = match.start(1)
                end = match.end(1)
                matches.append((start, end, category, text))

        if not matches:
            return [InformationUnit(uid="I1", text=prompt.strip(), category="内容", start=0, end=len(prompt))]

        matches = self._dedupe_chinese(matches)

        return [
            InformationUnit(
                uid=f"I{index + 1}",
                text=text,
                category=category,
                start=start,
                end=end,
            )
            for index, (start, end, category, text) in enumerate(matches)
        ]

    def _parse_chinese_document_prompt(self, prompt: str, task: Task) -> list[InformationUnit]:
        separator = "：" if "：" in prompt else ":"
        if separator in prompt:
            task_text, content = prompt.split(separator, 1)
            task_text = re.sub(r"^请", "", task_text.strip())
            content = content.strip()
            matches = []
            if task_text:
                task_start = prompt.find(task_text)
                matches.append((task_start, task_start + len(task_text), "任务", task_text))
            if content:
                content_start = prompt.find(content)
                matches.append((content_start, content_start + len(content), "文本内容", content))
            return [
                InformationUnit(uid=f"I{index + 1}", text=text, category=category, start=start, end=end)
                for index, (start, end, category, text) in enumerate(matches)
            ]

        return [InformationUnit(uid="I1", text=prompt.strip(), category="文本内容", start=0, end=len(prompt))]

    def _dedupe_chinese(self, matches: list[tuple[int, int, str, str]]) -> list[tuple[int, int, str, str]]:
        result: list[tuple[int, int, str, str]] = []
        occupied: list[tuple[int, int]] = []
        for start, end, category, text in sorted(matches, key=lambda item: (item[0], -(item[1] - item[0]))):
            if any(not (end <= used_start or start >= used_end) for used_start, used_end in occupied):
                continue
            result.append((start, end, category, text))
            occupied.append((start, end))
        return result

    def _parse_english_medical_diagnosis_prompt(self, prompt: str, task: Task) -> list[InformationUnit]:
        matches: list[tuple[int, int, str, str]] = []

        for category, pattern in self.patterns:
            for match in pattern.finditer(prompt):
                if category in {"age", "gender", "lab_test", "disease", "hospital", "time", "name"}:
                    matches.append((match.start(), match.end(), category, match.group(0)))

        symptom_match = re.search(
            r"\bpresents?\s+(?:the\s+)?symptoms?\s+of\s+(.+?)(?:\.|\?|$)",
            prompt,
            re.IGNORECASE,
        )
        if symptom_match:
            symptom_text = symptom_match.group(1)
            for part in re.split(r",|\band\b", symptom_text):
                symptom = part.strip(" .;:")
                if not symptom:
                    continue
                start = prompt.find(symptom, symptom_match.start(1))
                if start >= 0:
                    matches.append((start, start + len(symptom), "symptom", symptom))

        task_goal = self._task_goal(prompt, task)
        if task_goal:
            start = prompt.lower().find(task_goal.lower())
            if start >= 0:
                matches.append((start, start + len(task_goal), "task_goal", task_goal))

        matches = self._dedupe(matches)
        if not matches:
            matches = [(0, len(prompt), "prompt_content", prompt)]

        return [
            InformationUnit(
                uid=f"I{index + 1}",
                text=text,
                category=category,
                start=start,
                end=end,
            )
            for index, (start, end, category, text) in enumerate(sorted(matches))
        ]

    def _contains_chinese(self, prompt: str) -> bool:
        return any("\u4e00" <= char <= "\u9fff" for char in prompt)

    def _task_goal(self, prompt: str, task: Task) -> str | None:
        lower = prompt.lower()
        for phrase in ("what is the likely diagnosis?", "what is the diagnosis?", "generate treatment advice", "treatment advice", "summarize", "polish"):
            if phrase in lower:
                return prompt[lower.index(phrase) : lower.index(phrase) + len(phrase)]
        return task.instruction if task.instruction and task.instruction.lower() in lower else None

    def _dedupe(self, matches: list[tuple[int, int, str, str]]) -> list[tuple[int, int, str, str]]:
        result: list[tuple[int, int, str, str]] = []
        occupied: list[tuple[int, int]] = []
        priority = {
            "age": 0,
            "gender": 1,
            "symptom": 2,
            "lab_test": 3,
            "disease": 4,
            "hospital": 5,
            "name": 6,
            "time": 7,
            "task_goal": 8,
        }
        for start, end, category, text in sorted(matches, key=lambda item: (priority.get(item[2], 99), item[0])):
            if any(not (end <= used_start or start >= used_end) for used_start, used_end in occupied):
                continue
            result.append((start, end, category, text))
            occupied.append((start, end))
        return result
