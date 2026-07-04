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

    # Tourism / travel domain patterns (MultiWOZ-style: hotel, restaurant, train, taxi, attraction)
    _travel_patterns = [
        ("hotel_star", re.compile(r"(\d[\-\s]?star(?:\s+hotel)?)", re.IGNORECASE)),
        ("hotel_feature", re.compile(r"(free\s+wifi|wifi|parking|free\s+parking|swimming\s+pool|gym|breakfast\s+included)", re.IGNORECASE)),
        ("price_range", re.compile(r"\b(cheap|moderate|expensive|luxury|budget|affordable)\b", re.IGNORECASE)),
        ("restaurant_type", re.compile(r"(Italian|Chinese|Indian|Japanese|French|Thai|Mexican|vegetarian|vegan)\s+(?:restaurant|food|cuisine|place)", re.IGNORECASE)),
        ("restaurant_type", re.compile(r"\b(Italian|Chinese|Indian|Japanese|French|Thai|Mexican|vegetarian|vegan)\b(?=\s+(?:restaurant|food|cuisine|place|dinner|lunch))", re.IGNORECASE)),
        ("people_count", re.compile(r"(?:for|table for|book for|table for)\s+(\d+)\s*(?:people|persons?)?", re.IGNORECASE)),
        ("time_specific", re.compile(r"(?:at|by|before|after|around)\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", re.IGNORECASE)),
        ("transport_type", re.compile(r"\b(?:by\s+)?(train|taxi|bus|flight|underground|coach|car|Uber|tickets?)\b", re.IGNORECASE)),
        ("price_range", re.compile(r"\b(mid-range|midrange|cheap|moderate|expensive|luxury|budget|affordable)\b", re.IGNORECASE)),
        ("requirement", re.compile(r"(must-see|must-visit|popular|recommended|best|top-rated)", re.IGNORECASE)),
        ("location", re.compile(r"\b(London|Cambridge|Bath|Oxford|Edinburgh|Manchester|York|Brighton|Bristol|Cardiff|Glasgow)\b")),
        ("location", re.compile(r"(?:in|to|near|at|visiting)\s+(the\s+(?:city\s+)?(?:centre|center))", re.IGNORECASE)),
        ("station", re.compile(r"(Kings\s+Cross|King's\s+Cross|Paddington|Euston|Victoria|Waterloo|Liverpool\s+Street)\s*(?:Station)?", re.IGNORECASE)),
        ("day_of_week", re.compile(r"(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|weekend|weekday|tonight)", re.IGNORECASE)),
        ("attraction_type", re.compile(r"\b(museums?|galleries|park|church|cathedral|castle|garden|theatre|cinema|shopping|market|spa|Roman\s+Baths?)\b", re.IGNORECASE)),
    ]

    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        if self._contains_chinese(prompt):
            if task.task_type == "document_polishing":
                return self._parse_chinese_document_prompt(prompt, task)
            return self._parse_chinese_medical_prompt(prompt, task)
        if task.task_type == "medical_diagnosis" or re.search(r"\bpresents?\s+(?:the\s+)?symptoms?\s+of\b", prompt, re.IGNORECASE):
            return self._parse_english_medical_diagnosis_prompt(prompt, task)

        if task.task_type in ("travel_planning", "tourism") or self._is_travel_prompt(prompt):
            return self._parse_travel_prompt(prompt, task)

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

    def _is_travel_prompt(self, prompt: str) -> bool:
        """Detect tourism/travel prompts by keyword matching."""
        travel_keywords = [
            r"\bhotel\b", r"\brestaurant\b", r"\btrain\b", r"\btaxi\b",
            r"\bflight\b", r"\battraction\b", r"\bmuseum\b", r"\bbook\s+a\b",
            r"\btrip\b", r"\bvisit\b", r"\btravel\b", r"\btourism\b",
            r"\bweekend\b", r"\bholiday\b", r"\bvacation\b", r"\bticket\b",
            r"\bCambridge\b", r"\bBath\b", r"\bLondon\b",
        ]
        lower = prompt.lower()
        return any(re.search(kw, lower) for kw in travel_keywords)

    def _parse_travel_prompt(self, prompt: str, task: Task) -> list[InformationUnit]:
        """Parse tourism/travel prompts (MultiWOZ domains)."""
        matches: list[tuple[int, int, str, str]] = []

        # Run both general and travel-specific patterns
        all_patterns = list(self.patterns) + self._travel_patterns
        for category, pattern in all_patterns:
            try:
                for match in pattern.finditer(prompt):
                    text = match.group(1).strip() if pattern.groups > 0 else match.group(0).strip()
                    start = match.start(1) if pattern.groups > 0 else match.start(0)
                    end = match.end(1) if pattern.groups > 0 else match.end(0)
                    matches.append((start, end, category, text))
            except IndexError:
                for match in pattern.finditer(prompt):
                    matches.append((match.start(), match.end(), category, match.group(0)))

        # Extract task goal
        task_goal = self._task_goal(prompt, task)
        if task_goal:
            start = prompt.lower().find(task_goal.lower())
            if start >= 0:
                matches.append((start, start + len(task_goal), "task_goal", task_goal))

        # If no task_goal found via _task_goal, extract the intent clause
        if not task_goal:
            for phrase in (
                r"(?:looking\s+for|find|book|plan|recommend|search|call|order|reserve)\s+(?:me\s+)?(?:a\s+|an\s+|some\s+|two\s+|the\s+)?[a-z]+(?:\s+[a-z]+){0,3}(?=\s+(?:from|to|in|at|on|with|for|near|tonight|tomorrow|$|\?))",
                r"(?:i\s+)?(?:need|want|am\s+looking\s+for)\s+(?:a\s+|an\s+|some\s+|to\s+)?[a-z]+(?:\s+[a-z]+){0,3}(?=\s+(?:from|to|in|at|on|with|for|near|tonight|tomorrow|$))",
                r"(?:are\s+there|what\s+time\s+does|what\s+time\s+is|what\s+time|what|where|when|how|is\s+there)\s+.*?\?",
                r"(?:i\s+am\s+visiting|i'?\s*m\s+visiting).*?(?:\.|$)",
            ):
                m = re.search(phrase, prompt, re.IGNORECASE)
                if m:
                    task_text = m.group(0).strip()
                    if len(task_text) > 80:
                        task_text = task_text[:80]
                    start = m.start()
                    matches.append((start, start + len(task_text), "task_goal", task_text))
                    break

        matches = self._dedupe_travel(matches)
        if not matches:
            matches = [(0, len(prompt), "content", prompt)]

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

    def _dedupe_travel(self, matches: list[tuple[int, int, str, str]]) -> list[tuple[int, int, str, str]]:
        """Dedupe: task_goal allowed to contain smaller IUs; same-category deduped."""
        result: list[tuple[int, int, str, str]] = []
        priority = {
            "task_goal": 0, "location": 1, "station": 1,
            "transport_type": 2, "hotel_star": 3, "hotel_feature": 3,
            "restaurant_type": 3, "price_range": 4, "people_count": 4,
            "time_specific": 5, "day_of_week": 5, "time": 5,
            "attraction_type": 6, "requirement": 7,
            "age": 8, "gender": 8, "name": 9,
        }
        sorted_matches = sorted(matches, key=lambda item: (priority.get(item[2], 99), item[0]))

        # Add all non-task_goal items (dedup by same-category overlap)
        for start, end, category, text in sorted_matches:
            if category == "task_goal":
                continue
            # Only reject if overlaps with same-category item
            overlaps_same_cat = any(
                not (end <= used_start or start >= used_end)
                for used_start, used_end, used_cat in
                [(r[0], r[1], r[2]) for r in result if r[2] == category]
            )
            if overlaps_same_cat:
                continue
            result.append((start, end, category, text))

        # Add task_goal if one exists (always keep — it's essential)
        for start, end, category, text in sorted_matches:
            if category != "task_goal":
                continue
            result.append((start, end, category, text))
            break  # only one task_goal

        return result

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
