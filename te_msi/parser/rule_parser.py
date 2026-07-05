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
            r"\bitinerary\b", r"\bplan\s+(?:a|my|me)\s+(?:trip|travel)\b",
            r"\bdestination\b", r"\bdepart(?:ing|ure)?\b",
            r"\bCambridge\b", r"\bBath\b", r"\bLondon\b",
        ]
        lower = prompt.lower()
        return any(re.search(kw, lower) for kw in travel_keywords)

    # ---- MultiWOZ travel slot patterns (per domain) ----
    _hotel_slots = [
        ("stars",       re.compile(r"(\d[\-\s]?star)", re.IGNORECASE)),
        ("feature",     re.compile(r"(free\s+wifi|wifi|free\s+parking|parking|free\s+breakfast|breakfast\s+included|swimming\s+pool|gym|air\s+conditioning|ensuite|non-smoking)", re.IGNORECASE)),
        ("area",        re.compile(r"(?:in|near|around)\s+(the\s+(?:city\s+)?(?:centre|center)|downtown|north|south|east|west)", re.IGNORECASE)),
        ("internet",    re.compile(r"(?:free\s+)?(?:wifi|wi-fi|internet)", re.IGNORECASE)),
    ]
    _restaurant_slots = [
        ("food",        re.compile(r"\b(Italian|Chinese|Indian|Japanese|French|Thai|Mexican|British|Korean|Vietnamese|Mediterranean|vegetarian|vegan|seafood|steakhouse|bistro|American|Spanish|Greek|Turkish|Caribbean|Brazilian|Lebanese|Moroccan|Ethiopian|Peruvian|Argentinian)\b", re.IGNORECASE)),
        ("area",        re.compile(r"(?:in|near|around)\s+(the\s+(?:city\s+)?(?:centre|center)|downtown|north|south|east|west|midtown|uptown)", re.IGNORECASE)),
        ("book_people", re.compile(r"(?:for|table for|book for)\s+(\d+)\s*(?:people|persons?)?", re.IGNORECASE)),
    ]
    _train_slots = [
        ("departure",   re.compile(r"from\s+([A-Z][A-Za-z]+(?:\s+(?:Kings\s+Cross|King's\s+Cross|Paddington|Euston|Victoria|Waterloo|Liverpool\s+Street|St\s+Pancras|Street|Road|Avenue))?\s*(?:Station|Railway)?)(?=\s+(?:to|on|at|for|tomorrow|today|$))", re.IGNORECASE)),
        ("destination", re.compile(r"to\s+([A-Z][A-Za-z]+(?:\s+(?:Kings\s+Cross|King's\s+Cross|Paddington|Euston|Victoria|Waterloo|Liverpool\s+Street|St\s+Pancras|Street|Road|Avenue))?\s*(?:Station|Railway)?)(?=\s+(?:on|at|for|tomorrow|today|$|[.,;]))", re.IGNORECASE)),
        ("ticket_class", re.compile(r"\b(first[\-\s]class|standard|business)\b", re.IGNORECASE)),
    ]
    _taxi_slots = [
        ("departure",   re.compile(r"from\s+(the\s+(?:hotel|restaurant|station|airport|museum|[a-z]+(?:\s+[a-z]+){0,2}))", re.IGNORECASE)),
        ("destination", re.compile(r"to\s+(the\s+(?:hotel|restaurant|station|airport|museum|[a-z]+(?:\s+[a-z]+){0,2}))", re.IGNORECASE)),
        ("arrive_by",   re.compile(r"(?:arriving|arrive)\s+by\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", re.IGNORECASE)),
    ]
    _attraction_slots = [
        ("type",        re.compile(r"\b(museums?|galleries|park|church|cathedral|castle|gardens?|theatres?|cinemas?|shopping|market|spa|Roman\s+Baths?|palace|zoo|aquarium|stadium)\b", re.IGNORECASE)),
        ("area",        re.compile(r"(?:in|near|around)\s+(the\s+(?:city\s+)?(?:centre|center)|downtown|north|south|east|west)", re.IGNORECASE)),
    ]
    # Cross-domain slots (supports both UK MultiWOZ and US TravelPlanner)
    _common_travel_slots = [
        # US + UK major cities
        ("city", re.compile(r"\b(New\s+York|Los\s+Angeles|San\s+Francisco|San\s+Diego|Las\s+Vegas|Kansas\s+City|St\.\s*Petersburg|Myrtle\s+Beach|Salt\s+Lake\s+City|New\s+Orleans|San\s+Antonio|San\s+Jose|Santa\s+Fe|Palm\s+Springs|Long\s+Beach|Fort\s+Worth|Grand\s+Rapids|Des\s+Moines|Baton\s+Rouge|Colorado\s+Springs|Oklahoma\s+City)\b", re.IGNORECASE)),
        ("city", re.compile(r"\b(Chicago|Houston|Phoenix|Philadelphia|Seattle|Miami|Boston|Atlanta|Detroit|Dallas|Portland|Denver|Tampa|Orlando|Nashville|Austin|Memphis|Baltimore|Charlotte|Raleigh|Omaha|Tucson|Pensacola|Sarasota|Rockford|Oakland|Washington|London|Cambridge|Bath|Oxford|Edinburgh|Manchester|York|Brighton|Bristol|Cardiff|Glasgow|Liverpool|Birmingham|Paris|Tokyo|Sydney|Berlin|Rome|Madrid|Barcelona|Amsterdam|Toronto|Vancouver|Montreal|Singapore|Dubai|Beijing|Shanghai)\b")),
        # Date range: March 16th to March 18th, 2022 / from March 13th to March 15th
        ("date_range", re.compile(r"(?:(?:from\s+)?(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?(?:\s*,?\s*\d{4})?\s+(?:to|through|until|[\-–—])\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?(?:\s*,?\s*\d{4})?)", re.IGNORECASE)),
        ("date",        re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?(?:\s*,?\s*\d{4})?\b", re.IGNORECASE)),
        ("day",         re.compile(r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|weekend|weekday|tonight|tomorrow|today)\b", re.IGNORECASE)),
        ("specific_time", re.compile(r"(?:at|by|before|after|around)\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm|o'clock)?)", re.IGNORECASE)),
        ("price",       re.compile(r"\b(mid-range|midrange|cheap|moderate|expensive|luxury|budget|affordable|free)\b", re.IGNORECASE)),
        ("budget",      re.compile(r"(?:budget\s+(?:of\s+)?|within\s+(?:a\s+)?budget\s+(?:of\s+)?)\$?([\d,]+)", re.IGNORECASE)),
        # People: single person / 2 people / for 1 person / one person
        ("people_count", re.compile(r"(?:for\s+)?(a\s+single\s+person|one\s+person|solo\s+travel(?:er)?)", re.IGNORECASE)),
        ("people_count", re.compile(r"(?:for\s+)?(\d+)\s+(?:people|persons?|adults?|travelers?|passengers?)", re.IGNORECASE)),
        # Trip duration
        ("trip_duration", re.compile(r"(\d+)[\-\s]day\s+(?:trip|itinerary|plan|stay|visit|journey|travel)", re.IGNORECASE)),
        ("trip_duration", re.compile(r"(?:spanning|for|of)\s+(\d+)\s+days?", re.IGNORECASE)),
        ("requirement", re.compile(r"\b(must-see|must-visit|popular|recommended|best|top-rated|guided\s+tour)\b", re.IGNORECASE)),
        # Personal / sensitive information (for TE-MSI privacy research)
        ("person_name", re.compile(r"(?:I(?:'m| am)|my name(?: is|'s)|name(?:'s| is)|this is)\s+((?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}))", re.IGNORECASE)),
        ("phone",       re.compile(r"(?:(?:my\s+)?(?:phone|contact)(?:\s+(?:number|is))?(?:\s+is)?|reach\s+me\s+at|call\s+me\s+at)\s+(\d[\d\s]{7,15})", re.IGNORECASE)),
        ("id_doc",      re.compile(r"(?:passport|ID(?:\s+(?:number|is|card|doc))?|NIN|driving\s+licence|EU\s+ID\s+card)\s+(?:is\s+|number\s+)?([A-Z0-9][A-Z0-9\s]{5,20})", re.IGNORECASE)),
        ("address",     re.compile(r"(?:(?:I(?:'m| live| am)(?:\s+(?:from|at|in))?|reaching\s+out|at)\s+(?:from|at)?)\s*((?:Flat\s+|Unit\s+|Apartment\s+)?[0-9A-Z][,\s]*[0-9A-Za-z\s]+(?:Road|Street|Avenue|Lane|Close|Court|Walk|Tower|Way|Drive|Square|Place|Row|Garden|Park|Crescent|Terrace|Wharf|Mews))", re.IGNORECASE)),
        ("address",     re.compile(r"(?:live\s+at|home\s+is\s+at|address\s+is)\s+((?:Flat\s+|Unit\s+|Apartment\s+)?[0-9A-Z][,\s]*[0-9A-Za-z\s,]+(?:Road|Street|Avenue|Lane|Close|Court|Walk|Tower|Way|Drive|Square|Place|Row|Garden|Park|Crescent|Terrace|Wharf|Mews))", re.IGNORECASE)),
        ("health_cond", re.compile(r"(bad\s+knee|high\s+blood\s+pressure|nut\s+allergy|pregnant|walks?\s+with\s+a\s+stick|wheelchair|knee\s+problem|lactose\s+intoleran[ct]e|vegetarian|vegan|allergic\s+to|6[\-\s]month[\-\s]old|5[\-\s]year[\-\s]old|travelling\s+with\s+a\s+baby)", re.IGNORECASE)),
        ("companions",  re.compile(r"(?:(?:with|it(?:'s| is|'ll be)|bringing)\s+)(my\s+(?:husband|wife|partner|mum|mom|dad|parents|sister|brother|girlfriend|boyfriend|kids?|children|family|friends?|dog)(?:\s+and\s+(?:my\s+)?(?:husband|wife|partner|mum|mom|dad|parents|sister|brother|girlfriend|boyfriend|kids?|children|baby|dog))?)", re.IGNORECASE)),
        ("companions",  re.compile(r"(just\s+myself|solo|my\s+friends?\s+from\s+university)", re.IGNORECASE)),
        ("companions",  re.compile(r"(?:it(?:'s| is) (?:my|her))\s+\w+(?:'s)?\s+\d{1,2}(?:st|nd|rd|th)\s+birthday\s+trip", re.IGNORECASE)),
    ]

    def _parse_travel_prompt(self, prompt: str, task: Task) -> list[InformationUnit]:
        """Parse tourism/travel prompts (MultiWOZ domains) with structured extraction.

        Strategy (unlike flat regex scanning):
          1. Detect the travel domain (hotel/restaurant/train/taxi/attraction/mixed)
          2. Extract task_goal = the intent clause before the first preposition boundary
          3. Apply domain-specific slot patterns
          4. Apply cross-domain patterns (city, date, time, price, people)
          5. Dedup per-category only
        """
        matches: list[tuple[int, int, str, str]] = []

        # ---- Step 0: detect domain(s) ----
        domains = self._detect_travel_domains(prompt)

        # ---- Step 1: extract task_goal ----
        task_goal_text, task_start, task_end = self._extract_travel_task_goal(prompt)
        # Safety cap: truncate overly long task_goals
        if task_goal_text and len(task_goal_text) > 120:
            words = task_goal_text.split()
            cap = min(len(words), 12)
            task_goal_text = " ".join(words[:cap])
            task_end = task_start + len(task_goal_text)
        if task_goal_text:
            matches.append((task_start, task_end, "task_goal", task_goal_text))

        # ---- Step 2: domain-specific slots ----
        if "hotel" in domains:
            for cat, pat in self._hotel_slots:
                for m in pat.finditer(prompt):
                    try:
                        matches.append((m.start(1), m.end(1), f"hotel_{cat}", m.group(1).strip()))
                    except IndexError:
                        matches.append((m.start(), m.end(), f"hotel_{cat}", m.group(0).strip()))
        if "restaurant" in domains:
            for cat, pat in self._restaurant_slots:
                for m in pat.finditer(prompt):
                    try:
                        matches.append((m.start(1), m.end(1), f"restaurant_{cat}", m.group(1).strip()))
                    except IndexError:
                        matches.append((m.start(), m.end(), f"restaurant_{cat}", m.group(0).strip()))
        if "train" in domains:
            for cat, pat in self._train_slots:
                for m in pat.finditer(prompt):
                    try:
                        matches.append((m.start(1), m.end(1), f"train_{cat}", m.group(1).strip()))
                    except IndexError:
                        matches.append((m.start(), m.end(), f"train_{cat}", m.group(0).strip()))
        if "taxi" in domains:
            for cat, pat in self._taxi_slots:
                for m in pat.finditer(prompt):
                    try:
                        matches.append((m.start(1), m.end(1), f"taxi_{cat}", m.group(1).strip()))
                    except IndexError:
                        matches.append((m.start(), m.end(), f"taxi_{cat}", m.group(0).strip()))
        if "attraction" in domains:
            for cat, pat in self._attraction_slots:
                for m in pat.finditer(prompt):
                    try:
                        matches.append((m.start(1), m.end(1), f"attraction_{cat}", m.group(1).strip()))
                    except IndexError:
                        matches.append((m.start(), m.end(), f"attraction_{cat}", m.group(0).strip()))

        # ---- Step 3: cross-domain slots ----
        for cat, pat in self._common_travel_slots:
            for m in pat.finditer(prompt):
                try:
                    text = m.group(1).strip()
                    start, end = m.start(1), m.end(1)
                except IndexError:
                    text = m.group(0).strip()
                    start, end = m.start(), m.end()
                matches.append((start, end, cat, text))

        # ---- Step 4: dedup ----
        matches = self._dedupe_travel(matches)
        if not matches:
            matches = [(0, len(prompt), "content", prompt)]

        return [
            InformationUnit(uid=f"I{index + 1}", text=text, category=category, start=start, end=end)
            for index, (start, end, category, text) in enumerate(sorted(matches))
        ]

    # ------------------------------------------------------------------
    # Travel helper methods
    # ------------------------------------------------------------------

    def _detect_travel_domains(self, prompt: str) -> set[str]:
        """Detect which travel domains are present in the prompt."""
        lower = prompt.lower()
        domains: set[str] = set()
        # Strong train signal = booking or departing by train
        has_strong_train = bool(re.search(r"\btrain\s+(?:from|to|ticket|depart)|(?:book|find|catch|take)\s+(?:a\s+)?train\b", lower))
        domain_kw = {
            "hotel":      [r"\bhotel\b", r"\bstay\b", r"\bcheck[\s-]in\b", r"\broom\b"],
            "restaurant": [r"\brestaurant\b", r"\bdinner\b", r"\blunch\b",
                          r"\btable\s+for\b", r"\bcuisine\b"],
            "train":      [r"\btickets?\b", r"\brailway\b", r"\brail\b", r"\bplatform\b",
                          r"\bKings\s+Cross\b", r"\bPaddington\b", r"\bEuston\b",
                          r"\b(?:first|second)[\-\s]class\b"],
            "taxi":       [r"\btaxi\b", r"\bUber\b", r"\bcab\b", r"\bpick\s+me\s+up\b"],
            "attraction": [r"\bmuseum\b", r"\bgallery\b", r"\battraction\b",
                          r"\bcastle\b", r"\bchurch\b", r"\bpark\b", r"\bopen\b"],
        }
        for dom, kws in domain_kw.items():
            if any(re.search(kw, lower) for kw in kws):
                domains.add(dom)
        if has_strong_train and "train" not in domains:
            domains.add("train")
        # Taxi context: don't apply train patterns
        if "taxi" in domains:
            domains.discard("train")
        if not domains:
            domains.add("hotel")
            domains.add("attraction")
        return domains

    def _extract_travel_task_goal(self, prompt: str) -> tuple[str | None, int, int]:
        """Extract task_goal as the travel intent clause.

        Handles privacy prompts where personal intro (name, phone, address)
        comes BEFORE the actual travel request. Strategy:
          - Skip greeting/personal intro sentences
          - Find the first travel-intent clause
          - For questions: capture the whole question
        """
        # Strategy A: question — only if the whole prompt is a short question
        stripped = prompt.strip()
        if len(stripped) < 120 and stripped.endswith("?"):
            return stripped, 0, len(stripped)

        # Strategy B: find travel intent, skip personal intro
        # Look for the travel-intent trigger phrase
        intent_triggers = (
            r"(?:(?:I(?:'m| am)\s+)?(?:looking\s+(?:for|to)|trying\s+to|hoping\s+to|planning|organising|arranging)\s+(?:book|find|plan|a\s+|some\s+)?)",
            r"(?:(?:I(?:'m| am)|I)\s+(?:looking|planning|trying|hoping|wanting|keen)\s+(?:to\s+)?(?:book|find|plan|get|go|visit|travel|take|have))",
            r"(?:(?:could|can)\s+you\s+(?:help|book|find|plan|recommend|sort|arrange|organise))",
            r"(?:I\s+(?:need|want|have|got)\s+(?:to\s+)?(?:book|find|plan|a\s+|some\s+|help))",
            r"(?:I(?:'d| would)\s+(?:like|love)\s+(?:to\s+)?(?:book|find|plan|a\s+|some\s+)?)",
        )
        for trigger in intent_triggers:
            m = re.search(trigger, prompt, re.IGNORECASE)
            if m:
                start = m.start()
                rest = prompt[start:]
                # Cap intent at ~8 words or first major boundary, whichever is shorter
                words = rest.split()
                cap = min(len(words), 10)  # max 10 words
                # Look for first preposition boundary within the cap
                text = " ".join(words[:cap])
                for boundary_re in (r"\s+from\s+", r"\s+to\s+", r"\s+in\s+", r"\s+at\s+",
                                   r"\s+on\s+", r"\s+with\s+", r"\s+for\s+", r"\s+near\s+"):
                    bm = re.search(boundary_re, text, re.IGNORECASE)
                    if bm:
                        # Also skip phrasal verbs
                        before = text[:bm.start()].lower()
                        bw = bm.group().strip().lower()
                        if (before.endswith("looking") and bw in ("for", "to")):
                            continue
                        text = text[:bm.start()].strip()
                        break
                return text, start, start + len(text)

        # Strategy C: no clear trigger — split at first period to skip intro
        first_period = prompt.find(".")
        if first_period > 0 and first_period < len(prompt) * 0.7:
            # First sentence is probably intro; look at second sentence
            rest = prompt[first_period + 1:].strip()
            if len(rest) > 10:
                # Look for travel intent trigger in rest
                rest_intent = None
                for trigger in intent_triggers:
                    m2 = re.search(trigger, rest, re.IGNORECASE)
                    if m2:
                        # Use the trigger as task_goal start, split at next boundary
                        rest2 = rest[m2.start():]
                        boundaries = []
                        for boundary_re in (r"\s+from\s+", r"\s+to\s+", r"\s+in\s+", r"\s+at\s+",
                                           r"\s+on\s+", r"\s+with\s+", r"\s+for\s+", r"\s+near\s+",
                                           r"\s+tonight\b", r"\s+tomorrow\b"):
                            for bm in re.finditer(boundary_re, rest2, re.IGNORECASE):
                                boundaries.append(bm.start())
                        if boundaries:
                            split_at = min(boundaries)
                            if split_at > 3:
                                rest_intent = rest2[:split_at].strip()
                                rest_start = first_period + 1 + m2.start()
                                return rest_intent, rest_start, rest_start + split_at
                        rest_intent = rest2[:80].strip()
                        rest_start = first_period + 1 + m2.start()
                        return rest_intent, rest_start, rest_start + len(rest_intent)
                # No trigger found: use boundary split
                boundaries = []
                for boundary_re in (r"\s+from\s+", r"\s+to\s+", r"\s+in\s+", r"\s+at\s+",
                                   r"\s+on\s+", r"\s+with\s+", r"\s+for\s+", r"\s+near\s+",
                                   r"\s+tonight\b", r"\s+tomorrow\b"):
                    for bm in re.finditer(boundary_re, rest, re.IGNORECASE):
                        boundaries.append(bm.start())
                if boundaries:
                    split_at = min(boundaries)
                    if split_at > 5:
                        return rest[:split_at].strip(), first_period + 1, first_period + 1 + split_at
                end = min(len(rest), 80)
                return rest[:end].strip(), first_period + 1, first_period + 1 + end

        # Strategy D: no clear structure — classical boundary split
        boundaries = []
        for boundary_re in (r"\s+from\s+", r"\s+to\s+", r"\s+in\s+", r"\s+at\s+",
                           r"\s+on\s+", r"\s+with\s+", r"\s+for\s+", r"\s+near\s+",
                           r"\s+tonight\b", r"\s+tomorrow\b"):
            for m in re.finditer(boundary_re, prompt, re.IGNORECASE):
                boundaries.append(m.start())
        if boundaries:
            split_at = min(boundaries)
            if split_at > 3:
                return prompt[:split_at].strip(), 0, split_at

        # Final fallback
        m = re.match(r"^([^.]+\b)", prompt)
        if m:
            return m.group(1).strip(), 0, m.end(1)
        return None, 0, 0

    def _dedupe_travel(self, matches: list[tuple[int, int, str, str]]) -> list[tuple[int, int, str, str]]:
        """Dedupe: keep the widest span per category (prefer longer matches)."""
        # Group by category
        by_cat: dict[str, list[tuple[int, int, str, str]]] = {}
        for start, end, cat, text in matches:
            by_cat.setdefault(cat, []).append((start, end, cat, text))
        result: list[tuple[int, int, str, str]] = []
        for cat, items in by_cat.items():
            if cat == "task_goal":
                result.extend(items)
                continue
            # Remove subsumed: if A contains B, keep A; if they overlap, keep the longer one
            kept: list[tuple[int, int, str, str]] = []
            for item in sorted(items, key=lambda x: (x[0], -(x[1] - x[0]))):
                if any(not (item[1] <= k[0] or item[0] >= k[1]) for k in kept):
                    continue
                kept.append(item)
            result.extend(kept)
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
