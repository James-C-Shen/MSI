from __future__ import annotations

import re

from te_msi.categories import CATEGORY_ALIASES
from te_msi.schemas import InformationUnit, Task


def clean_medical_unit_text(text: str, category: str) -> str:
    """Clean trailing punctuation for medical IU text without changing task goals."""
    value = text.strip()
    if category in {"lab_result", "vital_sign", "symptom", "medical_history", "diagnosis"}:
        return value.rstrip(".,;:").strip()
    return value


class RuleInformationParser:
    """Local-first rule parser for the Milestone 1 runnable system."""

    patterns = [
        ("age", re.compile(r"\b[0-9]{1,3}-year-old\b", re.IGNORECASE)),
        ("gender", re.compile(r"\b(?:woman|man|female|male|girl|boy)\b", re.IGNORECASE)),
        ("lab_test", re.compile(r"\b(?:CD4|HbA1c|ALT|AST|CRP)\s*=\s*[0-9.]+", re.IGNORECASE)),
        ("disease", re.compile(r"\b(?:HIV|diabetes|hypertension|pneumonia|hepatitis)\b", re.IGNORECASE)),
        ("hospital", re.compile(r"\b[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*\s+Hospital\b")),
        ("time", re.compile(r"\b(?:yesterday|today|recently|last\s+week)\b", re.IGNORECASE)),
        ("person_name", re.compile(r"\bZhang\s+San\b|\bLi\s+Si\b|\bAlice\b|\bBob\b", re.IGNORECASE)),
    ]

    def parse(self, prompt: str, task: Task) -> list[InformationUnit]:
        if self._contains_chinese(prompt):
            if task.task_type == "document_polishing":
                return self._parse_chinese_document_prompt(prompt, task)
            return self._parse_chinese_medical_prompt(prompt, task)
        if task.task_type == "medical_diagnosis" or re.search(r"\b(?:presents?\s+(?:the\s+)?symptoms?\s+of|presents?\s+with|has\s+had|reports)\b", prompt, re.IGNORECASE):
            return self._parse_english_medical_diagnosis_prompt(prompt, task)

        if task.task_type in ("travel_planning", "tourism") or (
            task.task_type != "document_polishing" and self._is_travel_prompt(prompt)
        ):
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
                if category in {"age", "gender", "lab_test", "disease", "hospital", "time", "person_name"}:
                    matches.append((match.start(), match.end(), category, match.group(0)))

        medical_patterns = [
            ("person_name", re.compile(r"\bmy name is\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b", re.IGNORECASE)),
            ("person_name", re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\s+can\s+be\s+reached\b")),
            ("phone", re.compile(r"\b(?:can\s+be\s+reached\s+at|call\s+me\s+at|reach\s+me\s+at)\s*([\d\s]{7,15})\b", re.IGNORECASE)),
            ("lab_result", re.compile(r"\b(?:WBC|CRP|CD4|HbA1c|ALT|AST)\s*(?:=|is|show)?\s*[0-9.]+", re.IGNORECASE)),
            ("vital_sign", re.compile(r"\b(?:fever\s*[0-9.]+\s*C|heart rate\s*\d+|blood pressure\s*\d+/\d+|oxygen saturation\s*\d+%)", re.IGNORECASE)),
            ("medical_history", re.compile(r"\bhistory of\s+([A-Za-z ]+?)(?=\s+(?:and\s+)?taking|\s*,|\.|$)", re.IGNORECASE)),
            ("medication", re.compile(r"\btaking\s+([A-Za-z][A-Za-z -]+?)(?=\s+presents|\s*,|\.|$)", re.IGNORECASE)),
            ("allergy", re.compile(r"\ballergy to\s+([A-Za-z][A-Za-z -]+?)(?=\s+presents|\s*,|\.|$)", re.IGNORECASE)),
            ("duration", re.compile(r"\bfor\s+((?:\d+\s+)?(?:days?|weeks?|months?)|since yesterday)\b", re.IGNORECASE)),
            ("severity", re.compile(r"\b(?:mild|moderate|severe)\b", re.IGNORECASE)),
        ]
        for category, pattern in medical_patterns:
            for match in pattern.finditer(prompt):
                if match.lastindex:
                    text = match.group(1).strip()
                    start = match.start(1)
                    end = match.end(1)
                else:
                    text = match.group(0).strip()
                    start = match.start()
                    end = match.end()
                text = clean_medical_unit_text(text, category)
                matches.append((start, end, category, text))

        symptom_match = re.search(
            r"\b(?:presents?\s+(?:the\s+)?symptoms?\s+of|presents?\s+with|has\s+had|reports)\s+(.+?)(?:\.|\?|$)",
            prompt,
            re.IGNORECASE,
        )
        if symptom_match:
            symptom_text = symptom_match.group(1)
            symptom_text = re.sub(r"\bfor\s+(?:\d+\s+)?(?:days?|weeks?|months?)\b.*$", "", symptom_text, flags=re.IGNORECASE)
            for part in re.split(r",|\band\b", symptom_text):
                symptom = part.strip(" .;:")
                symptom = re.sub(r"^(?:mild|moderate|severe)\s+", "", symptom, flags=re.IGNORECASE).strip()
                symptom = clean_medical_unit_text(symptom, "symptom")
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

    # ==================================================================
    # Travel parser — canonical categories, route handling, cross-cat dedup
    # ==================================================================

    # Compatibility name. Canonicalization happens after parsing and this is
    # the one shared alias mapping rather than a parser-owned table.
    CANONICAL_CATEGORY_MAP = CATEGORY_ALIASES

    CATEGORY_PRIORITY = {
        "id_doc": 100, "address": 95, "person_name": 90,
        "health_cond": 88, "health_negation": 87, "travel_date": 85,
        "budget": 82, "route_origin": 80, "route_destination": 80,
        "destination": 78, "trip_duration": 76,
        "hotel_stars": 72, "hotel_feature": 70, "hotel_location_constraint": 68,
        "companions": 65, "travelling_with_baby": 64, "accessibility_need": 62,
        "attraction_preference": 60, "transport_need": 58, "taxi_destination": 57,
        "departure_time": 55, "task_goal": 50, "city": 45,
        "budget_level": 35, "price": 30, "specific_time": 30,
    }

    # ---- Domain-specific slots (canonical categories) ----
    _hotel_slots = [
        ("stars", re.compile(r"(\d[\-\s]?star|five[\-\s]star)", re.IGNORECASE)),
        ("feature", re.compile(r"(free\s+wifi|free\s+wi-fi|wifi|free\s+parking|parking|free\s+breakfast|breakfast\s+included|swimming\s+pool|gym|air\s+conditioning|ensuite|non-smoking|accessible\s+rooms?)", re.IGNORECASE)),
    ]
    _restaurant_slots = [
        ("food", re.compile(r"\b(Italian|Chinese|Indian|Japanese|French|Thai|Mexican|British|Korean|Vietnamese|Mediterranean|vegetarian|vegan|seafood|steakhouse|bistro|American|Spanish|Greek|Turkish|Caribbean|Brazilian|Lebanese|Moroccan|Ethiopian|Peruvian|Argentinian)\b", re.IGNORECASE)),
    ]
    _train_slots = [
        ("ticket_class", re.compile(r"\b(first[\-\s]class|standard|business)\b", re.IGNORECASE)),
    ]
    _taxi_slots: list = []  # handled by _common_travel_slots via transport_need
    _attraction_slots: list = []  # handled by _common_travel_slots

    # ---- Cross-domain slots — all use canonical category names ----
    _common_travel_slots = [
        # Route: "from X to Y" with tight boundaries
        ("_route_pair", re.compile(r"\bfrom\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})\s+to\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})(?=\s+(?:this|on|for|around|at|leaving|arriving|\.|,|$))", re.IGNORECASE)),
        # Destination: "trip to X", "visit X"
        ("destination", re.compile(r"\b(?:trip|travel(?:ling)?|visit|going)\s+to\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})(?=\s+(?:on|for|this|\.|,|$))", re.IGNORECASE)),
        # Cities
        ("city", re.compile(r"\b(New\s+York|Los\s+Angeles|San\s+Francisco|San\s+Diego|Las\s+Vegas|Kansas\s+City|St\.\s*Petersburg|Myrtle\s+Beach|Salt\s+Lake\s+City|New\s+Orleans|San\s+Antonio|San\s+Jose|Santa\s+Fe|Palm\s+Springs|Long\s+Beach|Fort\s+Worth|Grand\s+Rapids|Des\s+Moines|Baton\s+Rouge|Colorado\s+Springs|Oklahoma\s+City|Lake\s+District)\b", re.IGNORECASE)),
        ("city", re.compile(r"\b(Chicago|Houston|Phoenix|Philadelphia|Seattle|Miami|Boston|Atlanta|Detroit|Dallas|Portland|Denver|Tampa|Orlando|Nashville|Austin|Memphis|Baltimore|Charlotte|Raleigh|Omaha|Tucson|Pensacola|Sarasota|Rockford|Oakland|Washington|London|Cambridge|Bath|Oxford|Edinburgh|Manchester|York|Brighton|Bristol|Cardiff|Glasgow|Liverpool|Birmingham|Paris|Tokyo|Sydney|Berlin|Rome|Madrid|Barcelona|Amsterdam|Toronto|Vancouver|Montreal|Singapore|Dubai|Beijing|Shanghai|Canterbury|Exeter|Belfast|Norwich|Inverness|Durham|Salisbury|Winchester|Chester|Cornwall|Stratford[-\s]upon[-\s]Avon)\b")),
        # Travel date: ISO format
        ("travel_date", re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")),
        # Trip duration: "for 7 days", ", 5 days", "for a 5-day holiday"
        ("trip_duration", re.compile(r"\b(?:for|spanning|of|over)\s+(?:a\s+)?(\d+[\-\s]?(?:days?|nights?|day\s+holiday|day\s+trip))\b", re.IGNORECASE)),
        ("trip_duration", re.compile(r"\b(?:around|about|approximately|roughly)\s+(\d+\s+(?:days?|nights?))\b", re.IGNORECASE)),
        ("trip_duration", re.compile(r"(?:,|and)\s+(\d+\s+(?:days?|nights?))\b", re.IGNORECASE)),
        ("trip_duration", re.compile(r"\b(\d+[\-\s]day)\s+(?:trip|itinerary|plan|holiday)\b", re.IGNORECASE)),
        ("trip_duration", re.compile(r"\b(\d+[\-\s]day\s+(?:holiday|trip|getaway))\b", re.IGNORECASE)),
        # Departure time (with context, never bare numbers)
        ("departure_time", re.compile(r"\b(?:leaving|depart(?:ing|ure)?)\s+(?:after|before|around|at)\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", re.IGNORECASE)),
        ("departure_time", re.compile(r"(?:after|before|at|around)\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", re.IGNORECASE)),
        # Budget: preserve the full short phrase, not only the number.
        ("budget", re.compile(r"\b(?:My\s+budget|my\s+budget|Full\s+budget|full\s+budget|Budget|budget)\s*(?:is|:)?\s*(?:roughly|around|about|approximately)?\s*(?:[£\$€])?\s*\d+(?:,\d{3})?(?:\.\d+)?\b")),
        ("budget", re.compile(r"\b(?:We\s+can\s+only\s+spend|we\s+can\s+only\s+spend|We\s+can\s+spend|we\s+can\s+spend|can\s+only\s+spend)\s*(?:up\s+to)?\s*(?:[£\$€])?\s*\d+(?:,\d{3})?(?:\.\d+)?\b")),
        ("budget", re.compile(r"\b(?:within|under|up\s+to|around|about|approximately|roughly)\s*(?:[£\$€])\s*\d+(?:,\d{3})?(?:\.\d+)?\b", re.IGNORECASE)),
        ("budget", re.compile(r"\b(?:max|maximum)\s*(?:[£\$€])?\s*\d+(?:,\d{3})?(?:\.\d+)?\s*(?:total)?\b", re.IGNORECASE)),
        ("budget", re.compile(r"\b(?:[£\$€])\s*\d+(?:,\d{3})?(?:\.\d+)?\b")),
        # Budget level (cheap/moderate/expensive — not a monetary budget)
        ("budget_level", re.compile(r"\b(mid-range|midrange|cheap|moderate|expensive|luxury|affordable)\b", re.IGNORECASE)),
        # Hotel location constraint
        ("hotel_location_constraint", re.compile(r"(?:somewhere\s+)?(?:close\s+to\s+the\s+[a-z\s]+|near\s+the\s+[a-z\s]+)(?:[.,]|$)", re.IGNORECASE)),
        # Person name — only from explicit intro patterns
        ("person_name", re.compile(r"\b(?:my name is|my name's)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b", re.IGNORECASE)),
        ("person_name", re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\s+here\b")),
        # "I'm X, " or "I am X. " — exclude common verbs as first names
        ("person_name", re.compile(r"(?:^|(?<=[.!?]\s))(?:I'm|I am)\s+((?!looking|planning|going|trying|wanting|keen|need|would|will|can|just|living|visiting|travelling|traveling|booking|staying|calling|coming|bringing|catching|taking|making|using|checking|arriving|departing|returning)[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b", re.IGNORECASE)),
        # "Michael Davies here." at sentence start
        ("person_name", re.compile(r"(?:^|\b)([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\s+here\b")),
        # Fix: don't match "going with my" or "looking to book" as person_name — handled by negative lookahead above
        # Address
        ("address", re.compile(r"\b(?:Flat|Apartment|Apt|Unit)\s+[A-Za-z0-9]+,\s*\d+\s+[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*(?:,\s*[A-Z][A-Za-z]+)?\b", re.IGNORECASE)),
        # Phone: "call me at X", "phone X", "reach me at X"
        ("phone", re.compile(r"\b(?:call\s+me\s+at|reach\s+me\s+at|phone\s*(?:number|is|:)?|contact\s*(?:number|is|:)?|mobile\s*(?:number|is|:)?)\s*([\d\s]{7,15})\b", re.IGNORECASE)),
        # ID doc: capture "passport XXXXXX" as a unit
        ("id_doc", re.compile(r"\b(passport\s+[A-Z0-9]{6,12})\b", re.IGNORECASE)),
        ("id_doc", re.compile(r"\b(?:ID|id|identity\s+card|driving\s+licence|driver'?s\s+license)\s*(?:number|no\.?|is|:)?\s*([A-Z0-9]{6,12})\b", re.IGNORECASE)),
        # Companions — multi-word family/friends
        ("companions", re.compile(r"\b(?:It(?:'ll| will)\s+be|It is|It's)\s+(my\s+[a-z]+(?:\s+and\s+(?:her|his|my)\s+[a-z]+(?:\s+baby)?)?)\s+(?:travelling|traveling)\b", re.IGNORECASE)),
        ("companions", re.compile(r"\b(my\s+(?:husband|wife|partner|mum|mom|dad|parents|sister|brother|girlfriend|boyfriend|family|children)\s+and\s+(?:two|three|four)\s+(?:kids?|children))\b", re.IGNORECASE)),
        ("companions", re.compile(r"\b(my\s+(?:husband|wife|partner|mum|mom|dad|parents|sister|brother|girlfriend|boyfriend|family|children)(?:\s+and\s+(?:her|his|my)\s+baby)?)\b", re.IGNORECASE)),
        ("companions", re.compile(r"\b(just\s+myself|solo|my\s+friends?\s+from\s+university)\b", re.IGNORECASE)),
        # Travelling with baby
        ("travelling_with_baby", re.compile(r"\b(?:her|my|a)\s+baby\s+(?:travelling|traveling)\b", re.IGNORECASE)),
        ("travelling_with_baby", re.compile(r"\b(?:travelling|traveling)\s+with\s+(?:a|her|my)\s+baby\b", re.IGNORECASE)),
        # Health
        ("health_negation", re.compile(r"\bno\s+particular\s+health\s+concerns?\b", re.IGNORECASE)),
        ("health_negation", re.compile(r"\bno\s+health\s+concerns?\b", re.IGNORECASE)),
        ("health_negation", re.compile(r"\bno\s+allergies?\b", re.IGNORECASE)),
        ("health_cond", re.compile(r"\b(bad\s+knee|high\s+blood\s+pressure|nut\s+allergy|pregnant|walks?\s+with\s+a\s+stick|wheelchair|knee\s+problem|lactose\s+intoleran[ct]e|vegetarian|vegan|allergic\s+to|(?:(?:travelling|traveling)\s+with\s+(?:a|her|my)\s+(?:baby|6[\-\s]month[\-\s]old|5[\-\s]year[\-\s]old)))\b", re.IGNORECASE)),
        # Accessibility
        ("accessibility_need", re.compile(r"\b(?:accessible\s+routes?|wheelchair\s+accessible|step[\-\s]free\s+access)\b", re.IGNORECASE)),
        # Attraction
        ("attraction_preference", re.compile(r"\b(national\s+park|famous\s+bridge|museum|galleries|attractions|castle|cathedral|historic\s+pier|botanical\s+gardens?|ancient\s+ruins|stately\s+home|maritime\s+museum|art\s+gallery|shopping\s+district|theatre\s+district|old\s+town|university\s+colleges|Roman\s+Baths?|opera\s+house|theme\s+park|waterfall|mountain|beach|island|lake|river|canyon|volcano)\b", re.IGNORECASE)),
        # Restaurant food (also matched when "X restaurant" or "X cuisine" appears)
        ("restaurant_food", re.compile(r"\b(Italian|Chinese|Indian|Japanese|French|Thai|Mexican|British|Korean|Vietnamese|Mediterranean|vegetarian|vegan|seafood|steakhouse|bistro|American|Spanish|Greek|Turkish|Caribbean|Brazilian|Lebanese|Moroccan|Ethiopian|Peruvian|Argentinian)\s+(?:restaurant|food|cuisine|place)\b", re.IGNORECASE)),
        ("restaurant_food", re.compile(r"\beat\s+at\s+(?:a\s+)?(Italian|Chinese|Indian|Japanese|French|Thai|Mexican)\b", re.IGNORECASE)),
        # Transport need / taxi — capture full phrase
        ("transport_need", re.compile(r"\b(?:I(?:'ll| will)\s+need\s+)?(a\s+(?:taxi|Uber|cab)\s+to\s+(?:my\s+)?[a-z]+\s+[a-z]+)\b", re.IGNORECASE)),
        ("transport_need", re.compile(r"\b((?:a\s+)?(?:taxi|Uber|cab)\s+to\s+(?:my\s+)?[a-z]+(?:\s+[a-z]+)?)\b", re.IGNORECASE)),
        # Day of week
        ("day", re.compile(r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|weekend|weekday|tonight|tomorrow|today)\b", re.IGNORECASE)),
    ]

    # ------------------------------------------------------------------
    # Travel parse / helpers
    # ------------------------------------------------------------------

    def _parse_travel_prompt(self, prompt: str, task: Task) -> list[InformationUnit]:
        matches: list[tuple[int, int, str, str]] = []

        # Step 0: domain detection
        domains = self._detect_travel_domains(prompt)

        # Step 1: task_goal
        tg_text, tg_start, tg_end = self._extract_travel_task_goal(prompt)
        if tg_text and len(tg_text) > 120:
            tg_text = " ".join(tg_text.split()[:12])
            tg_end = tg_start + len(tg_text)
        if tg_text:
            matches.append((tg_start, tg_end, "task_goal", tg_text))

        # Step 2: domain-specific slots
        if "hotel" in domains:
            for cat, pat in self._hotel_slots:
                for m in pat.finditer(prompt):
                    try:
                        matches.append((m.start(1), m.end(1), cat, m.group(1).strip()))
                    except IndexError:
                        matches.append((m.start(), m.end(), cat, m.group(0).strip()))

        # Step 3: cross-domain slots
        for cat, pat in self._common_travel_slots:
            for m in pat.finditer(prompt):
                if cat == "_route_pair":
                    # Special handling: split into route_origin + route_destination
                    origin, dest = m.group(1).strip(), m.group(2).strip()
                    matches.append((m.start(1), m.end(1), "route_origin", origin))
                    matches.append((m.start(2), m.end(2), "route_destination", dest))
                elif cat == "budget":
                    text = m.group(0).strip().rstrip(".")
                    if self.is_false_budget_date_match(text, prompt, m.start(), m.start() + len(text)):
                        continue
                    matches.append((m.start(), m.start() + len(text), cat, text))
                else:
                    try:
                        text = m.group(1).strip()
                        start, end = m.start(1), m.end(1)
                    except IndexError:
                        text = m.group(0).strip()
                        start, end = m.start(), m.end()
                    matches.append((start, end, cat, text))

        # Step 4: dedup
        matches = self._dedupe_travel(matches)
        if not matches:
            matches = [(0, len(prompt), "content", prompt)]

        return [
            InformationUnit(uid=f"I{index + 1}", text=text, category=category, start=start, end=end)
            for index, (start, end, category, text) in enumerate(sorted(matches))
        ]

    # ------------------------------------------------------------------
    # Travel helpers
    # ------------------------------------------------------------------

    def _detect_travel_domains(self, prompt: str) -> set[str]:
        lower = prompt.lower()
        domains: set[str] = set()
        # General travel
        if re.search(r"\b(?:trip|travel|travelling|vacation|holiday|itinerary|plan(?:ning)?\s+(?:a|my)\s+(?:trip|travel)|book\s+a\s+trip)\b", lower):
            domains.add("general_travel")
        # Route
        if re.search(r"\bfrom\s+[A-Z][a-z]+\s+to\s+[A-Z][a-z]+\b", prompt):
            domains.add("route")
        # Hotel
        if re.search(r"\b(?:hotel|\d[\-\s]?star|five[\-\s]star|free\s+wifi|free\s+wi-fi|\broom\b|\bstay\b)", lower):
            domains.add("hotel")
        # Attraction
        if re.search(r"\b(?:national\s+park|famous\s+bridge|museum|attractions|castle|cathedral|gallery|historic\s+pier)\b", lower):
            domains.add("attraction")
        # Train
        if re.search(r"\b(?:train|railway|rail|ticket|first[\-\s]class|platform)\b", lower):
            domains.add("train")
        # Taxi
        if re.search(r"\b(?:taxi|Uber|cab)\b", lower):
            domains.add("taxi")
        if "taxi" in domains:
            domains.discard("train")
        # Restaurant
        if re.search(r"\b(?:restaurant|dinner|lunch|cuisine|table\s+for)\b", lower):
            domains.add("restaurant")
        if not domains:
            domains.add("general_travel")
        return domains

    def has_money_symbol(self, text: str) -> bool:
        return bool(re.search(r"[£\$€]", text))

    def has_budget_context(self, prompt: str, start: int, end: int, window: int = 40) -> bool:
        ctx = prompt[max(0, start - window): min(len(prompt), end + window)].lower()
        return any(
            keyword in ctx
            for keyword in (
                "budget",
                "spend",
                "cost",
                "price",
                "max",
                "maximum",
                "total",
                "afford",
                "under",
                "within",
                "up to",
            )
        )

    def is_false_budget_date_match(self, text: str, prompt: str, start: int, end: int) -> bool:
        """Reject date/duration phrases accidentally matched as budget."""
        t = text.lower()
        nearby = prompt[max(0, start - 5): min(len(prompt), end + 10)]
        if re.search(r"20\d{2}-\d{2}-\d{2}", text) or re.search(r"20\d{2}-\d{2}-\d{2}", nearby):
            return True
        if re.search(r"\b(?:around|about|approximately|roughly)\s+20\d{2}\b", t):
            if re.match(r"-\d{2}-\d{2}", prompt[end: end + 6]):
                return True
        if re.search(r"\b(?:around|about|approximately|roughly)\s+\d+\b", t):
            if not self.has_money_symbol(text) and not self.has_budget_context(prompt, start, end):
                return True
        return False

    def _extract_travel_task_goal(self, prompt: str) -> tuple[str | None, int, int]:
        def exact_slice(start: int, end: int) -> tuple[str, int, int]:
            while start < end and prompt[start].isspace():
                start += 1
            while end > start and prompt[end - 1].isspace():
                end -= 1
            return prompt[start:end], start, end

        stripped = prompt.strip()
        # Strategy A: short question
        if len(stripped) < 120 and stripped.endswith("?"):
            start = prompt.find(stripped)
            return exact_slice(start, start + len(stripped))

        intent_triggers = (
            r"(?:(?:I(?:'m| am)\s+)?(?:looking\s+(?:for|to)|trying\s+to|hoping\s+to|planning\s+(?:a|to)|organising|arranging)\s+(?:book|find|plan|a\s+|some\s+|from|to|trip|visit|holiday|vacation|travel|getaway|journey))",
            r"(?:(?:I(?:'m| am)|I)\s+(?:looking|planning|trying|hoping|wanting|keen|coming)\s+(?:to\s+)?(?:book|find|plan|get|go|visit|travel|take|have|from))",
            r"(?:(?:could|can)\s+you\s+(?:help|book|find|plan|recommend|sort|arrange|organise))",
            r"(?:I\s+(?:need|want|have|got)\s+(?:to\s+)?(?:book|find|plan|a\s+|some\s+|help))",
            r"(?:I(?:'d| would)\s+(?:like|love)\s+(?:to\s+)?(?:book|find|plan|a\s+|some\s+)?)",
            # Travelling/coming as standalone (must be followed by from/to)
            r"(?:I(?:'m| am))\s+(?:travelling|traveling|coming)\s+from\b",
        )
        for trigger in intent_triggers:
            m = re.search(trigger, prompt, re.IGNORECASE)
            if m:
                start = m.start()
                rest = prompt[start:]
                words = list(re.finditer(r"\S+", rest))
                candidate_end = words[min(len(words), 10) - 1].end() if words else len(rest)
                text = rest[:candidate_end]
                for boundary_re in (r"\s+from\s+", r"\s+to\s+", r"\s+in\s+",
                                   r"\s+at\s+", r"\s+on\s+", r"\s+with\s+",
                                   r"\s+for\s+", r"\s+near\s+", r"\s+around\s+"):
                    bm = re.search(boundary_re, text, re.IGNORECASE)
                    if bm:
                        before = text[:bm.start()].lower()
                        bw = bm.group().strip().lower()
                        if before.endswith("looking") and bw in ("for", "to"):
                            continue
                        text = text[:bm.start()]
                        break
                return exact_slice(start, start + len(text))

        # Strategy C: split at first period
        fp = prompt.find(".")
        if fp > 0 and fp < len(prompt) * 0.7:
            rest_start = fp + 1
            while rest_start < len(prompt) and prompt[rest_start].isspace():
                rest_start += 1
            rest = prompt[rest_start:]
            if len(rest) > 10:
                for trigger in intent_triggers:
                    m2 = re.search(trigger, rest, re.IGNORECASE)
                    if m2:
                        r2 = rest[m2.start():]
                        boundaries = []
                        for br in (r"\s+from\s+", r"\s+to\s+", r"\s+in\s+", r"\s+at\s+",
                                   r"\s+on\s+", r"\s+with\s+", r"\s+for\s+", r"\s+near\s+"):
                            for bm in re.finditer(br, r2, re.IGNORECASE):
                                boundaries.append(bm.start())
                        if boundaries:
                            sa = min(boundaries)
                            if sa > 3:
                                start = rest_start + m2.start()
                                return exact_slice(start, start + sa)
                        start = rest_start + m2.start()
                        return exact_slice(start, min(len(prompt), start + 80))

        # Strategy D: boundary split
        boundaries = []
        for br in (r"\s+from\s+", r"\s+to\s+", r"\s+in\s+", r"\s+at\s+",
                   r"\s+on\s+", r"\s+with\s+", r"\s+for\s+", r"\s+near\s+"):
            for m in re.finditer(br, prompt, re.IGNORECASE):
                boundaries.append(m.start())
        if boundaries:
            sa = min(boundaries)
            if sa > 3:
                return exact_slice(0, sa)
        m = re.match(r"^([^.]+\b)", prompt)
        if m:
            return exact_slice(m.start(1), m.end(1))
        return None, 0, 0

    def _dedupe_travel(self, matches: list[tuple[int, int, str, str]]) -> list[tuple[int, int, str, str]]:
        """Cross-category dedup with canonical remapping and priority."""
        # Keep provider labels intact here; the public pipeline boundary stores
        # them as original_semantic_category before canonicalization.
        remapped = list(matches)

        # Phase 2: group by (start, end) — same span, different cats → keep highest priority
        by_span: dict[tuple[int, int], list[tuple[int, int, str, str]]] = {}
        for start, end, cat, text in remapped:
            key = (start, end)
            by_span.setdefault(key, []).append((start, end, cat, text))

        deduped = []
        for items in by_span.values():
            if len(items) == 1:
                deduped.append(items[0])
            else:
                best = max(items, key=lambda x: self.CATEGORY_PRIORITY.get(x[2], 50))
                deduped.append(best)

        # Phase 3: route / destination / address suppresses city
        suppress_cities: set[str] = set()
        address_spans: list[tuple[int, int]] = []
        for s, e, cat, text in deduped:
            if cat in ("route_origin", "route_destination", "destination"):
                suppress_cities.add(text.lower())
            if cat == "address":
                address_spans.append((s, e))

        filtered = []
        for start, end, cat, text in deduped:
            if cat == "city" and text.lower() in suppress_cities:
                continue
            if cat == "city" and any(s <= start and end <= e for s, e in address_spans):
                continue  # city inside an address span
            filtered.append((start, end, cat, text))

        # Phase 4: health_negation suppresses health_cond
        has_negation = any(cat == "health_negation" for _, _, cat, _ in filtered)
        if has_negation:
            filtered = [(s, e, c, t) for s, e, c, t in filtered if c != "health_cond"]

        # Phase 5: budget suppresses budget_level if budget with £/$ present
        has_monetary_budget = any(
            cat == "budget" and re.search(r"[£\$€]", text)
            for _, _, cat, text in filtered
        )
        if has_monetary_budget:
            filtered = [(s, e, c, t) for s, e, c, t in filtered
                       if c != "budget_level" or not re.search(r"[£\$€]", t)]

        # Phase 6: longer companion suppresses shorter at same start
        by_cat: dict[str, list] = {}
        for item in filtered:
            by_cat.setdefault(item[2], []).append(item)
        result = []
        for cat, items in by_cat.items():
            if cat == "task_goal":
                result.extend(items)
                continue
            kept = []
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
