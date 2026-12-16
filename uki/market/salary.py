"""Deterministic Kazakhstan IT salary estimation using a packaged market snapshot."""

import json
import math
import re
from itertools import takewhile
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from uki.resume.evidence import BULLET, DATE_RANGE, METRIC, ONGOING, OUTCOME, accomplishment_lines, dated_periods, merged_months, normalized_lines, section as resume_section, student_stage, work_duration


SNAPSHOT = Path(__file__).with_name("salary_market.json")
TARGET = .625
LEVELS = ("student", "intern", "junior", "middle", "senior", "lead")
MIN_ROLE = 12
DATA_FAMILIES = {"ml_ai", "data_engineering", "analytics_bi", "data_ai"}
JUNIOR_PEERS = {
    **{role: tuple(sorted(DATA_FAMILIES - {role})) for role in DATA_FAMILIES},
    "software": ("enterprise_systems", "quality"),
    "enterprise_systems": ("software", "business_analysis"),
    "quality": ("software", "it_support"),
    "infrastructure": ("security", "it_support"),
    "security": ("infrastructure",),
    "it_support": ("infrastructure",),
    "business_analysis": ("analytics_bi", "product_design"),
    "product_design": ("business_analysis",),
    "project_management": ("business_analysis", "product_design"),
}
ROLE_TITLES = {
    "ml_ai": ("ML / AI engineer", r"machine learning|data[ -]scien(?:ce|tist)|big data department|(?:ml|ai|nlp|llm|cv) (?:engineer|researcher|developer)|mlops|computer vision|deep learning|специалист по ии|машинн\w* обучен\w*"),
    "data_engineering": ("Data engineer", r"data (?:engineer|architect|platform)|sql developer|analytics engineer|data.?ops|dwh (?:engineer|developer)|(?:дата|data)[ -]инженер|инженер\w* данных"),
    "analytics_bi": ("Data / BI analyst", r"(?:big data|data) (?:analyst|analysis|analytics)|bi (?:analyst|developer|engineer)|data (?:curation|quality) specialist|аналитик\w* данных|(?:дата|data|bi)[ ‐‑–—-]аналитик\w*"),
    "enterprise_systems": ("Enterprise systems specialist", r"(?:1[сc]|sap|erp|abap|битрикс24).{0,18}(?:developer|разработчик|программист|consultant|консультант|аналитик)|(?:developer|программист|разработчик|консультант|аналитик).{0,12}(?:1[сc]|sap|erp|abap)"),
    "security": ("Cybersecurity specialist", r"cybersecurity|cyber security|(?:information|application|it) security|security (?:engineer|analyst)|pentester|кибербезопасност\w*|информационн\w* безопасност\w*"),
    "quality": ("QA engineer", r"qa(?: engineer| tester| automation)?|(?:software |automation )?test(?:ing)? engineer|sdet|тестировщик\w*|инженер\w* по тестированию"),
    "infrastructure": ("Infrastructure / DevOps engineer", r"devops|site reliability|sre|(?:network|cloud|systems?|infrastructure|storage(?: and backup)?|backup) (?:engineer|architect|administrator)|sysadmin|database administrator|системн\w* администратор|сетев\w* инженер|әкімші"),
    "it_support": ("IT support specialist", r"it support|technical support|help\s*desk|service[ -]*desk|сервис[ -]деск|техподдержк\w*|техническ\w* поддержк\w*"),
    "business_analysis": ("Business / systems analyst", r"(?:business|systems?|product) analyst|бизнес[ -]аналитик|системн\w* аналитик|продуктов\w* аналитик"),
    "project_management": ("IT project manager", r"(?:it|software|technical|digital) project manager|technical program manager|менеджер\w* (?:it|ит)[ -]проект\w*|менеджер\w* проект\w* в (?:it|ит)|руководител\w* (?:it|ит)[ -]проект\w*"),
    "product_design": ("Product / design specialist", r"product (?:manager|owner|designer)|(?:ux|ui)(?:[/ &-]+(?:ux|ui))? (?:design(?:er)?|дизайнер\w*)|продакт[ -]менеджер|дизайнер\w* интерфейс\w*"),
    "technical_writing": ("Technical writer", r"technical writer|техническ\w* писател\w*"),
    "tech_leadership": ("Technical leader", r"cto|ctpo|chief (?:technology|technical|data) officer|head of (?:it|engineering|ai|ml|artificial intelligence|machine learning|data science)|engineering manager|директор\w* (?:it|ит)|руководител\w* (?:it|ит)[ -]департамент\w*|директор\w* по (?:ит|информационным технологиям)"),
    "software": ("Software engineer", r"software (?:engineer|developer)|(?:(?:mobile|flutter|react|vue|golang|go|python|java|ios|android|embedded|web|frontend|backend|full.?stack) (?:engineer|developer))|(?:front.?end|back.?end|full.?stack)|programmer|(?:^|\s)developer|разработчик\w*|программист\w*|әзірлеуші"),
}
ROLE_PATTERNS = {key: re.compile(r"(?<!\w)(?:" + pattern + r")(?!\w)", re.I)
                 for key, (_, pattern) in ROLE_TITLES.items()}
GRADE = re.compile(r"\b(intern(?:ship)?|trainee|junior|middle|mid(?:.level)?|senior|staff|principal|lead|стаж[её]р|тағылымдамашы|джуниор|мидл|сеньор|ведущий|главный разработчик)\b", re.I)
GRADE_ALIASES = {"internship": "intern", "trainee": "intern", "стажер": "intern", "стажёр": "intern", "тағылымдамашы": "intern", "джуниор": "junior",
                 "mid": "middle", "mid-level": "middle", "мидл": "middle", "сеньор": "senior",
                 "staff": "senior", "principal": "senior", "ведущий": "lead", "главный разработчик": "senior"}
YEARS = re.compile(r"\b(\d{1,2})\+?\s*(?:years?\s+(?:of\s+)?(?:professional\s+)?experience|(?:лет|года?)\s+(?:опыта|стажа)|жыл\s+тәжірибе\w*)", re.I)
SPECIALIST_LEAD = re.compile(
    r"\b(?:head of (?:ai|artificial intelligence|ml|machine learning|data science)|"
    r"(?:data science|ai|ml|machine learning) (?:team lead|lead engineer)|"
    r"lead (?:data scientist|ml engineer|machine learning engineer))\b", re.I)
OWNERSHIP = re.compile(r"\b(?:owned|technical direction|architected|system design|architectur\w*|mentor\w*|архитектур\w*|ментор\w*|техническ\w* решени\w*)\b", re.I)
PRODUCTION = re.compile(r"\b(?:deploy(?:s|ed)?|implement(?:s|ed)?|production|shipped|launched|delivered|maintain(?:s|ed)|builds?|built|designed|develop(?:s|ed)?|train(?:s|ed)?|внедрил\w*|разработал\w*|разработка|создание|обучение|реализация|продакшен\w*|эксплуатаци\w*)\b", re.I)
TEAM = re.compile(r"\b(?:led|managed|mentored)\s+(?:(?:a|the)\s+)?(?:(?:technical|engineering|development)\s+)?team\b|руководил\w*\s+команд", re.I)
ADJACENT = re.compile(r"\b(?:recruiter|teacher|instructor|lecturer|sales|technical recruiter|маркетолог\w*|учитель|преподавател\w*|рекрутер\w*)\b", re.I)
ASPIRATIONAL = re.compile(r"\b(?:aspiring|seeking|transitioning|interested in|хочу стать|ищу работу|изучаю)\b", re.I)
PDF_ROLE_BOUNDARY = re.compile(r"(?<=[a-zа-я])(?=(?:ML|AI|QA|BI|IT|NLP|CV)[ -]+(?:Engineer|Analyst|Developer|Specialist)\b)")
TITLE_VERB = re.compile(r"^(?:built|designed|led|developed|implemented|worked|working|customers|started|I am|I'm|"
                        r"управлял\w*|обеспечен\w*|занимал\w*|постановка|создал\w*|"
                        r"разработал\w*|внедрил\w*|работал\w*)\b", re.I)
LEARNING = re.compile(r"\b(?:tutorials?|guided|under mentorship|coursework|учебн\w*|под руководством)\b", re.I)
PRACTICAL_PROJECT = re.compile(
    r"\b(?:deployed|shipped|published|automated|api|pipeline|dashboard|integrated|evaluated|tested|"
    r"tests?|users|regression|statistical tests?|stochastic model(?:l)?ing|интерфейс\w*|внедрил\w*|протестировал\w*)\b", re.I)
PROJECT_DELIVERY = re.compile(r"\b(?:deployed|shipped|published|внедрил\w*)\b", re.I)
IT_STUDY = re.compile(
    r"\b(?:computer science|information technology|software engineering|programming|python|sql|"
    r"javascript|typescript|linux|networking|информатик\w*|программировани\w*)\b|\bc\+\+(?!\w)", re.I)
PERSONAL_PROJECT = re.compile(r"\b(?:pet[ -]project|personal project|side project|пет[ -]проект|личный проект|учебный проект)\b", re.I)
PROJECT_ARTIFACT = re.compile(r"\b(?:api|crud|prototype|spa|web application|site|docker|mvc|vue|django|интерфейс\w*|платформ\w*|"
                              r"приложени\w*|прототип\w*|сайт\w*|веб[ -]приложени\w*)\b", re.I)
WORK_DETAIL = re.compile(r"\b(?:built|develop\w*|design\w*|implement\w*|maintain\w*|automatic|"
                         r"разработ\w*|настро\w*|реализ\w*|внедр\w*|автоматиз\w*|оптимиз\w*|backup solutions|supported storage|"
                         r"запрос\w*|тестировани\w*|работа с (?:данными|базой|spring|jdbc))\b", re.I)
LEARNING_SIGNAL = re.compile(r"\b(?:обуча\w*|самообучени\w*|без опыта|нет опыта|опыта нет|не имею опыт\w*|"
                            r"ищу стажировк\w*|сфера it нет опыта|coursework|student|currently learning|backend разработка|"
                            r"no commercial experience|информационн\w+ систем\w*|"
                            r"разработка программного обеспечения|веб[ -]разработка|спецкурс)\b", re.I)


PROJECT_ACTION = re.compile(
    r"^(?:(?:процесс|результат|мой вклад|my role):\s*)?(?:(?:I|we|our team)\s+(?:(?:has|have|successfully)\s+)*)?(?:built|develop(?:ed|ing)|implemented|deployed|created|builds|implements|optimized|performed|processed|evaluated|"
    r"engineered|integrated|architect(?:ed|ing)|"
    r"analy[sz]ed|conducted|trained|used|model(?:l)?ed|forecasted|calculated|разработ\w*|внедр\w*|проанализир\w*|әзірле\w*|енгіз\w*)\b", re.I)
SPECIALTIES = {name: re.compile(pattern, re.I) for name, pattern in {
    "vision": r"\b(?:computer vision|cv pipelines?|vision classification|image classification|object detection|vision localisation)\b",
    "identity": r"\b(?:biometric\w*|face (?:verification|recognition)|identity verification|kyc|liveness detection)\b",
    "fraud": r"\b(?:anti.fraud|fraud detection|anti.spoofing|deepfake detection)\b",
    "inference": r"\b(?:tensorrt|onnx|triton inference|inference optimization|optimizing inference)\b",
    "language": r"\b(?:large language models?|llm|rag|retrieval.augmented generation)\b",
    "speech": r"\b(?:speech recognition|speech.to.text|voice activity detection|asr)\b",
    "clinical": r"\b(?:medical imaging|radiolog\w*|chest x.ray|clinical nlp)\b",
}.items()}


ENGINEERING_SPECIALTIES = {name: re.compile(pattern, re.I) for name, pattern in {
    "distributed_systems": r"(?:distributed systems|event.driven|microservices?|микросервис\w*)",
    "reliability": r"(?:site reliability|disaster recovery|incident response|high availability|slo|отказоустойчив\w*)",
    "cloud_platform": r"(?:kubernetes|terraform|aws|azure|gcp|cloud platform|облачн\w+ инфраструктур\w*)",
    "data_platform": r"(?:data warehouse|data lake|etl|elt|spark|kafka|airflow|хранилищ\w+ данных)",
    "security": r"(?:zero trust|soc|siem|penetration testing|red team|secure sdlc|кибербезопасност\w*)",
    "performance": r"(?:latency optimization|performance tuning|load testing|query optimization|оптимизац\w+ производительност\w*)",
    "payments": r"(?:payment (?:processing|gateway|systems?)|card processing|плат[её]жн\w+ систем\w*)",
    "governance": r"(?:data governance|data lineage|data quality|regulatory reporting|управлени\w+ данными)",
    "experimentation": r"(?:product analytics|a/b testing|experimentation platform|продуктов\w+ аналитик\w*)",
    "enterprise_integration": r"(?:enterprise integration|sap|erp|integration architecture|корпоративн\w+ систем\w*)",
    "quality_engineering": r"(?:test automation|quality engineering|contract testing|автотест\w*)",
    "mobile_platform": r"(?:ios|android|flutter|mobile platform|мобильн\w+ платформ\w*)",
}.items()}


@dataclass(frozen=True)
class Candidate:
    family: str
    title: str
    grade: str | None
    evidence: int
    title_index: int
    strength: int


@dataclass(frozen=True)
class Estimate:
    family: str
    title: str
    grade: str | None
    lower: int
    point: int
    upper: int
    observations: int
    grade_observations: int
    confidence: str
    progression: tuple[int, ...]
    opportunity: dict | None = None


def specialist_tags(text, family="ml_ai"):
    patterns = SPECIALTIES if family == "ml_ai" else ENGINEERING_SPECIALTIES
    return {name for name, pattern in patterns.items() if pattern.search(text)}


def matched_opportunity(text, candidate, profiles, market, baseline, as_of=None):
    if candidate.grade not in {"senior", "lead"} or candidate.evidence < 4:
        return None
    lines = normalized_lines(text)
    months, _ = work_duration(lines, as_of)
    if months < 36:
        return None
    in_work = False
    work = []
    for line in lines:
        if heading := resume_section(line):
            in_work = heading == "experience"
        elif in_work:
            work.append(line)
    tags = specialist_tags("\n".join(work), candidate.family)
    lead = any(p.grade == "lead" and p.evidence >= 4 and p.family == candidate.family for p in profiles)
    lead = lead or any(SPECIALIST_LEAD.search(BULLET.sub("", line)) and len(line.split()) <= 16
                      for line in work)
    senior = estimate_role(market, candidate.family, "senior")
    if not senior or (not lead and months < 96):
        return None
    for offer in sorted(market.get("specialist_opportunities", []), key=lambda item: item["point"]):
        shared = tags.intersection(offer["tags"])
        transferable = lead and len(tags) >= 4 and len(shared) >= 2
        if (offer["family"] != candidate.family or offer["grade"] not in {"senior", candidate.grade}
                or offer["point"] <= max(baseline, senior[1]) or (len(shared) < 3 and not transferable)):
            continue
        # Blend the top of the senior cohort with the specialist vacancy instead of replacing the market estimate.
        weight = .70 if len(shared) >= 3 else .60
        point = mix(max(senior[1], min(senior[2], offer["point"])), offer["point"], weight)
        return {**offer, "point": point}
    return None


def upper_tier_band(market, candidate, months, baseline, upper):
    """Use only paid senior/lead observations for a documented specialist's role."""
    if (candidate.grade not in {"senior", "lead"} or candidate.strength < 4
            or months < (48 if candidate.grade == "lead" else 60)):
        return baseline, upper
    pool = market.get("specialist_pools", {}).get(candidate.family)
    if not pool:
        return baseline, upper
    # Interpolate between the ordinary estimate and the observed upper-tier midpoint.
    senior = estimate_role(market, candidate.family, "senior")
    anchor = max(baseline, min(senior[1], pool["point"])) if senior else baseline
    point = mix(anchor, max(anchor, pool["point"]), .75)
    return point, max(upper, pool["upper"], point)


@lru_cache(maxsize=1)
def load_snapshot():
    with SNAPSHOT.open(encoding="utf-8") as stream:
        market = json.load(stream)
    if market["version"] != 2 or market["market"] != "KZ" or market["currency"] != "KZT":
        raise ValueError("Unsupported salary snapshot")
    return market


def candidates(text, *, as_of=None):
    lines = []
    for raw in normalized_lines(text):
        line = PDF_ROLE_BOUNDARY.sub(" ", raw)
        previous = lines[-1] if lines else ""
        if (previous and not resume_section(previous) and not resume_section(line)
                and not BULLET.match(previous) and not BULLET.match(line)):
            joined = f"{previous} {line}"
            boundary = len(previous)
            if len(joined.split()) <= 14 and any(
                match.start() < boundary < match.end()
                for pattern in ROLE_PATTERNS.values() for match in pattern.finditer(joined)
            ):
                lines[-1] = joined
                continue
        lines.append(line)
    years_match = YEARS.search(text)
    years = min(45, int(years_match[1])) if years_match else None
    project_patterns = {
        "software": r"application|api|website|platform|service|flask|django|docker.compose|микросервис|приложени|сервис|сайт",
        "ml_ai": r"\b(?:model (?:training|inference|deployment|fine.tuning)|accuracy of the model|collaborative filtering|pytorch|tensorflow|neural|classifi\w*|inference|computer vision|machine learning|(?:ml|ai) (?:system|tool|model)|ai[ -]powered|object detection|модел\w*)\b",
        "data_engineering": r"pipeline|etl|warehouse|airflow|spark|витрин",
        "analytics_bi": r"dashboard|power bi|tableau|data analysis|survey data|experimental data|statistical (?:analysis|model(?:l)?ing|tests?)|regression|data visuali[sz]ation|stochastic model(?:l)?ing|poisson|markov chains?|дашборд",
        "quality": r"test suite|selenium|playwright|автотест",
    }
    project_lines = []
    work_lines = []
    heading = None
    for line in lines:
        if new_heading := resume_section(line):
            heading = new_heading
            if heading == "projects":
                project_lines.append("Projects")
        elif heading == "projects":
            project_lines.append(line)
        elif heading == "experience":
            work_lines.append(line)
    profiles = {}
    family_periods = defaultdict(list)
    promotable = set()
    section = None
    recent_job_date = ""
    recent_job_index = -100
    for index, line in enumerate(lines):
        if heading := resume_section(line):
            section = heading
            recent_job_date, recent_job_index = "", -100
            continue
        ranges = DATE_RANGE.search(line)
        if section == "experience" and ranges and ranges.start() == 0 and not BULLET.match(line):
            recent_job_date, recent_job_index = line, index
        marker = BULLET.match(line)
        if marker and section == "experience":
            lead = line[marker.end():].strip("* ")
            next_line = lines[index + 1] if index + 1 < len(lines) else ""
            if (dated_periods(line, as_of) or (not PROJECT_ACTION.match(lead) and dated_periods(next_line, as_of))):
                line = lead
                marker = None
        previous_row = lines[index - 1] if index else ""
        nearby_job = (section not in {"education", "projects"} and GRADE.search(line)
                      and dated_periods(previous_row, as_of) and not BULLET.match(previous_row)
                      and len(previous_row.split()) <= 14)
        dated_title = section in {None, "summary"} and dated_periods(line, as_of)
        if (section != "experience" and not nearby_job and not dated_title
                or not 1 <= len(line.split()) <= 18 or marker
                or "@" in line or re.search(r"https?://", line) or line.endswith("?")
                or re.search(r"\b(?:rs school|rolling scopes school|школа программирования)\b", line, re.I)
                or TITLE_VERB.search(line) or ADJACENT.search(line) or ASPIRATIONAL.search(line)):
            continue
        matches = [key for key, pattern in ROLE_PATTERNS.items() if pattern.search(line)]
        if section == "experience" and re.fullmatch(r"исследователь данных", line, re.I):
            details = " ".join(lines[index + 1:index + 8])
            if re.search(r"\b(?:SQL|PySpark|Airflow|ETL)\b", details, re.I):
                matches = ["data_engineering"]
        if (not matches and section == "experience" and ROLE_PATTERNS["project_management"].search(" ".join(lines[:10]))
                and re.search(r"\b(?:project manager|менеджер\w* (?:департамента|проект\w*))\b", line, re.I)):
            matches = ["project_management"]
        if (not matches and section == "experience" and re.search(
                r"\b(?:research assistant|junior researcher|младший исследователь|научный сотрудник)\b", line, re.I)):
            technical = list(takewhile(lambda row: not resume_section(row), lines[index + 1:index + 5]))
            description = "\n".join(technical)
            if (PRODUCTION.search(description) and ROLE_PATTERNS["ml_ai"].search(description)
                    or any(BULLET.match(item) and PRODUCTION.search(item)
                           and re.search(project_patterns["ml_ai"], item, re.I) for item in technical)):
                matches = ["ml_ai"]
        risk_analytics = False
        if not matches and section == "experience" and re.search(
                r"\b(?:operational risk|risk manager|риск[ -]менеджер\w*)\b", line, re.I):
            context_sample = "\n".join(takewhile(lambda row: not resume_section(row), lines[index + 1:index + 9]))
            if (re.search(r"\b(?:python|sql|stata|sas|r programming)\b", context_sample, re.I)
                    and re.search(r"\b(?:regression|value.at.risk|statistical analysis|stress.testing)\b",
                                  context_sample, re.I)):
                matches = ["analytics_bi"]
                risk_analytics = True
        if not matches:
            continue
        # Prefer a named core responsibility to a generic developer or supporting discipline.
        if "tech_leadership" in matches:
            matches = ["tech_leadership"]
        elif "project_management" in matches:
            matches = ["project_management"]
        elif len(matches) > 1 and "software" in matches and not re.search(
                r"\b(?:backend|frontend|full.?stack|software)\b", line, re.I):
            matches.remove("software")
        section_lines = []
        for following in lines[index + 1:index + 9]:
            if resume_section(following) or (period := DATE_RANGE.search(following)) and period.start() == 0 and recent_job_date:
                break
            # Responsibilities from the next job must not grade this one.
            if (2 <= len(following.split()) <= 17 and (not BULLET.match(following) or dated_periods(following, as_of))
                    and not TITLE_VERB.search(following)
                    and any(pattern.search(following) for pattern in ROLE_PATTERNS.values())):
                break
            section_lines.append(following)
        context = "\n".join(section_lines)
        if any(PERSONAL_PROJECT.search(item) for item in [line, *section_lines[:2]]):
            project_lines.extend(["Projects", *(f"• {item}" for item in section_lines if WORK_DETAIL.search(item))])
            continue
        grades = {GRADE_ALIASES.get(hit.casefold(), hit.casefold()) for hit in GRADE.findall(line)}
        if "tech_leadership" in matches and not grades:
            grades = {"lead"}
        grade = next(iter(grades)) if len(grades) == 1 else None
        date_row = next((row for row in (line, *section_lines)
                         if not BULLET.match(row) and dated_periods(row, as_of)),
                        previous_row if nearby_job else recent_job_date if index - recent_job_index <= 16 else "")
        dated_role = dated_periods(date_row, as_of)
        current_role = any(re.fullmatch(ONGOING, end, re.I) for _, end in DATE_RANGE.findall(date_row))
        role_years = merged_months(dated_role) / 12 if dated_role else years
        ownership = bool(OWNERSHIP.search(context))
        delivery = risk_analytics or bool(PRODUCTION.search(context) or WORK_DETAIL.search(context))
        if grade is None and "intern" in (line + "\n" + context).casefold() and re.search(
                r"\b(?:intern|internship|стаж[её]р|стажировка)\b", "\n".join(section_lines[:4]), re.I):
            grade = "intern"
        if grade is None and not grades:
            if TEAM.search(context) and ownership:
                grade = "lead"
            elif ownership and delivery and role_years is not None and role_years >= 3:
                grade = "senior"
            elif delivery and role_years is not None and role_years >= 2:
                grade = "middle"
            elif delivery or dated_role:
                grade = "junior"
        evidence = 3 + int(delivery) + int(ownership) + int(current_role)
        if dated_role and ("tech_leadership" in matches or "project_management" in matches):
            evidence += 2
        role_items = accomplishment_lines(["Experience", *section_lines], PRODUCTION)
        measured_result = any(METRIC.search(item) and OUTCOME.search(item) for item in role_items)
        sustained_work = merged_months(dated_role) >= 6
        for family in matches:
            strength = 2 * int(delivery) + ownership + measured_result + sustained_work
            candidate = Candidate(family, line, grade, evidence, index, strength)
            key = family, grade == "intern"
            previous = profiles.get(key)
            if grade != "intern":
                family_periods[family].extend(dated_role)
                if delivery and not grades:
                    promotable.add((family, index))
            rank = LEVELS.index(grade) if grade in LEVELS else -1
            prior = LEVELS.index(previous.grade) if previous and previous.grade in LEVELS else -1
            if (previous is None or evidence > previous.evidence + 1
                    or (evidence >= previous.evidence - 1 and (rank, evidence, strength) >
                        (prior, previous.evidence, previous.strength))):
                profiles[key] = candidate
    for key, profile in profiles.items():
        if ((profile.family, profile.title_index) in promotable and profile.grade == "junior"
                and merged_months(family_periods[profile.family]) >= 24):
            profiles[key] = replace(profile, grade="middle")
    if not profiles:
        if IT_STUDY.search(text):
            excerpts = [line for line in lines if PROJECT_ARTIFACT.search(line) and WORK_DETAIL.search(line)]
            if not project_lines and excerpts:
                project_lines = ["Projects", *(f"• {line}" for line in excerpts)]
        described_builds = [item for item in project_lines if re.search(
            r"\b(?:built from scratch|разработан\w* с нуля)\b", item, re.I)]
        applied = {item.casefold(): item for item in accomplishment_lines(project_lines, PROJECT_ACTION)
                   if PROJECT_ACTION.match(item) or PROJECT_DELIVERY.search(item)
                   or (METRIC.search(item) and OUTCOME.search(item))
                   or (re.search(r"\b(?:api|flask|django|gRPC|PyTorch|TensorFlow)\b", item, re.I)
                       and re.search(r"\b(?:platform|prototype|model|application|service|backend|crud|"
                                     r"прототип|модель|приложение|сервис)\b", item, re.I))}
        for family, pattern in project_patterns.items():
            relevant = [item for item in applied.values() if re.search(pattern, item, re.I)]
            described = [item for item in described_builds if re.search(pattern, item, re.I)]
            if len(described) >= 2:
                profiles[family] = Candidate(family, ROLE_TITLES[family][0], "intern", 3, len(lines), 2)
                continue
            if not relevant:
                # A named artifact with its implementation details supports learning-level pay.
                basic = any(re.search(pattern, item, re.I) and re.search(
                    r"\b(?:crud|rest(?:ful+)?\s+api|prototype|clone|прототип|микросервис\w*)\b", item, re.I)
                    for item in project_lines)
                if basic:
                    profiles[family] = Candidate(family, ROLE_TITLES[family][0], "student", 1, len(lines), 0)
                continue
            independent = [item for item in relevant if not LEARNING.search(item)]
            impact = any(METRIC.search(item) and OUTCOME.search(item) for item in independent)
            practical = any(PRACTICAL_PROJECT.search(item) for item in independent)
            delivery_evidence = any(PRODUCTION.search(item) and PRACTICAL_PROJECT.search(item)
                                    for item in independent)
            delivered = any(PROJECT_DELIVERY.search(item) for item in independent)
            grade = ("intern" if impact or delivered or delivery_evidence
                     or (len(independent) >= 2 and practical) else "student")
            strength = min(len(independent), 2) + int(impact)
            profiles[family] = Candidate(family, ROLE_TITLES[family][0], grade,
                                         1 + strength, len(lines), strength)
        if not profiles and any(re.fullmatch(r"(?:intern|стаж[её]р|trainee)", line, re.I) for line in work_lines):
            header = " ".join(lines[:12])
            for family, pattern in project_patterns.items():
                demonstrated = [item for item in work_lines if re.search(pattern, item, re.I) and PRODUCTION.search(item)]
                if demonstrated and ROLE_PATTERNS[family].search(header):
                    profiles[family] = Candidate(family, ROLE_TITLES[family][0], "intern", 3, 0, 1)
        months, _ = work_duration(lines, as_of)
        early_career = student_stage(lines, months, None, as_of) or (
            months < 24 and LEARNING_SIGNAL.search(text) and any(resume_section(line) == "education" for line in lines)
        )
        if not profiles and early_career and (IT_STUDY.search(text)
                or any(pattern.search(text) for pattern in ROLE_PATTERNS.values())):
            focus = [family for family, pattern in ROLE_PATTERNS.items() if pattern.search(" ".join(lines[1:5]))]
            family = focus[0] if len(focus) == 1 else "_student"
            profiles[family] = Candidate(family, "IT learner", "student", 1, len(lines), 0)
    return tuple(profiles.values())


def mix(left, right, weight):
    return round(math.exp((1 - weight) * math.log(left) + weight * math.log(right)))


def estimate_junior(market, family):
    cohort = market["families"].get(family, {})
    local = cohort.get("grades", {}).get("junior")
    local_n = local["n"] if local else 0
    if local_n >= MIN_ROLE:
        return (*local["band"], local_n, local_n, "Moderate")

    pooled = market["junior_pools"].get(family)
    if pooled and pooled["n"] >= MIN_ROLE:
        lower, point, upper = pooled["band"]
        n = pooled["n"]
    elif local_n >= 4:
        lower, point, upper = local["band"]
        n = local_n
    else:
        return None
    if local:
        lower = min(lower, local["band"][0])
        upper = max(upper, local["band"][2])
    lower = min(lower, round(point * .63))
    upper = max(upper, round(point * 1.45))
    # Sparse bands are intentionally wider than the observed junior percentiles.
    lower = max(0, round(point - 1.15 * (point - lower)))
    upper = round(point + 1.15 * (upper - point))
    return lower, point, upper, n, local_n, "Low"


def estimate_role(market, family, grade, *, role_only=False):
    if grade == "junior" and not role_only:
        return estimate_junior(market, family)
    if grade == "student":
        if role_only or not (intern := estimate_role(market, family, "intern")):
            return None
        lower, point, _, observations, _, _ = intern
        # No student-pay cohort. Model a readiness benchmark below paid internships.
        return round(lower * .70), round(point * .70), round(point * .85), observations, 0, "Low"
    if grade == "intern":
        if role_only:
            return None
        local = market["families"].get(family, {}).get("grades", {}).get("intern")
        local_n = local["n"] if local else 0
        if local_n >= 4:
            confidence = "Moderate" if local_n >= MIN_ROLE else "Low"
            band, observations = local["band"], local_n
        else:
            pool = market.get("intern_pool")
            if not pool or pool["n"] < MIN_ROLE:
                return None
            band, observations, confidence = pool["band"], pool["n"], "Low"
        junior = estimate_junior(market, family)
        if junior and band[1] > junior[1] * .80:
            scale = junior[1] * .80 / band[1]
            band = tuple(round(value * scale) for value in band)
            confidence = "Low"
        return (*band, observations, local_n, confidence)
    families = market["families"]
    cohort = families.get(family)
    fallback = False
    if (not cohort or cohort["all"]["n"] < MIN_ROLE) and family in DATA_FAMILIES:
        cohort = families.get("_data")
        fallback = True
    if not cohort or cohort["all"]["n"] < MIN_ROLE:
        return None
    base = cohort["all"]
    graded = None if role_only or not grade else cohort["grades"].get(grade)
    if grade in {"senior", "lead"} and graded and graded["n"] >= MIN_ROLE and not fallback:
        return (*graded["band"], graded["n"], graded["n"], "Moderate")
    if graded and graded["n"] >= 4:
        weight = graded["n"] / (graded["n"] + 12)
        lower, point, upper = (mix(a, b, weight) for a, b in zip(base["band"], graded["band"], strict=True))
        n_grade = graded["n"]
    else:
        lower, point, upper = base["band"]
        n_grade = 0
    local_senior = cohort["grades"].get("senior")
    if grade == "lead" and not fallback and local_senior and local_senior["n"] >= MIN_ROLE:
        senior_low, senior_point, senior_upper = local_senior["band"]
        lower = max(lower, senior_low)
        point = max(point, senior_point)
        upper = max(upper, senior_upper)
    if fallback or n_grade < 12:
        lower = min(lower, round(point * .63))
        upper = max(upper, round(point * 1.45))
    confidence = "Moderate" if n_grade >= 12 and not fallback else "Low"
    return lower, point, upper, base["n"], n_grade, confidence


def pay_progression(market, family, grade, point):
    """Illustrate progress toward observed pay, including the upper end of the market."""
    if grade not in LEVELS:
        return ()
    cohorts = market["families"].get(family, {}).get("grades", {})
    anchors = [point]
    upper = point
    if grade == "student" and (intern := estimate_role(market, family, "intern")):
        anchors.append(intern[1])
        upper = intern[2]
    for level in LEVELS[LEVELS.index(grade):]:
        cohort = cohorts.get(level)
        if not cohort or cohort["n"] < MIN_ROLE:
            continue
        _, typical, high = cohort["band"]
        if level != grade and typical > anchors[-1]:
            anchors.append(typical)
        upper = max(upper, high)
    if upper > anchors[-1]:
        anchors.append(upper)
    if len(anchors) == 1:
        return ()
    # Evenly space the observed pay milestones across the illustrative timeline.
    steps = []
    for year in range(6):
        position = year * (len(anchors) - 1) / 5
        left = int(position)
        steps.append(anchors[left] if left == len(anchors) - 1 else
                     mix(anchors[left], anchors[left + 1], position - left))
    return tuple(steps)


def appraise(text, market=None, *, as_of=None):
    market = load_snapshot() if market is None else market
    options = []
    profiles = candidates(text, as_of=as_of)
    for candidate in profiles:
        band = estimate_role(market, candidate.family, candidate.grade)
        if band is not None:
            options.append((candidate, band))
    if not options:
        return None
    regular = [(candidate, band) for candidate, band in options
               if candidate.grade not in {"student", "intern"} and
               (candidate.grade is not None or candidate.strength >= 3)]
    internships = [(candidate, band) for candidate, band in options if candidate.grade == "intern"]
    options = regular or internships or options
    evidence = max(candidate.evidence for candidate, _ in options)
    # Only choose a higher-paying alternative when its evidence is comparably strong.
    eligible = [item for item in options if item[0].evidence >= evidence - 1]
    # A substantiated specialist vacancy can give a comparable work history its best market match.
    priced = [(candidate, band, matched_opportunity(text, candidate, profiles, market, band[1], as_of))
              for candidate, band in eligible]
    candidate, band, opportunity = max(priced, key=lambda item: (
        bool(item[2]), item[0].evidence, item[0].strength, -item[0].title_index, item[1][1],
    ))
    lower, point, upper, observations, grade_observations, confidence = band
    if candidate.grade and grade_observations:
        # The vacancy band stays fixed. A thin cohort supports a smaller movement.
        cap = .06 if confidence == "Low" else .10
        relative_strength = (candidate.strength - 2.5) / 2.5
        point = min(upper, max(lower, round(point * (1 + cap * relative_strength))))
    if candidate.grade == "lead" and grade_observations < MIN_ROLE:
        senior = market["families"].get(candidate.family, {}).get("grades", {}).get("senior")
        if senior and senior["n"] >= MIN_ROLE:
            point = max(point, senior["band"][1])
    if not opportunity:
        months, _ = work_duration(normalized_lines(text), as_of)
        point, upper = upper_tier_band(market, candidate, months, point, upper)
    progression = pay_progression(market, candidate.family, candidate.grade, point)
    title = ROLE_TITLES.get(candidate.family, ("IT learner",))[0]
    return Estimate(candidate.family, title, candidate.grade,
                    lower, point, upper, observations, grade_observations, confidence, progression, opportunity)
