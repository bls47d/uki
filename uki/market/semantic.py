"""Local résumé pay estimate from advertised and regression-priced vacancies."""

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SHORTLIST_SIZE = 150
UNPRICED_LIMIT = 10
MIN_EARLY_CAREER_COMPARABLES = 5
EARLY_CAREER_LEVELS = ("intern", "junior")
EXPERIENCE_TOLERANCE_MONTHS = 12
FAMILY_SIMILARITY_MARGIN = .02
OWNERSHIP_SHORTLIST_SIZE = 20
MIN_OWNERSHIP_COMPARABLES = 5
OWNERSHIP_PREDICTION_WEIGHT = .5
TEAM_RESPONSIBILITY = re.compile(
    r"\b(?:led|leading|managed|managing|headed|supervised)\b.{0,50}\b(?:team|engineers|researchers|staff)\b"
    r"|\b(?:руковод\w*|управля\w*)\s+(?:[\w-]+\s+){0,3}команд\w*",
    re.I,
)
DECISION_RESPONSIBILITY = re.compile(
    r"\b(?:owned|designed|defined|set|directed|drove|approved|ответствен\w*|определ\w*|руковод\w*)\b"
    r".{0,100}\b(?:roadmap|architecture|compensation plans?|sales targets?|budget|production rollout|"
    r"technical strategy|service reliability|launch|implementation|архитектур\w*|бюджет\w*|внедрени\w*)\b",
    re.I,
)
OUTCOME_EVIDENCE = re.compile(
    r"\b(?:revenue|costs?|latency|throughput|uptime|availability|accuracy|incidents?|"
    r"customers?|users?|branches|time saved|выручк\w*|доход\w*|задержк\w*|"
    r"расход\w*|пользовател\w*|просто\w*)\b",
    re.I,
)
MEASURED_RESULT = re.compile(
    r"\d[\d,.]*\s*(?:%|ms\b|seconds?\b|million\b|billion\b|млн\b|млрд\b|"
    r"users?\b|customers?\b|branches?\b)|(?:[₸$]|\bKZT\s+)\s*\d",
    re.I,
)
TRAINING_ROLE = re.compile(
    r"\b(?:coach|teacher|tutor|mentor|instructor|teaching assistant|camp counselor|event organizer|"
    r"head judge|problem setter|преподаватель\w*|репетитор\w*|тренер\w*|"
    r"ұстаз|мұғалім)\b", re.I,
)
STARTUP_RESIDENT = re.compile(r"\b(?:hub|accelerator)\s*[—–:-]\s*resident\b", re.I)
COURSE_ENTRY = re.compile(
    r"\b(?:boot\s*camp|coursework|training (?:course|program)|capstone project|"
    r"(?:master['’]?s?|bachelor['’]?s?) thesis|учебн\w*\s+курс\w*)\b", re.I,
)
WORK_ROLE_WORD = re.compile(
    r"\b(?:developer|engineer|analyst|scientist|designer|researcher|research (?:assistant|fellow)|"
    r"technician|intern|manager|administrator|consultant|инженер\w*|аналитик\w*|"
    r"разработчик\w*|исследователь\w*|стаж[её]р\w*)\b", re.I,
)
JUNIOR_ROLE = re.compile(
    r"\b(?:junior|jr\.?|младш\w*|джуниор\w*|кіші)\b.{0,65}"
    r"\b(?:engineer|developer|scientist|analyst|designer|administrator|tester|"
    r"инженер\w*|разработчик\w*|аналитик\w*|дизайнер\w*|тестировщик\w*)\b", re.I,
)
RESEARCH_ROLE = re.compile(
    r"\b(?:research (?:assistant|fellow|associate)|(?:junior|graduate|undergraduate) researcher|"
    r"младш\w*\s+исследовател\w*|(?:научн\w*|лабораторн\w*)\s+"
    r"(?:сотрудник\w*|ассистент\w*)|зерттеу\s+ассистент\w*)\b", re.I,
)
GRADUATE_DEGREE = re.compile(
    r"\b(?:master(?:['’]s)?|m\.?\s*sc\.?|m\.?\s*a\.?|ph\.?\s*d\.?|"
    r"магистр\w*|докторант\w*|магистрант\w*)\b", re.I,
)
MIXED_WORK_HEADING = re.compile(
    r"^(?:experience\s*(?:&|and|/)\s*projects?|projects?\s*(?:&|and|/)\s*experiences?|"
    r"опыт\s*(?:и|/)\s*проекты)\s*:?$", re.I,
)
PLACEMENT_ROLE = re.compile(r"\b(?:intern\w*|trainee|стаж[её]р\w*|стажировк\w*|тағылымдамашы)\b", re.I)
PLACEMENT_PROJECT = re.compile(
    r"^(?:worked on|contributed to|работал\w* над|участвовал\w* в)\s+.+"
    r"\b(?:using|implemented|deployed|с использованием|внедрил\w*)\b", re.I,
)
WORK_ARTIFACT = re.compile(
    r"\b(?:api|app(?:lication)?s?|website|dashboard|pipeline|model|detector|classifier|"
    r"index|service|system|tool|automation|workflow|algorithm|database|reports?|test suite|"
    r"приложени\w*|сайт\w*|сервис\w*|модел\w*|алгоритм\w*|систем\w*|"
    r"пайплайн\w*|баз\w* данн\w*|дашборд\w*|отч[её]т\w*)\b", re.I,
)
WORK_FUNCTION = re.compile(
    r"\b(?:that|which|to|for|чтобы|котор\w*|для)\s+\S+(?:\s+\S+){2,}", re.I,
)
OPERATIONAL_DELIVERY = re.compile(
    r"\b(?:deploy(?:ed|ing)?|ship(?:ped|ping)?|launch(?:ed|ing)?|maintain(?:ed|ing)?|"
    r"rolled out|in production|integrated into|adopted by|used by|"
    r"разверн\w*|внедр\w*|сопровожд\w*|эксплуатаци\w*)\b", re.I,
)
IMPLEMENTED = re.compile(r"^(?:implemented|реализовал\w*|реализова\w*)\b", re.I)
JUNIOR_DELIVERY = re.compile(
    r"^(?:built|develop\w*|implement\w*|creat\w*|design\w*|wrote|writ\w*|deploy\w*|"
    r"test\w*|automat\w*|maintain\w*|analy[sz]\w*|improv\w*|increas\w*|"
    r"comput\w*|calculat\w*|model(?:ed|led|ing|ling)|mathematical analy(?:sis|[sz]e)|"
    r"development(?: and support)? of|implementation of|(?:market data |market |data |statistical )analysis|"
    r"optimization of|performance and scalability optimization|"
    r"performed (?:statistical analysis|experiments?|simulations?|tests?)|разработ\w*|внедр\w*|"
    r"созда\w*|настро\w*|протестир\w*|разверн\w*|оцифров\w*|автоматиз\w*|"
    r"әзірле\w*|енгіз\w*)\b", re.I,
)
METHOD_RESULT = re.compile(
    r"^(?:using |by |пут[её]м |с помощью ).{10,135}"
    r"\b(?:achieved|reduced|improved|detected|identified|достиг\w*|сниз\w*|улучш\w*|"
    r"выяв\w*|повыс\w*)\b", re.I,
)
RELATED_EARLY_CAREER_FAMILIES = (
    frozenset({"analytics_bi", "business_analysis", "data_ai", "data_engineering"}),
    frozenset({"software", "quality", "enterprise_systems"}),
    frozenset({"infrastructure", "it_support", "security"}),
)
RIDGE_PENALTIES = (.001, .01, .1, 1., 10., 100.)
CONTACT = re.compile(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|https?://\S+|\+\d[\d ()-]{7,}\d", re.I)


@dataclass(frozen=True)
class PayEstimate:
    estimate_kzt: int
    advertised_only_kzt: int
    advertised_count: int
    predicted_count: int
    comparison_scope: str = "general"
    comparison_family: str | None = None
    advertised_p15_kzt: int | None = None
    advertised_p90_kzt: int | None = None


def feature_matrix(rows, vectors):
    categories = [
        np.array([row[key] == value for row in rows])
        for key in ("family", "grade")
        for value in sorted({row[key] for row in rows if row[key]})
    ]
    return np.column_stack([vectors, *categories]).astype(float)


def fit_ridge(features, pay, train, validation, *, refit=False):
    """Choose the ridge penalty by validation MAE using advertised pay only."""
    known = train[np.isfinite(pay[train])]
    if not len(known) or not len(validation) or not np.isfinite(pay[validation]).all():
        raise ValueError("Training and validation need advertised salaries")
    center, pay_mean, gram, target = regression_inputs(features, pay, known)
    identity = np.eye(len(center))

    def validation_error(penalty):
        coef = np.linalg.solve(gram + penalty * identity, target)
        fitted = predict(features[validation], center, coef, pay_mean)
        return float(np.abs(fitted - pay[validation]).mean())

    penalty = min(RIDGE_PENALTIES, key=validation_error)
    if refit:
        center, pay_mean, gram, target = regression_inputs(
            features, pay, np.flatnonzero(np.isfinite(pay))
        )
    coef = np.linalg.solve(gram + penalty * identity, target)
    return center, coef, float(pay_mean), penalty


def regression_inputs(features, pay, indices):
    center = features[indices].mean(axis=0)
    pay_mean = pay[indices].mean()
    centered = features[indices] - center
    return center, pay_mean, centered.T @ centered, centered.T @ ((pay[indices] - pay_mean) / 1000)


def predict(features, center, coef, pay_mean):
    return np.maximum(65_000, pay_mean + (features - center) @ coef * 1000)


def estimate(scores, pay, undisclosed, predictions, *, use_predictions=True,
             prediction_weight=1., scope="general", family=None, families=None):
    """Rank comparable ads, then price at most ten without disclosed salary."""
    advertised_mask = np.isfinite(pay)
    predictable = undisclosed & np.isfinite(predictions) & ~advertised_mask
    candidates = advertised_mask | predictable if use_predictions else advertised_mask
    available = np.flatnonzero(candidates & np.isfinite(scores))
    shortlist = available[np.argsort(-scores[available], kind="stable")[:SHORTLIST_SIZE]]
    advertised = shortlist[advertised_mask[shortlist]]
    if not len(advertised):
        return None
    unpriced = shortlist[predictable[shortlist]][:UNPRICED_LIMIT] if use_predictions else shortlist[:0]
    selected = np.r_[advertised, unpriced]
    weights = np.exp((scores[selected] - scores[selected].max()) / .05)
    weights[len(advertised):] *= prediction_weight
    values = np.r_[pay[advertised], predictions[unpriced]]
    advertised_weights = weights[:len(advertised)]
    by_pay = np.argsort(pay[advertised], kind="stable")
    cumulative = np.cumsum(advertised_weights[by_pay])
    indexes = by_pay[np.searchsorted(cumulative, cumulative[-1] * np.array([.15, .90]))]
    lower, upper = (round(float(pay[advertised[i]])) for i in indexes)
    if family is None and families is not None:
        labels, inverse = np.unique(families[advertised], return_inverse=True)
        family = str(labels[np.argmax(np.bincount(inverse, weights=advertised_weights))])
    return PayEstimate(
        round(float(np.average(values, weights=weights))),
        round(float(np.average(pay[advertised], weights=weights[:len(advertised)]))),
        len(advertised),
        len(unpriced),
        scope,
        family,
        lower,
        upper,
    )


def resume_vectors(text, model_dir):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    clean = " ".join(CONTACT.sub("", text).split())
    chunks = re.findall(r".{1,740}(?:\s|$)", clean)[:8]
    if not chunks:
        return None
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    tokenizer.enable_truncation(max_length=128)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_dir / "model.onnx"), sess_options=options,
                                  providers=["CPUExecutionProvider"])
    tokens = tokenizer.encode_batch(["query: " + chunk for chunk in chunks])
    mask = np.array([token.attention_mask for token in tokens], dtype=np.int64)
    ids = np.array([token.ids for token in tokens], dtype=np.int64)
    values = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
    states = session.run(None, {item.name: values[item.name] for item in session.get_inputs()})[0]
    pooled = (states * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
    return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype(np.float32)


def recover_work_date_lines(lines):
    """Restore PDF date separators and compact bulleted employer rows."""
    from uki.resume.evidence import BULLET, DATE_RANGE, DATE_TOKEN, ONGOING, section
    from uki.resume.pdf import ACTION

    private_separator = re.compile(
        rf"({DATE_TOKEN})\s*[\ue000-\uf8ff]+\s*({DATE_TOKEN}|{ONGOING})(?!\w)", re.I
    )
    work = False
    recovered = []
    for line in lines:
        heading = section(line)
        if heading:
            work = heading == "experience"
        if work:
            line = private_separator.sub(r"\1 - \2", line)
            bullet, dates = BULLET.match(line), DATE_RANGE.search(line)
            if bullet and dates and not line[dates.end():].strip():
                employer = line[bullet.end():dates.start()].strip()
                if len(employer.split()) <= 10 and not ACTION.match(employer):
                    line = line[bullet.end():]
        recovered.append(line)
    return recovered


def work_role_blocks(lines, *, mixed_only=False):
    """Recover dated roles, requiring corroborating duties inside mixed project sections."""
    from uki.resume.evidence import BULLET, DATE_RANGE, section

    work = False
    mixed = False
    block = []
    for index, line in enumerate(lines):
        heading = section(line)
        mixed_heading = bool(MIXED_WORK_HEADING.fullmatch(line))
        new_role = (work or mixed) and not BULLET.match(line) and bool(DATE_RANGE.search(line))
        if heading or mixed_heading or new_role:
            if block and (work or verified_early_role(block)):
                yield block
            block = []
        if heading or mixed_heading:
            work = not mixed_only and heading == "experience"
            mixed = mixed_heading
        elif new_role or block:
            block.append(line)
            if new_role and not WORK_ROLE_WORD.search(DATE_RANGE.sub("", line)):
                for previous in reversed(lines[max(0, index - 2):index]):
                    if section(previous) or BULLET.match(previous) or DATE_RANGE.search(previous):
                        break
                    if len(previous.split()) <= 12 and WORK_ROLE_WORD.search(previous):
                        block.append(previous)
                        break
    if block and (work or verified_early_role(block)):
        yield block


def work_role_header(block):
    from uki.resume.evidence import BULLET, DATE_RANGE

    header = [DATE_RANGE.sub("", block[0])]
    if (len(block) > 1 and not BULLET.match(block[1]) and len(block[1].split()) <= 12
            and not COURSE_ENTRY.search(block[1])):
        header.append(block[1])
    return " ".join(header)


def role_deliverables(block):
    from uki.resume.evidence import BULLET, card_accomplishments

    bullet_duties = [BULLET.sub("", line) for line in block[1:] if BULLET.match(line)]
    bullet_delivery = [line for line in bullet_duties if len(line.split()) >= 6
                       and (JUNIOR_DELIVERY.match(line) or METHOD_RESULT.search(line))]
    if len(bullet_delivery) >= 2:
        return bullet_delivery
    duties = card_accomplishments(["Experience", *block[1:]], JUNIOR_DELIVERY)
    return [line for line in duties if len(line.split()) >= 6
            and (JUNIOR_DELIVERY.match(line) or METHOD_RESULT.search(line))]


def verified_early_role(block):
    header = work_role_header(block)
    deliverables = role_deliverables(block)
    named_role = JUNIOR_ROLE.search(header) or RESEARCH_ROLE.search(header)
    operated_work = WORK_ROLE_WORD.search(header) and any(
        WORK_ARTIFACT.search(duty)
        and (OPERATIONAL_DELIVERY.search(duty) or (IMPLEMENTED.match(duty) and WORK_FUNCTION.search(duty)))
        for duty in deliverables
    )
    return (
        not PLACEMENT_ROLE.search(header)
        and bool(named_role or operated_work)
        and len(set(deliverables)) >= 2
    )


def junior_work_evidence(blocks):
    evidence = []
    for block in blocks:
        if verified_early_role(block):
            evidence.append(" ".join([work_role_header(block), *role_deliverables(block)]))
    return "\n".join(evidence)


def substantial_placement_evidence(blocks, as_of):
    """Use real work outputs from placements to qualify for and search junior jobs."""
    from uki.resume.evidence import card_accomplishments, dated_periods

    evidence = []
    delivered = False
    for block in blocks:
        header = work_role_header(block)
        if not PLACEMENT_ROLE.search(header) or not dated_periods(block[0], as_of):
            continue
        deliverables = role_deliverables(block)
        delivered |= any(
            WORK_ARTIFACT.search(duty) and (WORK_FUNCTION.search(duty) or OPERATIONAL_DELIVERY.search(duty))
            for duty in deliverables
        )
        if not deliverables:
            duties = card_accomplishments(["Experience", *block[1:]], PLACEMENT_PROJECT)
            deliverables = [duty for duty in duties if PLACEMENT_PROJECT.match(duty)]
        if deliverables:
            evidence.append(" ".join([header, *deliverables]))
    return "\n".join(evidence) if delivered else ""


def resume_scope_evidence(text):
    """Read dated work and technical research separately from coursework and projects."""
    from uki.resume.evidence import (
        DATE_RANGE, ONGOING, month_index, normalized_lines, resume_as_of, section, student_stage,
        today_almaty, work_duration,
    )

    lines = normalized_lines(text)
    as_of = resume_as_of(text, getattr(text, "created", None))
    dated = recover_work_date_lines(lines)
    blocks = list(work_role_blocks(dated))
    role_headers = {block[0] for block in blocks}
    excluded = {line for previous, line in zip(dated, dated[1:])
                if line in role_headers and COURSE_ENTRY.search(previous)}
    for block in blocks:
        header = work_role_header(block)
        training_only = TRAINING_ROLE.search(header) and not WORK_ROLE_WORD.search(header)
        if (COURSE_ENTRY.search(header) or training_only
                or (STARTUP_RESIDENT.search(header) and not role_deliverables(block))):
            excluded.add(block[0])
    blocks = [block for block in blocks if block[0] not in excluded]
    recovered = [block[0] for block in work_role_blocks(dated, mixed_only=True) if block[0] not in excluded]
    dated_work = ["Projects" if MIXED_WORK_HEADING.fullmatch(line) else line
                  for line in dated if line not in excluded]
    if recovered:
        dated_work.extend(["Experience", *recovered])
    if as_of is None and junior_work_evidence(blocks):
        # With no reliable CV date, an open-ended junior role does not prove
        # the person stayed there until today.
        markers = [month_index(left, 1) if re.fullmatch(ONGOING, right, re.I)
                   else month_index(right, 12)
                   for block in blocks for left, right in DATE_RANGE.findall(block[0])]
        latest = max(markers, default=0)
        if latest:
            as_of = min(date(latest // 12, latest % 12 + 1, 1), today_almaty())
    months, _ = work_duration(dated_work, as_of)
    in_experience = False
    in_education = False
    graduate_degree = False
    stated_months = []
    for line in lines:
        heading = section(line)
        if heading:
            in_experience = heading in {"experience", "summary"}
            in_education = heading == "education"
        elif in_education and GRADUATE_DEGREE.search(line):
            graduate_degree = True
        elif in_experience:
            mentions = re.findall(
                r"\b(\d{1,2})\+?\s*(?:years? (?:of )?(?:professional )?experience|лет опыта|года опыта)\b",
                line, re.I,
            )
            stated_months.extend(int(value) * 12 for value in mentions)
    months = max([months, *stated_months])
    sections = {section(line) for line in lines}
    education_projects_only = (
        "education" in sections and "projects" in sections and "experience" not in sections
    )
    early = (
        0 < months < 12
        or bool(student_stage(lines, months, None, as_of))
        or (months == 0 and education_projects_only)
    )
    research = [block for block in blocks if RESEARCH_ROLE.search(work_role_header(block))]
    graduate_research = graduate_degree and bool(junior_work_evidence(research))
    work_evidence = junior_work_evidence(research if graduate_research else blocks)
    if early and not work_evidence and not graduate_research:
        work_evidence = substantial_placement_evidence(blocks, as_of)
    return months, early and not graduate_research, work_evidence, graduate_research


def resume_experience_scope(text):
    months, early, _, _ = resume_scope_evidence(text)
    return months, early


def experience_compatible(scores, index, months, early):
    if "minimum_experience_years" not in index or (not early and months == 0):
        return scores
    years = index["minimum_experience_years"]
    eligible = ~np.isfinite(years) | (years * 12 <= months + EXPERIENCE_TOLERANCE_MONTHS)
    return np.where(eligible, scores, -np.inf)


def ranked_early_career_families(scores, families, levels):
    """Rank families by the mean similarity of their strongest entry-level ads."""
    eligible = np.isfinite(scores) & np.isin(levels, EARLY_CAREER_LEVELS)
    ranking = []
    for family in np.unique(families[eligible]):
        matches = np.sort(scores[eligible & (families == family)])
        if len(matches) >= 3:
            ranking.append((float(matches[-5:].mean()), str(family)))
    if not ranking:
        return []
    ranking.sort(key=lambda pair: (-pair[0], pair[1]))
    minimum = ranking[0][0] - FAMILY_SIMILARITY_MARGIN
    return [family for similarity, family in ranking if similarity >= minimum]


def estimate_early_career(scores, index, *, junior_first=False, allow_internships=True):
    if "matching_scope" not in index or "family" not in index:
        return None
    families, levels = index["family"], index["matching_scope"]
    pay, undisclosed, predictions = index["pay"], index["undisclosed"], index["predictions"]
    ranked = ranked_early_career_families(scores, families, levels)
    stages = (
        ("intern", "same_role_internships", "related_internships"),
        ("junior", "same_role_junior_benchmark", "related_junior_benchmark"),
    )
    if junior_first:
        stages = stages[::-1]
    for level, same_scope, related_scope in stages:
        if level == "intern" and not allow_internships:
            continue
        level_mask = levels == level
        for family in ranked:
            peers = next((group for group in RELATED_EARLY_CAREER_FAMILIES if family in group), {family})
            pools = (
                (same_scope, families == family),
                (related_scope, np.isin(families, tuple(peers))),
            )
            for scope, family_mask in pools:
                pool = level_mask & family_mask
                result = estimate(np.where(pool, scores, -np.inf), pay, undisclosed, predictions,
                                  use_predictions=False, scope=scope, family=family)
                if result and result.advertised_count >= MIN_EARLY_CAREER_COMPARABLES:
                    return result
    return None


def has_delivery_ownership(text):
    """Require evidence from work entries, rather than a job title or years alone."""
    from uki.resume.evidence import accomplishment_lines, normalized_lines, section
    from uki.resume.pdf import ACTION

    work_lines = []
    work = False
    for line in normalized_lines(text):
        heading = section(line)
        if heading:
            work = heading == "experience"
        if work:
            work_lines.append(line)
    bullets = accomplishment_lines(work_lines, ACTION)
    if any(DECISION_RESPONSIBILITY.search(line) and OUTCOME_EVIDENCE.search(line)
           and MEASURED_RESULT.search(line) for line in bullets):
        return True
    return (
        any(TEAM_RESPONSIBILITY.search(line) for line in bullets)
        and any(DECISION_RESPONSIBILITY.search(line) for line in bullets)
    )


def estimate_ownership_matches(scores, index):
    """Use the closest comparable delivery roles before considering broader titles."""
    if "matching_scope" not in index or "vacancy_ownership" not in index:
        return None
    levels = index["matching_scope"]
    comparable = index["vacancy_ownership"] | np.isin(levels, ("senior", "lead"))
    scoped_scores = np.where(comparable, scores, -np.inf)
    order = np.argsort(-scoped_scores, kind="stable")[:OWNERSHIP_SHORTLIST_SIZE]
    chosen = np.full_like(scoped_scores, -np.inf)
    chosen[order] = scoped_scores[order]
    result = estimate(chosen, index["pay"], index["undisclosed"], index["predictions"],
                      prediction_weight=OWNERSHIP_PREDICTION_WEIGHT, scope="delivery_ownership",
                      families=index.get("family"))
    return result if result and result.advertised_count >= MIN_OWNERSHIP_COMPARABLES else None


def estimate_resume(text, index_path, model_dir):
    months, early, work_evidence, graduate_research = resume_scope_evidence(text)
    research_benchmark = graduate_research and months < 12
    query = work_evidence if work_evidence and (early or research_benchmark) else text
    queries = resume_vectors(query, model_dir)
    if queries is None:
        return None
    with np.load(index_path, allow_pickle=False) as index:
        scores = (index["vectors"] @ queries.T).max(axis=1)
        eligible = np.isfinite(index["pay"]) | (index["undisclosed"] & np.isfinite(index["predictions"]))
        scores = np.where(eligible, scores, -np.inf)
        scores = experience_compatible(scores, index, months, early)
        if early or research_benchmark:
            return estimate_early_career(scores, index, junior_first=bool(work_evidence),
                                         allow_internships=not research_benchmark)
        owns_delivery = has_delivery_ownership(text)
        if (months >= 12 or owns_delivery) and "matching_scope" in index:
            is_internship = index["matching_scope"] == "intern"
            if "vacancy_internship" in index:
                is_internship |= index["vacancy_internship"]
            scores = np.where(is_internship, -np.inf, scores)
        if owns_delivery:
            scoped = estimate_ownership_matches(scores, index)
            if scoped is not None:
                return scoped
        return estimate(scores, index["pay"], index["undisclosed"], index["predictions"],
                        families=index.get("family"))


def main():
    from pypdf.errors import PdfReadError

    from uki.resume.pdf import UnreadablePDF, read_pdf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report-input", type=Path)
    args = parser.parse_args()
    try:
        text = read_pdf(args.pdf)
    except (UnreadablePDF, PdfReadError) as error:
        parser.exit(2, f"{error}\n")
    result = estimate_resume(text, args.index, args.model)
    salary = asdict(result) if result else None
    if args.report_input:
        payload = {"text": str(text), "salary": salary, "used_ocr": text.used_ocr}
        if created := getattr(text, "created", None):
            payload["created"] = created.isoformat()
        if hasattr(text, "card_text"):
            payload["card_text"] = text.card_text
        args.report_input.write_text(json.dumps(payload), encoding="utf-8")
    else:
        print(json.dumps(salary))


if __name__ == "__main__":
    main()
