"""Extract résumé structure and dated work from PDF text."""

import re
import unicodedata
from datetime import date, datetime
from zoneinfo import ZoneInfo


HEADINGS = {
    "experience": r"(?:(?:professional|work|working|relevant|employment|technical|industry|research)\s*)?experience|профессиональный\s+опыт|релевантный\s+опыт(?:\s+и\s+лидерские\s+качества)?|employment(?:\s*history)?|work\s*history|professional\s+history|internships?|стажировки?|опыт(?:\s*(?:работы|профессиональной деятельности))?|еңбек\s*тәжірибесі|жұмыс\s*тәжірибесі",
    "education": r"(?:academy\s*(?:and|&)\s*)?education(?:\s*(?:and|&)\s*certificat(?:es|ions))?|academic\s*background|высшее\s+образование|образование|білім",
    "skills": r"(?:(?:technical|core|programming)\s*)?skills(?:/knowledge)?|hard\s+skills|soft\s+skills|top\s+skills|competencies|technologies|tech\s*stack|(?:(?:технические|ключевые)\s*)?навыки|дағдылар",
    "projects": r"project\s+experience|websites?\s+and\s+projects|(?:my\s+)?pet\s+projects|experience\s*(?:&|and)\s*projects|(?:technical\s+)?cases|case\s+studies|(?:(?:selected|personal|academic|technical|relevant)\s*)?projects?(?:\s*(?:&|and)\s*experiences?)?|(?:пет[ -]|личные\s*|учебные\s*)?проекты|жобалар",
    "summary": r"(?:(?:professional|career) )?summary|profile|objective|обо мне|профиль",
    "other": r"certifications|languages|contacts?(?:\s+details)?|знание\s+языков|контакт[ыи]|ссылки|(?:(?:honors?|leadership|publications)\s*(?:&|and)\s*)?awards|leadership|(?:(?:leadership\s*(?:&|and)\s*|extracurricular\s*))?activities|(?:ml\s*)?competitions(?:\s*awards)?|volunteering|publications|interests|references|community\s*service|(?:additional|professional)\s*training|сертификаты|языки|тілдер",
}
HEADING = re.compile("|".join(f"(?P<{key}>{pattern})" for key, pattern in HEADINGS.items()), re.I)
BULLET = re.compile(r"^\s*(?:[•●▪◦‣∙·*∗]|[-–—](?=\s|[A-Za-zА-Яа-я])|\d{1,2}[.)]\s+)\s*")
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

NUMBER = r"(?:\d{1,3}(?:[ ,\u202f]\d{3})+|\d+)(?:\.\d+)?"
QUANTITY = rf"(?<![\w-])(?:[~≈]\s*)?{NUMBER}(?:\s*[–—−-]\s*{NUMBER})?\+?"
UNITS = (
    r"%|x\b|ms\b|GB\b|TB\b|hours?\b|minutes?\b|seconds?\b|days?\b|weeks?\b|months?\b|"
    r"users?\b|clients?\b|customers?\b|clinics?\b|hospitals?\b|requests?\b|(?:boxing\s+)?(?:match\s+)?records?\b|rows?\b|reports?\b|"
    r"projects?\b|tickets?\b|people\b|members?\b|teams?\b|(?:dbt\s+)?tests?\b|machines?\b|"
    r"(?:idempotent\s+)?(?:stored\s+)?procedures?\b|services?\b|pipelines?\b|models?\b|"
    r"million\b|thousand\b|минут\w*\b|час\w*\b|запис\w*\b|пользовател\w*\b|"
    r"запрос\w*\b|тест\w*\b|минут\b|сағат\b|жазба\b"
)
METRIC = re.compile(rf"(?:[$€£₸]\s*{NUMBER}|{QUANTITY}\s*(?:{UNITS}))", re.I)
OUTCOME = re.compile(
    r"\b(?:reduc\w*|decreas\w*|increas\w*|sav\w*|boost\w*|improv\w*|halv\w*|cuts?|cutting|"
    r"accuracy|precision|recall|throughput|latency|uptime|revenue growth|adopted by|integrated by|"
    r"сократ\w*|сниз\w*|увелич\w*|улучш\w*|экономи\w*|қысқарт\w*|арттыр\w*)\b", re.I,
)

MONTHS = (
    "jan january янв январь января қаңтар", "feb february фев февраль февраля ақпан",
    "mar march мар март марта наурыз", "apr april апр апрель апреля сәуір",
    "may май мая мамыр", "jun june июн июнь июня маусым",
    "jul july июл июль июля шілде", "aug august авг август августа тамыз",
    "sep sept september сен сент сентябрь сентября қыркүйек",
    "oct october окт октябрь октября қазан", "nov november ноя ноябрь ноября қараша",
    "dec december дек декабрь декабря желтоқсан",
)
MONTH_NUMBER = {word: index for index, words in enumerate(MONTHS, 1) for word in words.split()}
MONTH_PATTERN = "|".join(sorted(MONTH_NUMBER, key=len, reverse=True))
YEAR = r"(?:19[5-9]\d|20\d{2})"
DATE_TOKEN = rf"(?:(?:0?[1-9]|1[0-2])[/.-]{YEAR}|{YEAR}[-/.](?:0?[1-9]|1[0-2])|(?:{MONTH_PATTERN})\.?,?\s+{YEAR}|{YEAR})"
ONGOING = r"present(?: days?)?|current|по сей день|по настоящий момент|(?:по\s+)?настоящ(?:ее\s+время|ее|\.?\s+время)|наст\.\s*время|н\.?\s*вр\.?|(?:till|until)\s+now|now|today|по\s+н\.\s*в\.|н\.?\s*в\.?|сейчас|қазіргі уақыт|қазір"
DATE_DASH = "[-‐‑–—−]"
DATE_RANGE = re.compile(rf"(?<!\w)({DATE_TOKEN})(?:\s*{DATE_DASH}\s*|\s+(?:/|to|through|по)\s+)({DATE_TOKEN}|{ONGOING})(?![\w/])", re.I)
DATE_START_AT_END = re.compile(rf"(?<!\w){DATE_TOKEN}$", re.I)
DATE_LINE_BREAK = re.compile(rf"(?:{DATE_TOKEN}\s*(?:{DATE_DASH}|\b(?:to|through|по)))$|^(?:{DATE_TOKEN})$", re.I)
DATE_CONTINUATION = re.compile(rf"^(?:{DATE_DASH}\s*|(?:to|through|по)\s+)?(?:{DATE_TOKEN}|{ONGOING})\b", re.I)
PARTIAL_END_DATE = re.compile(rf"{DATE_DASH}\s+(?:по|{MONTH_PATTERN})\.?$", re.I)
WRAPPED_ORGANIZATION = re.compile(
    r"\b(?:depart(?:ment|ament)|school|faculty|institute)\s+of\s+[\w -]*(?:information|computer)$", re.I,
)


def section(line):
    heading = re.sub(r"^[#*]+\s*|[ _━─═]{3,}$", "", line.strip()).rstrip(":").strip()
    heading = re.sub(r"\s+\d{1,2}$", "", heading).rstrip(":").strip()
    compact = re.sub(r"[\s,:]+", "", heading).casefold()
    if compact in {"повышениеквалификациикурсы", "повышениеквалификации", "курсы", "курсыисертификаты"}:
        return "other"
    heading = re.sub(r"\s*\([^()]*\bexperience\b[^()]*\)$", "", heading, flags=re.I)
    heading = re.sub(r"\s*(?:[—–-]\s*|\(\s*)?~?\s*\d+(?:[.,]\d+)?\s+"
                     r"(?:years?|months?|год\w*|лет|месяц\w*|жыл\w*|ай\w*)\b.*$", "", heading, flags=re.I)
    # Some PDF fonts export tracking as literal spaces between heading letters.
    if re.search(r"(?<!\w)[^\W\d_](?:\s+[^\W\d_]){3}(?!\w)", heading):
        compact_match = HEADING.fullmatch(re.sub(r"\s+", "", heading))
        if compact_match:
            return compact_match.lastgroup
    heading = re.sub(r"\s*\([^()]*\bexperience\b[^()]*\)$", "", heading, flags=re.I)
    if re.fullmatch(r"(?:my )?projects portfolio(?: on [^:]+)?", heading, re.I):
        return "projects"
    match = HEADING.fullmatch(heading)
    return match.lastgroup if match else None


def normalized_lines(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.translate({ord("\u00ad"): None, ord("\u200b"): None, ord("\ufeff"): None})
    lines = []
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line:
            continue
        if lines and line.casefold() in {"science", "sciences", "technology", "technologies"}:
            prior = DATE_RANGE.sub("", lines[-1]).strip()
            if WRAPPED_ORGANIZATION.search(prior):
                lines[-1] += f" {line}"
                continue
        line = re.sub(r"\b(?<=\w)\s+[‐‑]\s+(?=\w)", " - ", line)
        if lines and re.fullmatch(DATE_DASH, line) and DATE_START_AT_END.search(lines[-1]):
            lines[-1] += f" {line}"
            continue
        if lines and DATE_CONTINUATION.match(line):
            previous = lines[-1]
            bridge = previous.rsplit("|", 1)[-1].strip()
            combined = f"{previous} {line}"
            if (not DATE_RANGE.search(previous) and DATE_RANGE.search(combined)
                    and (DATE_LINE_BREAK.search(bridge) or PARTIAL_END_DATE.search(bridge)
                         or re.match(DATE_DASH, line))):
                lines[-1] = combined
                continue
        lines.append(line)
    return lines


def today_almaty():
    return datetime.now(ZoneInfo("Asia/Almaty")).date()


def resume_as_of(text, fallback=None):
    """Use a dated version of a CV to interpret ongoing work."""
    recorded = []
    markers = r"(?:резюме обновлено|résumé updated|resume updated|cv updated|last updated)"
    for day, month, year in re.findall(
            rf"{markers}\s*[:–-]?\s*(\d{{1,2}})[ ./-]+({MONTH_PATTERN}|0?[1-9]|1[0-2])[ ./-]+({YEAR})",
            text, re.I):
        try:
            m = int(month) if month.isdigit() else MONTH_NUMBER[month.casefold()]
            recorded.append(date(int(year), m, int(day)))
        except ValueError:
            continue
    today = today_almaty()
    cutoff = max((d for d in recorded if d <= today), default=None)
    return cutoff or (fallback if fallback and fallback <= today else None)


def month_index(token, missing_month):
    named = re.fullmatch(rf"({MONTH_PATTERN})\.?,?\s+({YEAR})", token, re.I)
    if named:
        return int(named[2]) * 12 + MONTH_NUMBER[named[1].casefold()] - 1
    fields = re.split(r"[/.-]", token)
    if len(fields) == 1:
        return int(fields[0]) * 12 + missing_month - 1
    first, second = fields
    year, month = (int(first), int(second)) if len(first) == 4 else (int(second), int(first))
    return year * 12 + month - 1


def dated_periods(text, as_of=None):
    """Return closed calendar month intervals and whether they have month-level dates."""
    as_of = as_of or today_almaty()
    current = as_of.year * 12 + as_of.month - 1
    intervals = []
    for left, right in DATE_RANGE.findall(text):
        ongoing = bool(re.fullmatch(ONGOING, right, re.I))
        precise = not left.isdigit() or not right.isdigit() and not ongoing
        start = month_index(left, 1)
        end = current if ongoing else min(current, month_index(right, 12))
        if 0 <= end - start <= 600:
            intervals.append((start, end, precise))
    return intervals


def merged_months(intervals):
    total = 0
    last = -1
    for start, end, _ in sorted(intervals):
        total += max(0, end - max(start, last + 1) + 1)
        last = max(end, last)
    return total


def work_duration(lines, as_of=None):
    in_work = False
    has_work_heading = any(section(line) == "experience" for line in lines)
    in_header = True
    periods = []
    for index, line in enumerate(lines):
        key = section(line)
        if key:
            in_work = key == "experience"
            in_header = False
        elif in_work and not BULLET.match(line):
            nearby = " ".join(lines[max(index - 2, 0):index + 2])
            if not re.search(r"\b(?:pet[ -]project|personal project|side project|пет[ -]проект|личный проект|учебный проект)\b", nearby, re.I):
                periods.extend(dated_periods(line, as_of))
        elif not has_work_heading and in_header and "|" in line and not BULLET.match(line):
            # A company/title/date row can survive even when a decorative heading is lost.
            periods.extend(dated_periods(line, as_of))
    return merged_months(periods), any(not precise for _, _, precise in periods)


def accomplishment_lines(lines, action):
    """Reassemble physical lines into work and project bullets before scoring."""
    structured = any(section(line) in {"experience", "projects"} for line in lines)
    current = []
    explicit = False
    active = not structured
    items = []
    for line in lines:
        key = section(line)
        marker = BULLET.match(line)
        if key:
            if current:
                items.append(" ".join(current))
            current = []
            active = key in {"experience", "projects"} if structured else key not in {"skills", "education", "other"}
            continue
        if not active:
            continue
        clean = BULLET.sub("", line)
        if not marker and (" | " in line or DATE_RANGE.search(line)) and not action.match(line):
            if current:
                items.append(" ".join(current))
            current = []
            continue
        if marker or action.match(clean) and (not current or not explicit or current[-1].endswith((".", ";"))):
            if current:
                items.append(" ".join(current))
            current = [clean]
            explicit = bool(marker)
        elif current:
            current.append(clean)
    if current:
        items.append(" ".join(current))
    return tuple(item for item in items if len(WORD.findall(item)) >= 4 or
                 (action.match(item) and METRIC.search(item)))


DEGREE = re.compile(r'\b(?:b\.?\s?sc\.?|m\.?\s?sc\.?|bachelor|master|degree|бакалавр|магистр|бакалавриат|магистратура)\b', re.I)
STUDENT = re.compile(r'\b(?:student|undergraduate|студент\w*|білім алушы)\b', re.I)
NEW_GRAD = re.compile(r'\b(?:new grad(?:uate)?|recent graduate|fresh graduate|выпускник\w*|түлек)\b', re.I)


def student_stage(lines, months, grade, as_of=None):
    if months >= 12 or grade in {'middle', 'senior', 'lead'}:
        return None
    header = []
    education = False
    as_of = as_of or today_almaty()
    current = as_of.year * 12 + as_of.month - 1
    for index, line in enumerate(lines):
        key = section(line)
        if key:
            education = key == 'education'
        elif education and DEGREE.search(line):
            dates = DATE_RANGE.findall(line)
            if not dates and index + 1 < len(lines):
                dates = DATE_RANGE.findall(lines[index + 1])
            for start, end in dates:
                start_month = month_index(start, 1)
                if start_month > current:
                    continue
                if re.fullmatch(ONGOING, end, re.I):
                    return 'Student'
                end_month = month_index(end, 12)
                if end_month > current:
                    return 'Student'
                if 0 <= current - end_month < 12:
                    return 'New grad'
        elif index < 8 and not education:
            header.append(line)
    intro = ' '.join(header)
    if NEW_GRAD.search(intro):
        return 'New grad'
    return 'Student' if STUDENT.search(intro) else None


# Card scoring also accepts task descriptions that are not written as formal bullets.
CARD_MARKER = re.compile(r"^(?:[+➢➤►✓✔■○◆❖●▪◉]|[\uf000-\uf0ff])\s*(?=\S)|^[+−]\s+")
CARD_SECTION = {
    "workingexperience": "experience", "industryexperience": "experience", "professionalbackground": "experience", "workexperiences": "experience",
    "expirience": "experience", "employmentexperience": "experience",
    "опытработы": "experience", "еңбектәжірибесі": "experience", "образование": "education",
    "project": "projects", "проект": "projects", "жоба": "projects",
    "projectwork": "projects", "keyprojects": "projects", "projectexperience": "projects", "portfolio": "projects",
    "personalprojects": "projects", "selectedprojects": "projects",
    "technologies/languages": "skills", "pl and tech stack": "skills",
}
CARD_RUSSIAN_HEADINGS = {
    "experience": re.compile(r"(?:(?:практический|проектный|рабочий)\s+опыт)(?:\s+работы)?"),
    "projects": re.compile(
        r"(?:(?:практический|профессиональный|проектный|прикладной)\s+)?"
        r"опыт(?:\s+работы)?\s+(?:и|&)\s+проекты"
        r"|(?:(?:инженерные|учебные|личные|практические)\s+(?:и\s+)?){1,2}проекты"
    ),
    "skills": re.compile(r"(?:ключевые\s+)?навыки\s+(?:и|&)\s+компетенции"),
    "education": re.compile(
        r"(?:высшее\s+)?образование\s+(?:и|&)\s+(?:(?:экспертный\s+)?опыт|сертификаты)"
    ),
}
TASK_ADVERB = re.compile(r"^(?:успешно|самостоятельно|полностью)\s+", re.I)
TASK_LEAD = re.compile(
    r"^(?:started working|working as|taught\b|participated\b|collected\b|development and support\b|as (?:part of|a first)\b|i (?:used|worked|built|developed|created|designed|implemented)\b|"
    r"(?:participation|implementation|development|creation|optimization|automation|configuration|"
    r"integration|administration|analysis|monitoring|preparation|migration|maintenance) (?:of|in|with)\b|"
    r"(?:data mining|cross-platform testing|functional testing|contractor management|"
    r"code quality control|graphics processing|communication with|report generation|functional and integration tests|work with|working with|post content|hands-on experience with)\b|"
    r"(?:[сc]оздание|проектировани[ея]|разработка|формирование|рефакторинг|поиск и|"
    r"реализация|настройка|оптимизация|автоматизация|администрирование|анализ|приемка|приёмка|выстроил[аи]?|разрабатыва\w*|"
    r"выявление|ведение|сопровождение|участие|работал[аи]?|работа (?:над|с)|тестирование|подготовка|по итогам работы)\b)",
    re.I,
)
TASK_INTRO = re.compile(
    r"^(?:my responsibilities include|responsibilities|tasks|main tasks|duties|"
    r"реализованные задачи|обязанности|задачи|(?:мои|основные) обязанности|(?:в мои|в его) задачи входило)\s*:$",
    re.I,
)
CONTEXT_ONLY = re.compile(
    r"^(?:(?:my |tech |technology |big data )?stack|(?:hard |soft |technical )?skills|"
    r"(?:my |мои )?(?:hard skills|soft skills)|стек|технологии|навыки|linkedin|github)\s*[:–-]",
    re.I,
)
INLINE_TASK = re.compile(r"^[^:]{2,45}:\s+")
PROJECT_TASK_PREFIX = re.compile(r'^проект\s+["«][^"»]+["»]\s*[.:–-]\s*', re.I)
CARD_OUTCOME = re.compile(
    OUTCOME.pattern + r"|\b(?:achiev\w*|ускор\w*|добил\w*|достиг\w*|точность|полнот[аыу]|"
    r"конверси\w*|вырос\w*|ощутимая экономия|completed? in|automated calculation|үнемде\w*|жақсарт\w*|дәлдік)\b", re.I,
)
TIME_METRIC = r"(?:ms|s|sec(?:onds?)?|mins?|minutes?|hrs?|hours?|мс|сек(?:унд\w*)?|мин(?:ут\w*)?|час\w*)\b"
CARD_TRANSITION = re.compile(
    rf"(?P<start>{NUMBER})(?:\s*(?P<unit>%|{TIME_METRIC}))?\s*(?:→|➝|\bto\b|\bдо\b)\s*"
    rf"(?P<end>{NUMBER})\s*(?P<end_unit>%|{TIME_METRIC})", re.I,
)
CARD_SCOPE = re.compile(
    rf"{QUANTITY}\s*(?:бизнес[- ]клиент\w*|клиент\w*|пользовател\w*|"
    r"аудио[- ]сэмпл\w*|скачивани\w*|engineers?\b|assistants?\b|websites?\b|branches?\b|"
    r"classes\b|класс(?:а|ов)\b|(?:млн|млрд)\.?\s*(?:руб|тенге|₸)|(?:K|M|B)\+?\s+(?:items|rows|downloads|samples)\b)", re.I,
)
CARD_FOOTER = re.compile(r"\b(?:résumé updated|resume updated|резюме обновлено)\b", re.I)
RESULT_LABEL = re.compile(r"^(?:achievements?|(?:key |project )?results?|достижения|результат(?:ы)?)(?:\s*\([^)]*\))?\s*:", re.I)
CARD_DURATION = re.compile(rf"{QUANTITY}\s+(?:hrs?|mins?|secs?|мс|сек|мин)\b", re.I)


def card_section(line):
    clean = re.sub(r"^[#*]+\s*|[ _━─═]{3,}$|\s*[#*_]+$", "", line).rstrip(':').strip().casefold()
    clean = re.sub(r"\s+[0-9]{1,2}$", "", clean)
    key = section(clean) or CARD_SECTION.get(clean) or CARD_SECTION.get(re.sub(r"\s+", "", clean))
    if key:
        return key
    return next((key for key, pattern in CARD_RUSSIAN_HEADINGS.items() if pattern.fullmatch(clean)), None)


def card_action(line, action):
    line = TASK_ADVERB.sub("", line)
    match = PROJECT_TASK_PREFIX.match(line) or INLINE_TASK.match(line)
    return bool(action.match(line) or TASK_LEAD.match(line) or RESULT_LABEL.match(line)
                or re.match(r"^(?:project description|key responsibilities)\s*:", line, re.I) or
                match and (action.match(line[match.end():]) or TASK_LEAD.match(line[match.end():])))


def card_metrics(item):
    values = tuple(match[0] for match in sorted(
        (*METRIC.finditer(item), *CARD_DURATION.finditer(item), *CARD_SCOPE.finditer(item)), key=lambda match: match.start()))
    outcome = bool(CARD_OUTCOME.search(item))
    transition = CARD_TRANSITION.search(item) if outcome else None
    if transition:
        left, unit, right, next_unit = transition.group('start', 'unit', 'end', 'end_unit')
        left_unit = unit or next_unit
        left_gap = '' if left_unit == '%' else ' '
        right_gap = '' if next_unit == '%' else ' '
        return values, outcome, f'{left}{left_gap}{left_unit} → {right}{right_gap}{next_unit}'
    return values, bool(values) and outcome, ''


def card_accomplishments(lines, action):
    """Read work and project descriptions while excluding headings, titles and skills."""
    active = False
    current = []
    items = []
    structured = any(card_section(line) in {'experience', 'projects'} for line in lines)
    explicit = False
    task_list = False

    def flush():
        if current:
            item = " ".join(current)
            words = len(WORD.findall(item))
            if words >= 4 or (words >= 2 and card_action(item, action)):
                items.append(item)
        current.clear()

    for index, line in enumerate(lines):
        if CARD_FOOTER.search(line):
            continue
        key = card_section(line)
        if key:
            flush()
            active = key in {'experience', 'projects'} or (key == 'summary' and not structured)
            task_list = False
            continue
        dated = DATE_RANGE.search(re.sub(r"(?<=\d)\s+г\.(?=\s*[–—-])", "", line))
        if not structured and dated and not active and not any(
                card_section(previous) in {'education', 'skills', 'other'} for previous in lines[:index]):
            active = True
        if not active:
            continue
        if TASK_INTRO.fullmatch(line):
            flush()
            task_list = True
            continue
        marker = CARD_MARKER.match(line) or BULLET.match(line)
        value = line[marker.end():] if marker else line
        direct = card_action(value, action)
        if CONTEXT_ONLY.match(value) or (dated or " | " in value) and not direct:
            flush()
            task_list = False
            continue
        complete = current and current[-1].endswith(('.', ';', '!', '?'))
        start = marker or direct or task_list and INLINE_TASK.match(value)
        if task_list and current and value[:1].islower() and not marker and not INLINE_TASK.match(value):
            current.append(value)
            continue
        # An action word at the start of a wrapped clause is common in bulleted text.
        continuation = current and not complete and not marker and (
            value[:1].islower() or current[-1].endswith((',', '-', '(', ':')) or
            (explicit and not direct)
        )
        if start and not (continuation and explicit):
            flush()
            current.append(value)
            explicit = bool(marker)
        elif current and (continuation or not complete and not direct or card_metrics(value)[1]):
            current.append(value)
        elif complete:
            flush()
    flush()
    return tuple(dict.fromkeys(items))
