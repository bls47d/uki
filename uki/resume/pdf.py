"""Extract résumé text from PDFs, with OCR and layout recovery."""
import os
import re
import subprocess
from collections import Counter
from contextlib import suppress
from statistics import median
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from uki.market.salary import PDF_ROLE_BOUNDARY, ROLE_PATTERNS, candidates
from uki.resume.evidence import (
    DATE_RANGE, DATE_TOKEN, ONGOING, card_accomplishments, card_section, month_index, normalized_lines,
    section, work_duration,
)
from uki.resume.names import join_spaced_name

MAX_PAGES = 5
WORD = re.compile(r'[^\W\d_]+', re.UNICODE)
CONTACT = re.compile(r'https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+?\d[ ()-]*){8,}', re.I)
ACTION = re.compile(
    r"^(?:(?:built|builds?|design(?:s|ed)?|led|develop(?:s|ed)?|improv(?:es?|ed)|"
    r"reduc(?:es?|ed)|increas(?:es?|ed)|automat(?:es?|ed)|manag(?:es?|ed)|deliver(?:s|ed)?|"
    r"launch(?:es|ed)?|creat(?:es?|ed)|implement(?:s|ed)?|analy[sz](?:es?|ed)|train(?:s|ed)?|"
    r"optimi[sz](?:es?|ed)|ship(?:s|ped)?|support(?:s|ed)?|coordinat(?:es?|ed)|wrote|"
    r"process(?:es|ed)?|deploy(?:s|ed)?|owned|achiev(?:es?|ed)|conduct(?:s|ed)?|cut(?:s)?|"
    r"boost(?:s|ed)?|grew|sav(?:es?|ed)|maintain(?:s|ed)?|migrat(?:es?|ed)|establish(?:es|ed)?|"
    r"prepar(?:es?|ed)|monitor(?:s|ed)?|resolv(?:es?|ed)|test(?:s|ed)?|produc(?:es?|ed)|"
    r"check(?:s|ed)?|refactor(?:s|ed)?|debug(?:s|ged)?|configur(?:es?|ed)|validat(?:es?|ed)|"
    r"integrat(?:es?|ed)|introduc(?:es?|ed)|replac(?:es?|ed)|histori[sz](?:es?|ed)|worked|"
    r"спроектир\w*|проектировал\w*|реализова\w*|протестир\w*|исправил\w*|"
    r"разработ\w*|внедр\w*|сократ\w*|созда\w*|анализир\w*|увелич\w*|настро\w*|"
    r"жасады|әзірледі|енгізді|қысқартты))\b", re.I,
)


class UnreadablePDF(Exception):
    pass


def restore_columns(layout):
    rows = layout.splitlines()
    for index, row in enumerate(rows):
        for gap in re.finditer(r' {6,}', row):
            left, right = section(row[:gap.start()]), section(row[gap.end():])
            if left and right and 'experience' in {left, right}:
                split = gap.end()
                first, second = [], []
                for line in rows[index:]:
                    if len(line) > split and line[split-2:split].isspace():
                        first.append(line[:split].rstrip())
                        second.append(line[split:].strip())
                    else:
                        first.append(line.rstrip())
                return '\n'.join([*rows[:index], *first, *second])
    return ''


def card_columns(layout):
    """Read independently aligned work and sidebar columns from fixed-width PDF text."""
    rows = [row.rstrip() for row in layout.splitlines() if row.strip()]
    starts = Counter(match.end() for row in rows for match in re.finditer(r" {6,}", row)
                     if match.start() > 0 and len(row[match.end():]) >= 8)
    starts.update(len(row) - len(row.lstrip()) for row in rows
                  if len(row) - len(row.lstrip()) >= 22 and card_section(row.strip()))
    for start, _ in starts.most_common(6):
        if not 22 <= start <= 90:
            continue
        left, right = [], []
        paired = 0
        for row in rows:
            if len(row) <= start:
                left.append(row.strip())
            elif row[:start].isspace():
                right.append(row[start:].strip())
            elif row[start-3:start].isspace() and not row[start].isspace():
                left.append(row[:start].strip())
                right.append(row[start:].strip())
                paired += len(row[start:]) >= 10
            elif len(row) >= start + 18 and any(not ch.isspace() for ch in row[start-3:start+1]):
                break
            else:
                left.append(row.strip())
        else:
            left_sections = {card_section(row) for row in left}
            right_sections = {card_section(row) for row in right}
            work = {'experience', 'projects'}
            sidebar = {'education', 'summary', 'skills', 'other'}
            if paired >= 4 and ((left_sections & work and right_sections & sidebar)
                                or (right_sections & work and left_sections & sidebar)):
                return '\n'.join(left + right)
    return ''


def work_card_text(path, index, text):
    lines = normalized_lines(text)
    source_items = card_accomplishments(lines, ACTION)
    work_headings = [line for line in lines if card_section(line) in {'experience', 'projects'}]
    tracked_heading = any(re.search(r"(?<!\w)[^\W\d_]\s+[^\W\d_]\s+[^\W\d_](?!\w)", line)
                          for line in work_headings)
    if not work_headings or (len(source_items) >= 3 and not tracked_heading):
        return text
    for modes in (['-layout'], []):
        try:
            result = subprocess.run(
                ['pdftotext', '-f', str(index), '-l', str(index), *modes, str(path), '-'],
                timeout=4, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        alternative = result.stdout.decode('utf-8', 'replace')[:40_000]
        alternative = card_columns(alternative) if modes else alternative
        if alternative and len(card_accomplishments(normalized_lines(alternative), ACTION)) >= len(source_items) + 2:
            return alternative
    return text


def filled_sections(lines):
    return sum(section(left) is not None and section(right) is None for left, right in zip(lines, lines[1:]))


def dated_work_count(lines, *, attached=False):
    count = 0
    in_work = False
    for line in lines:
        if heading := section(line):
            in_work = heading == 'experience'
        elif in_work and DATE_RANGE.search(line):
            label = DATE_RANGE.sub('', line).strip().casefold()
            if not attached or (label != 'from' and WORD.search(label)):
                count += 1
    return count


def stacked_work_dates(layout):
    """Recover aligned end/start dates written above one another beside a role."""
    entry = re.compile(rf"^(\s*)({DATE_TOKEN}|{ONGOING})( {{2,}})(\S.*)$", re.I)
    rows = layout.splitlines()
    work = False
    pending = None
    pairs = []
    for index, line in enumerate(rows):
        if heading := section(line):
            work = heading == 'experience'
        if not work or not line.strip():
            pending = None
            continue
        match = entry.match(line)
        if not match:
            if pending and (index - pending[0] > 1 or not line[:pending[2]].isspace()):
                pending = None
            continue
        token, column = match[2], match.start(4)
        ongoing = bool(re.fullmatch(ONGOING, token, re.I))
        if pending and index - pending[0] <= 2 and abs(column - pending[2]) <= 2 and not ongoing:
            end = pending[1]
            if re.fullmatch(ONGOING, end, re.I) or month_index(end, 12) >= month_index(token, 1):
                pairs.append((pending[0], index, f"{token} - {end}"))
                pending = None
                continue
        pending = index, token, column
    if len(pairs) < 2:
        return ''
    for first, last, dates in pairs:
        rows[first] = f"{entry.match(rows[first])[4]} | {dates}"
        rows[last] = entry.match(rows[last])[4]
    return '\n'.join(rows)


def layout_quality(text):
    lines = normalized_lines(text)
    months, _ = work_duration(lines)
    roles = candidates(text)
    heading = next((index for index, line in enumerate(lines) if section(line) == 'experience'), None)
    return (4 * max((role.evidence for role in roles), default=0)
            + 3 * min(2, len([role for role in roles if role.grade not in {None, 'student'}]))
            + 3 * bool(months) + 2 * bool(header_name(lines)) + filled_sections(lines)
            + bool(heading is not None and heading < max(len(lines) - 5, 1)))


def visual_header_name(path):
    try:
        result = subprocess.run(
            ['pdftotext', '-f', '1', '-l', '1', '-bbox-layout', str(path), '-'],
            timeout=4, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        if len(result.stdout) > 300_000:
            return None
        page = ElementTree.fromstring(result.stdout).find('.//{*}page')
        height = float(page.attrib['height'])
        rows = [(float(line.attrib['xMin']), float(line.attrib['yMin']),
                 float(line.attrib['yMax']) - float(line.attrib['yMin']),
                 ' '.join(word.text or '' for word in line))
                for line in page.iterfind('.//{*}line')]
    except (OSError, subprocess.SubprocessError, ElementTree.ParseError, AttributeError, KeyError, ValueError):
        return None
    if not rows:
        return None
    typical = median(row[2] for row in rows)
    prominent = [row for row in rows if row[1] < height * .43 and row[2] >= typical * 1.45]
    for x, y, size, line in sorted(prominent, key=lambda row: (-row[2], row[1])):
        if name := header_name([line]):
            return name
        if WORD.fullmatch(line):
            for x2, y2, size2, next_line in prominent:
                if abs(x - x2) < size and 0 < y2 - y <= size * 1.8 and .8 < size2 / size < 1.25:
                    if WORD.fullmatch(next_line) and (name := header_name([f'{line} {next_line}'])):
                        return name
    return None


def clean_ocr_text(text):
    text = re.sub(r"(?m)^\s*\S{1,2}\s+(?=(?:EDUCATION|EXPERIENCE|SKILLS|PROJECTS|CONTACT)\s*$)", "", text)
    # Tesseract can render small bullets as Latin/Cyrillic e and a capital I as a pipe.
    text = re.sub(r"(?m)^\s*[eе]\s+(?=[A-Z]|\|\s)", "• ", text)
    return re.sub(r"(?m)^(•\s*)?\|\s+(?=(?:have|had|am|was|built|developed)\b)",
                  lambda match: (match[1] or "") + "I ", text)


class ResumeText(str):
    """The extracted CV text and its optional PDF creation date."""


def read_pdf(path):
    with path.open('rb') as stream:
        if stream.read(5) != b'%PDF-':
            raise UnreadablePDF
    reader = PdfReader(path)
    if reader.is_encrypted and not reader.decrypt(''):
        raise UnreadablePDF
    if not 1 <= len(reader.pages) <= MAX_PAGES:
        raise UnreadablePDF
    parts, card_parts = [], []
    used_ocr = False
    for index, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or '')[:20_000]
        word_count = len(WORD.findall(text))
        if word_count < 25:
            try:
                with TemporaryDirectory(prefix='uki-ocr-') as temp:
                    prefix = os.path.join(temp, 'scan')
                    subprocess.run(
                        ['pdftoppm', '-f', str(index), '-l', str(index), '-singlefile',
                         '-scale-to', '1800', '-png', str(path), prefix],
                        timeout=6, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    result = subprocess.run(
                        ['tesseract', prefix + '.png', 'stdout', '-l', 'eng+rus+kaz'],
                        timeout=7, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                        env={**os.environ, 'OMP_THREAD_LIMIT': '1'},
                    )
                ocr_text = clean_ocr_text(result.stdout.decode('utf-8', 'replace')[:20_000])
                if len(WORD.findall(ocr_text)) > word_count:
                    text = ocr_text
                    used_ocr = True
            except (OSError, subprocess.SubprocessError):
                pass
        else:
            lines = normalized_lines(text)
            headings = sum(section(line) is not None for line in lines)
            work_months, _ = work_duration(lines)
            work_dates = dated_work_count(lines)
            intact_dates = min(2, dated_work_count(lines, attached=True))
            possible_dates = sum(bool(DATE_RANGE.search(line)) for line in lines)
            roles = candidates(text)
            weak_layout = (not header_name(lines) or not work_months
                           or not any(role.grade not in (None, 'student') for role in roles)
                           or filled_sections(lines) <= headings - 2
                           or work_dates == 1
                           or work_dates == 0 and possible_dates >= 3)
            if weak_layout:
                original_name = header_name(lines)
                fallback_name = None
                with suppress(PdfReadError):
                    pypdf_layout = (page.extract_text(extraction_mode='layout') or '')[:20_000]
                    alternative = restore_columns(pypdf_layout)
                    if (alternative and dated_work_count(normalized_lines(alternative), attached=True) >= intact_dates
                            and work_duration(normalized_lines(alternative))[0] > work_months):
                        text = alternative
                for mode in ([], ['-layout']):
                    try:
                        alternative = subprocess.run(
                            ['pdftotext', '-f', str(index), '-l', str(index), *mode, str(path), '-'],
                            timeout=4, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                        ).stdout.decode('utf-8', 'replace')[:20_000]
                    except (OSError, subprocess.SubprocessError):
                        continue
                    if index == 1 and not original_name and not fallback_name:
                        fallback_name = header_name(normalized_lines(alternative))
                    if len(WORD.findall(alternative)) >= word_count * .75:
                        variants = [alternative]
                        if mode and (columns := restore_columns(alternative)):
                            variants.append(columns)
                        if mode and work_dates < 2:
                            variants.extend(columns for split in (card_columns, stacked_work_dates)
                                            if (columns := split(alternative)))
                        variants = [value for value in variants
                                    if dated_work_count(normalized_lines(value), attached=True) >= intact_dates]
                        if not variants:
                            continue
                        best = max(variants, key=lambda value: dated_work_count(normalized_lines(value)))
                        if work_dates < 2 and (
                            dated_work_count(normalized_lines(best)) >= dated_work_count(normalized_lines(text)) + 2
                        ):
                            text = best
                        else:
                            text = max([text, *variants], key=layout_quality)
                if index == 1 and fallback_name and not header_name(normalized_lines(text)):
                    text = ' '.join(fallback_name) + '\n' + text
        if index == 1 and not header_name(normalized_lines(text)):
            if name := visual_header_name(path):
                text = ' '.join(name) + '\n' + text
        parts.append(text)
        card_parts.append(work_card_text(path, index, text) if word_count >= 25 else text)
    combined = '\n'.join(parts)
    if len(WORD.findall(combined)) < 25:
        raise UnreadablePDF
    document = ResumeText(combined)
    document.used_ocr = used_ocr
    if card_parts != parts:
        document.card_text = "\n".join(card_parts)
    with suppress(AttributeError, TypeError, ValueError, OverflowError, PdfReadError):
        document.created = reader.metadata.creation_date.date()
    return document


def header_name(lines):
    for index, line in enumerate(lines[:10]):
        if section(line):
            break
        if re.search(r'\b(?:résumé|resume|curriculum|cv|rus|eng|kaz|алматы|астана|казахстан|қазақстан|almaty|astana|kazakhstan)\b',
                     line, re.I):
            continue
        if contact := CONTACT.search(line):
            line = line[:contact.start()].rstrip(' |–—·,')
        elif (index + 1 < min(len(lines), 8) and WORD.fullmatch(line)
              and WORD.fullmatch(lines[index + 1]) and not section(lines[index + 1])
              and all(word.istitle() or word.isupper() for word in (line, lines[index + 1]))):
            line += ' ' + lines[index + 1]
        line = PDF_ROLE_BOUNDARY.sub(' ', line)
        title_start = min((match.start() for pattern in ROLE_PATTERNS.values()
                           if (match := pattern.search(line))), default=len(line))
        name = re.sub(r'\s*\([^()]*\)\s*$', '', line[:title_start].strip(' |–—,_'))
        name = re.sub(r'^(?:dr|prof|mr|mrs|ms)\.?\s+', '', name, flags=re.I)
        if re.search(r"\b(?:experience|student|education|professional|personal|contact|summary|"
                     r"speculative|опыт|работа|жұмыс|образование|контакты|резюме)\b", name, re.I):
            continue
        parts = name.split()
        if (2 <= len(parts) <= 4 and len(name) < 48
                and all(re.fullmatch(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*", part) for part in parts)):
            return join_spaced_name(parts)
    return None
