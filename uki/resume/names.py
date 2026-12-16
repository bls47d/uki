"""Offline name conventions for choosing Üki's avatar and display name."""

import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path


NAME_DATA = Path(__file__).with_name("data")
NAME_LISTS = (NAME_DATA / "kazakh-names.txt", NAME_DATA / "kazakhstan-census-names.txt")
CYRILLIC = str.maketrans(dict(zip(
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюяәғқңөұүһі",
    ("a", "b", "v", "g", "d", "e", "yo", "zh", "z", "i", "y", "k", "l", "m", "n", "o",
     "p", "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e",
     "yu", "ya", "a", "g", "k", "n", "o", "u", "u", "h", "i"), strict=True,
)))
LATIN = str.maketrans({"ı": "i", "ŋ": "n", "ñ": "n", "ş": "sh", "ç": "ch", "j": "zh", "q": "k"})
FEMALE_FAMILY = re.compile(r"(?:ova|eva|ina|ovna|evna|ichna|kyzy|kizi)$")
MALE_FAMILY = re.compile(r"(?:ov|ev|in|ovich|evich|uly|uli)$")
# Common Russian/international names and spelling variants outside the Kazakh lexicon.
ALTERNATES = {
    "F": """Adel Adela Adele Aida Aigerim Aigul Aizhan Aliya Alyona Anastasia Anna Anara Asem
            Ayana Camila Dinara Ekaterina Elena Elina Indira Inara Irina Kamila Kamilya Karina
            Kristina Madina Marina Maria Mariia Nadezhda Natalia Nataliya Nika Olga Olesya
            Polina Sofia Sofiya Svetlana Tatiana Valeria Valeriya Viktoria Viktoriia Yana
            Yekaterina Yelena Yuliya Zhamilya Zhamilia Zhanna""",
    "M": """Abdikarim Ahmet Akhtem Aqtilek Aktilek Akim Aleksandr Alexander Aleksei Alexei Aleksey Alexey
            Amir Anatolii Anatoly Andrey Andrei Anton Anuar Anvar Anwar Artem Artyom Aset Asyl Azamat Dauren Däuren Bagzhan Bakdaulet
            Batyrzhan Daniil Daniyar Dosan Dossan
            Danil Danial Dmitrii Dmitriy Dmitry Eduard Emil Evgenii Evgeniy Evgeny Galikhan Georgii Igor
            Ilya Ivan Kabiden Kairzhan Kaiyrzhan Kalen Kayirzhan Kirill Konstantin Maksim Maxim Matvei Mikhail Nikita Nikolai Nursultan
            Oleg Orynbasar Orynbassar Pavel Petr Pyotr Roman Ruslan Sergei Sergey Stanislav
            Sultan Timur Vadim Yeraly Eraly Yerzhan Erzhan Viktor Victor Vladimir Vladislav Vyacheslav Yegor Yevgeny Yuri
            Yurii Yuriy""",
}


def exact_key(name):
    raw = name.casefold().translate(CYRILLIC).translate(LATIN)
    return "".join(c for c in unicodedata.normalize("NFKD", raw) if "a" <= c <= "z")


def variant_key(key):
    # Common vowel equivalents and alternative Russian/Kazakh romanizations.
    return key.replace("kh", "h").replace("iy", "i").replace("yi", "i").replace("y", "i")


@lru_cache(maxsize=2)
def lexicon(include_census=True):
    exact, variants = defaultdict(set), defaultdict(set)
    for source in NAME_LISTS if include_census else NAME_LISTS[:1]:
        for row in source.read_text(encoding="utf-8-sig").splitlines():
            spellings, sep, value = row.rpartition("|")
            if sep and value.strip() in {"F", "M"}:
                for spelling in spellings.split("-"):
                    key = exact_key(spelling)
                    if key:
                        exact[key].add(value.strip())
                        variants[variant_key(key)].add(value.strip())
    for gender, names in ALTERNATES.items():
        for name in names.split():
            key = exact_key(name)
            exact[key].add(gender)
            variants[variant_key(key)].add(gender)
    return exact, variants


def given_cue(name, *, include_census=True):
    key = exact_key(name)
    if len(key) < 2:
        return None
    exact, variants = lexicon(include_census)
    matches = exact.get(key) or variants.get(variant_key(key)) or set()
    return next(iter(matches)) if len(matches) == 1 else None


def family_cue(name):
    key = exact_key(name)
    if len(key) >= 5:
        if FEMALE_FAMILY.search(key):
            return "F"
        if MALE_FAMILY.search(key):
            return "M"
    return None


def join_spaced_name(parts):
    if len(parts) == 4 and all(2 <= len(part) <= 6 and part.isupper() for part in parts):
        pair = parts[0] + parts[1], parts[2] + parts[3]
        if any(given_cue(part) for part in pair) and not any(given_cue(part) for part in parts):
            return pair
    return tuple(parts)


def given_name_index(names):
    # Keep the narrower list first for name order. The census also contains
    # given names that commonly occur as unmarked surnames.
    for include_census in (False, True):
        for index, name in enumerate(names):
            if not family_cue(name) and given_cue(name, include_census=include_census):
                return index
    return next((index for index, name in enumerate(names) if not family_cue(name)), 0)


def name_avatar_cue(names):
    given = {cue for name in names if (cue := given_cue(name)) and not family_cue(name)}
    family = {cue for name in names if (cue := family_cue(name))}
    if len(family) == 1 and (not given or family.issubset(given)):
        return next(iter(family))
    if given:
        return "F" if "F" in given else "M"
    return None
