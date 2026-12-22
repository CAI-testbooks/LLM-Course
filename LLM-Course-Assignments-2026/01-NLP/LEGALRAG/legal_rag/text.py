import re
import unicodedata

CHINESE_NUMERALS = "零〇一二三四五六七八九十百千万两"
NUMBER = rf"[0-9{CHINESE_NUMERALS}]+"
ARTICLE = rf"第\s*{NUMBER}\s*条(?:\s*之\s*{NUMBER})?"
ARTICLE_RE = re.compile(ARTICLE)
SELF_TITLES = ("本法", "本条例", "本规定", "本办法", "本解释", "本细则")
CONTINUATION = re.compile(r"^\s*(?:第[^、,，和与及或至到]*[款项目])*\s*[、,，和与及或至到]+\s*$")
WORDS = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def article_number(text):
    def integer(value):
        digits = dict(zip("零一二三四五六七八九", range(10))) | {"〇": 0, "两": 2}
        if value.isdecimal():
            return int(value)
        units = {"十": 10, "百": 100, "千": 1000, "万": 10000}
        if all(char in digits for char in value):
            return int("".join(str(digits[char]) for char in value))
        total = current = 0
        for char in value:
            if char in units:
                total += (current or 1) * units[char]
                current = 0
            else:
                current = digits.get(char, 0)
        return total + current

    parts = re.findall(NUMBER, normalize(text))
    return "-".join(str(integer(part)) for part in parts)


def short_title(title):
    return title.removeprefix("中华人民共和国") or title


def title_index(aliases):
    names = {}
    for name in sorted(aliases, key=lambda title: (-len(title), title)):
        names.setdefault(name[-2:], []).append(name)
    return names


def preceding_title(before, names):
    before = before.rstrip().removesuffix("的").rstrip()
    quoted = before.endswith("》")
    stem = before[:-1].rstrip() if quoted else before
    for name in names.get(stem[-2:], ()):
        if stem.endswith("《" + name if quoted else name):
            return name, quoted
    return "", quoted


def grams(text):
    for word in WORDS.findall(normalize(text)):
        if word.isascii():
            yield word
        else:
            for size in (2, 3):
                yield from (word[start:start + size] for start in range(len(word) - size + 1))
