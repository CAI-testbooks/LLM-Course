"""Suggest local dictionary entries. Corrections require explicit confirmation."""
from functools import lru_cache
import re

from pypinyin import lazy_pinyin
from rapidfuzz.distance import Levenshtein

from .retrieval import EMERGENCY, RISK, UNSUPPORTED, kinds_for, normalize

PREFIX = re.compile(
    r"^(?:(?:请问(?:一下)?|我?想(?:问(?:一下|下)?|了解(?:一下)?)|能否介绍(?:一下)?|"
    r"麻烦介绍一下|再问一下|换成|改问|说说|关于|什么是|如何预防|怎么预防|怎样预防|"
    r"一般成人|普通成人|成年人|成人|那(?:么)?|一般)[, ]*)+"
)
SUFFIX = sorted((
    r"患者|的|会|一般|通常|平时|主要|常见|都|常|有|些|哪|什么|啥|"
    r"如何|怎样|怎么|咋|需要|做|应该|是|由|容易|可能|典型|早期|具体|最|"
    r"哪些|什么样|有何|几种|能|可以|该|得|了|给|去哪|去|要|到|看|挂|哪个|哪一|哪|该去|应|日常|"
    r"症状|表现|不适|不舒服|反应|体征|征兆|信号|预防|防范|病因|原因|引起|诱因|"
    r"传播|传染|概述|并发症|检查|检测|科室|科|呢|吗|呀|啊|怎么样|为|什么原因|出现|各|分别|发作|找|医院"
).split("|"), key=len, reverse=True)
PAIR = re.compile(r"(和|与|跟|、|以及|还有|或者|还是|分别|对比|比较|区别)")
SELECTION = re.compile(r"确认病名\s*:\s*(.{1,60})")
CANCEL = {"都不是", "以上都不是", "取消选择", "重新输入"}
SHORTCUTS = {"这", "它", "这个病", "这种病", "该病", "这个", "那个", "此病", "前者", "后者"}
FIELDS = {"症状", "预防", "传播", "病因", "检查", "并发症", "科室", "概述"}


@lru_cache(maxsize=8192)
def syllable(char):
    return lazy_pinyin(char)[0]


def sounds(term):
    return tuple(syllable(c) for c in term)


def near_pair(a, b):
    """Allow exactly one initial or nasal-final substitution, never both."""
    if a == b:
        return False
    for x, y in ((a, b), (b, a)):
        if x.endswith(("an", "en", "in")) and x + "g" == y:
            return True
        if x.startswith(("z", "c", "s")) and x[0] + "h" + x[1:] == y:
            return True
    return False


def extract(text):
    """Restrict matching to short, single-topic education questions."""
    s = normalize(text).rstrip(" .!?。")
    if len(s) > 64 or EMERGENCY.search(s) or RISK.search(s) or UNSUPPORTED.search(s):
        return None
    kinds = kinds_for(s)
    if len(kinds) != 1 or kinds[0] not in FIELDS:
        return None
    # Split at the earliest suffix whose entire remainder is a field request.
    stem = PREFIX.sub("", s).strip()
    if not stem or re.search(r"[,;:?!。/]|前者|后者|第.{1,3}种|我|你|他|她|孩子|孕妇|小孩|儿童|婴儿|哺乳期", stem):
        return None
    original = stem
    while tail := next((word for word in SUFFIX if stem.endswith(word)), None):
        stem = stem[:-len(tail)].rstrip()
    if stem == original and not re.search(r"什么是|如何预防|怎么预防|怎样预防", s):
        return None
    if len(stem) < 2 or len(stem) > 24 or stem in SHORTCUTS:
        return None
    return stem, kinds[0]


class NameResolver:
    def __init__(self, lib):
        self.lib = lib
        self.buckets = {}
        for key, disease in sorted(lib.lookup.items()):
            if 2 <= len(key) <= 25 and re.fullmatch(r"[\u3400-\u9fff]+", key):
                self.buckets.setdefault(len(key), []).append((key, disease, sounds(key), frozenset(key)))

    def rank(self, term, field, method="phonetic"):
        """Return at most three canonical names, aggregating alternative spellings."""
        if method not in ("char", "phonetic", "guarded"):
            raise ValueError("Unknown name matcher")
        length = len(term)
        chars, py = frozenset(term), sounds(term)
        best = {}
        near = {}
        for size in range(max(2, length-1), length+2):
            for key, topic, syllables, letters in self.buckets.get(size, ()):
                if (field not in self.lib.facets[topic] or not chars.intersection(letters)
                        or topic.startswith(("小儿","儿童","婴儿","新生儿","孕妇","妊娠"))):
                    continue
                dc = Levenshtein.distance(term, key, score_cutoff=2)
                if dc > 2:
                    continue
                dp = Levenshtein.distance(py, syllables, score_cutoff=2)
                width = max(size, length)
                shape = 1 - dc / width
                sound = 1 - dp / width
                if method == "guarded" and size == length == 2 and dc == dp == 1:
                    i = int(term[0] == key[0])
                    if near_pair(py[i], syllables[i]):
                        near.setdefault(topic, dict(topic=topic, matched=key, char=shape,
                                        phonetic=sound, near=True, sound_pair=[py[i], syllables[i]]))
                    continue
                if method == "char":
                    if dc > 1 or shape < 0.66:
                        continue
                    value = shape
                else:
                    # Short names have many one-character neighbours. Require
                    # identical pronunciation and a shared character for those.
                    if min(size, length) == 2 and (size != length or dp):
                        continue
                    if not (dc <= 1 and shape >= .66 or dp <= 1 and sound >= .75 and shape >= .5):
                        continue
                    value = .45 * shape + .55 * sound
                    if value < .65:
                        continue
                row = dict(topic=topic, matched=key, score=round(value, 4),
                           char=round(shape, 4), phonetic=round(sound, 4))
                if topic not in best or value > best[topic]["score"] + .00005:
                    best[topic] = row
        ranked = sorted(best.values(), key=lambda r: (-r["score"], -r["char"], r["topic"]))[:3]
        # Drop distant alternatives when one spelling is a much stronger match.
        ranked = [r for r in ranked if r["score"] >= ranked[0]["score"] - .10]
        # A homophone can be a different disease. Keep it first, but allow a
        # unique alternative in the remaining space. Both need confirmation.
        other = [row for topic,row in near.items() if topic not in best]
        if len(ranked) < 3 and len(other) == 1:
            ranked.extend(other)
        return ranked

    def suggest(self, question, method="phonetic"):
        extracted = extract(question)
        if not extracted:
            return None
        term, field = extracted
        if term in self.lib.lookup:
            return None
        if PAIR.search(term):
            parts = [x for x in re.split(r"和|与|跟|、|以及|或者|还是", term.replace("分别", "")) if x]
            if len(parts) > 1 and any(x not in self.lib.lookup for x in parts):
                return dict(term=term, field=field, candidates=[], reason="multiple")
            return None
        if not re.fullmatch(r"[\u3400-\u9fff]+", term):
            return None
        embedded = self.lib.find_topics(term)
        results = self.rank(term, field, method)
        if embedded:
            # Avoid converting a valid name with a conversational modifier into
            # a new diagnosis. Keep the shorter literal reading available.
            alternatives = [r for r in results if len(r["matched"]) >= len(term)
                            and not r.get("near") and r["score"] >= .69]
            if not alternatives:
                return None
            results = alternatives[:2]
            for topic in embedded:
                if field in self.lib.facets[topic] and not any(r["topic"] == topic for r in results):
                    results.append(dict(topic=topic, matched=topic, score=None, literal=True))
                    break
        if not results:
            return None
        return dict(term=term, field=field, candidates=results, method=method)


@lru_cache(maxsize=1)
def resolver(lib):
    return NameResolver(lib)


def previous_request(lib, history, memory, method):
    """No client-provided score, field or candidate list is trusted."""
    if not history or len(history) != len(memory) or memory[-1]:
        return None
    previous = history[-1]
    if SELECTION.fullmatch(normalize(previous)) or len(previous) > 64:
        return None
    match = resolver(lib).suggest(previous, method)
    return match if match and match["candidates"] else None
