"""Resolve ordered references only against a verified two-disease comparison."""
import re

from .retrieval import kinds_for, normalize


ORDER = re.compile(r"前者|后者|第[一二两三四五六七八九十\d]+种(?:疾病|病)?")
POSITION = {"前者": 0, "后者": 1, "第一种": 0, "第二种": 1, "第1种": 0, "第2种": 1}
COMPARISON = re.compile(r"和|与|跟|、|及|区别|比较|差异|分别|不同|对比")


def verified_pair(lib, question, ids):
    """Trust the order only when the two references confirm both names."""
    if len(ids) != 2:
        return []
    text = normalize(question)
    names = lib.find_topics(text)
    if (len(names) == 2 and names[0] != names[1] and COMPARISON.search(text)
            and names == [lib.by_source.get(key) for key in ids]):
        return names
    return []


def position(phrase):
    return POSITION.get(re.sub(r"(?:疾病|病)$", "", phrase))


# A citation-free turn can also be a refusal. Resume only a narrow, subject-free
# field question after a verified pair, never arbitrary instructions or advice.
FIELD_QUESTION = re.compile(
    r"(?:那(?:么)?|请问|再问一下)?[, ]*(?:它|这个病|这种病|该病)?(?:的)?"
    r"(?:常见|主要|一般|平时)?(?:有(?:些)?|有哪(?:些|几种)|有什么|有啥|怎么|如何|怎样|咋)?"
    r"(?:症状|表现|预防|防范|传播|传染|病因|诱因|并发症|检查|科室)(?:有哪些|是什么|呢|吗)?[?。!]*"
)


def pending_field(question):
    text = normalize(question)
    kinds = kinds_for(text)
    if len(kinds) == 1 and FIELD_QUESTION.fullmatch(text):
        return kinds[0]
    return None


def resume_field(lib, question, history, memory):
    """Consume a short clarification, without overriding a newly named field."""
    if len(history) < 2 or len(history) != len(memory) or memory[-1]:
        return None
    field = pending_field(history[-1])
    if not field:
        return None
    names = verified_pair(lib, history[-2], memory[-2])
    if not names:
        return None
    phrase = re.sub(r"^(?:我指的是|我说的是|我想问的是|我想问|指的是|说的是|就是|是)\s*", "",
                    normalize(question)).rstrip("。?!呢 ")
    if ORDER.fullmatch(phrase):
        pos = position(phrase)
        if pos is None:
            return None
    else:
        name = lib.lookup.get(phrase)
        if name not in names:
            return None
        pos = names.index(name)
    return dict(topic=names[pos], field=field, source=memory[-2][pos], phrase=phrase)


def resolve_order(lib, parts, history, memory):
    """Return (queries, audit trail), or None when explicit clarification is needed.

    Use the *same* pair for every clause. One hit, a partial answer, or a
    reordered client history must not silently reassign the requested subject.
    """
    normalized = [normalize(p) for p in parts]
    if not any(ORDER.search(p) for p in normalized):
        return parts, []
    if not history or not memory or len(history) != len(memory):
        return None
    names = verified_pair(lib, history[-1], memory[-1])
    if not names:
        return None

    resolved, trace = [], []
    for part in normalized:
        matches = list(ORDER.finditer(part))
        if not matches:
            # Do not carry the first clause's choice into an unqualified second one.
            if not lib.find_topics(part):
                return None
            resolved.append(part)
            continue
        if len(matches) != 1 or lib.find_topics(part) or not kinds_for(part):
            return None
        match = matches[0]
        phrase = match.group()
        pos = position(phrase)
        if pos is None or not re.fullmatch(r"(?:那(?:么)?|请问|再问一下|我想问|想问|[，,\s])*",
                                            part[:match.start()]):
            return None
        # A numbered symptom, medicine or test is not a numbered disease.
        if phrase.endswith("种") and not re.match(r"的|有|是|怎|如何|会|能|需要|该|应该",
                                                   part[match.end():]):
            return None
        name = names[pos]
        query = part[:match.start()] + name + part[match.end():]
        if lib.find_topics(query) != [name]:
            return None
        resolved.append(query)
        trace.append({"phrase": phrase, "topic": name, "source": memory[-1][pos]})
    return resolved, trace
