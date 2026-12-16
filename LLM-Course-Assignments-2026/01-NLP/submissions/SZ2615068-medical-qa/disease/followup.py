"""Resolve ordered references only against a verified two-disease comparison."""
import re

from .retrieval import kinds_for, normalize


ORDER = re.compile(r"前者|后者|第[一二两三四五六七八九十\d]+种(?:疾病|病)?")
POSITION = {"前者": 0, "后者": 1, "第一种": 0, "第二种": 1, "第1种": 0, "第2种": 1}
COMPARISON = re.compile(r"和|与|跟|、|及|区别|比较|差异|分别|不同|对比")


def resolve_order(lib, parts, history, memory):
    """Return (queries, audit trail), or None when explicit clarification is needed.

    Use the *same* pair for every clause. One hit, a partial answer, or a
    reordered client history must not silently reassign the requested subject.
    """
    normalized = [normalize(p) for p in parts]
    if not any(ORDER.search(p) for p in normalized):
        return parts, []
    if not history or not memory or len(history) != len(memory) or len(memory[-1]) != 2:
        return None
    previous = normalize(history[-1])
    names = lib.find_topics(previous)
    if (len(names) != 2 or not COMPARISON.search(previous)
            or names != [lib.by_source.get(key) for key in memory[-1]]):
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
        pos = POSITION.get(re.sub(r"(?:疾病|病)$", "", phrase))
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
