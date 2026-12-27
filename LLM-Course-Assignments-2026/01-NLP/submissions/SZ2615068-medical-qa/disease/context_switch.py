"""Handle explicit changes of subject without reusing earlier medical evidence."""
import re

from .resolve_name import FIELDS, SELECTION, previous_request
from .retrieval import kinds_for, normalize

SWITCH = re.compile(r"(?:那)?(?:换成|改问|换作|换到)(.{1,25}?)(?:呢|吗)?")
ELLIPSIS = re.compile(r"(?:那么|那|它|其|这种|该|此|这个|这|病|患者|又|还|一般|通常|平常|主要|常见|平时|日常|具体|可能|容易|大概|最|的|呢|也|会|能|有|什么|是|怎么|如何|怎样|哪些|前者|后者|第一种|第二种)+")


def new_subject(lib, requested):
    if not requested:
        return False
    stem, _ = requested
    # A conversational predicate may survive suffix removal ("它怎么传给别人").
    # Check the noun phrase before the verb, not the whole residual question.
    if kinds_for(stem):
        stem = re.split(r"如何|怎么|怎样|会不会|能否|传给|有什么|有哪些|为什么", stem, 1)[0]
    if lib.find_topics(stem) or ELLIPSIS.fullmatch(stem):
        return False
    return bool(re.fullmatch(r"[\u3400-\u9fff]{2,24}", stem))


def switched_field(lib, text, history, memory):
    """None for other intents, False if unsafe, otherwise a new subject and field."""
    match = SWITCH.fullmatch(text)
    if not match or kinds_for(text):
        return None
    topic = lib.lookup.get(match[1])
    if not topic or not history or len(memory) != len(history) or len(memory[-1]) != 1:
        return False
    source = memory[-1][0]
    old = lib.by_source.get(source)
    field = source.partition("/")[2]
    if not old or field not in FIELDS or field not in lib.facets[topic]:
        return False
    prev = normalize(history[-1]).rstrip("。?! ")
    choice = SELECTION.fullmatch(prev)
    if choice:
        pending = previous_request(lib, history[:-1], memory[:-1], "guarded")
        if (not pending or pending["field"] != field or lib.lookup.get(choice[1].strip()) != old
                or old not in {c["topic"] for c in pending["candidates"]}):
            return False
    elif lib.find_topics(prev) != [old] or kinds_for(prev) != [field]:
        return False
    return dict(topic=topic, previous=old, field=field, source=source)


def separate_fields(lib, parts):
    """Split list items only if each contains both a subject and a field."""
    result = []
    for part in parts:
        items = re.split(r"、|和|以及|还有|与|并且", part)
        if len(items) >= 2 and all(len(lib.find_topics(item)) == 1 and
                                   len(kinds_for(item)) == 1 for item in items):
            result.extend(items)
        else:
            result.append(part)
    return result
