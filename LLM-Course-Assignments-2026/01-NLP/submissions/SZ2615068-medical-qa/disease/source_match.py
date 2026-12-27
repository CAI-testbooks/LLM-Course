"""Find a related WHO paragraph for comparison, never as a second independent source."""
from contextlib import closing
from functools import lru_cache
from urllib.parse import unquote
import re

from literature import catalog, connect

SECTIONS = {"症状": "症状|体征", "预防": "预防", "传播": "传播|流行病学", "病因": "病因|原因",
            "检查": "诊断|检查", "概述": "概述", "并发症": "并发症"}


def pairs(text):
    return {s[i:i+2] for s in re.findall(r"[\u3400-\u9fff]+", text) for i in range(len(s)-1)}


@lru_cache(maxsize=256)
def match_paragraph(url, field, summary):
    if field not in SECTIONS:
        return None
    terms = pairs(summary)
    if not terms:
        return None
    for uid, (title, date, origin) in catalog().items():
        if unquote(origin) != unquote(url):
            continue
        with closing(connect()) as db:
            rows = db.execute("SELECT id,section,body FROM paragraph WHERE article=? ORDER BY id", (uid,))
            candidates = []
            for key, section, body in rows:
                if not re.search(SECTIONS[field], section):
                    continue
                words = pairs(body)
                shared = terms & words
                if len(shared) < 2:
                    continue
                score = len(shared) / (len(terms) * len(words)) ** .5
                candidates.append((score, key, section, body, sorted(shared)))
        if candidates:
            _, key, section, body, shared = max(candidates)
            return dict(id=key, section=section, title=title, url=origin, date=date,
                        text=body, overlap=shared)
    return None
