import math
import re
from collections import Counter

from .store import ARTICLE_COLUMNS
from .text import ARTICLE_RE, CONTINUATION, article_number, grams, normalize, preceding_title, title_index

# 用于常见口语提问的少量同义词。FTS 仍会检索原问题。
EXPANSIONS = (
    (("房东", "租房", "房租", "租客"), ("出租人", "承租人", "租赁合同")),
    (("押金",), ("押金", "租赁合同", "返还")),
    (("裁员", "开除", "辞退", "被炒"), ("解除劳动合同", "经济补偿", "用人单位")),
    (("拖欠工资", "欠薪", "不发工资"), ("劳动报酬", "工资", "用人单位")),
    (("网购", "七天无理由", "退货"), ("网络购买", "七日", "退货", "消费者")),
    (("借钱", "欠钱", "借款"), ("借款合同", "借款人", "返还借款")),
    (("闯红灯",), ("交通信号灯", "红灯", "机动车")),
    (("工伤", "上下班路上"), ("认定为工伤", "上下班途中", "交通事故")),
)
FILLER = re.compile(r"中华人民共和国|怎么办|怎么处理|该如何|问一下|想知道|请问|是否|可以吗|是多少$|是什么$|吗$|呢$")
MAX_QUESTION = 1000
RANKERS = ("bm25", "tfidf")


def question_text(question):
    question = question.strip()
    if not question or len(question) > MAX_QUESTION:
        raise ValueError(f"问题长度应为 1 至 {MAX_QUESTION} 字符")
    return question


def evidence(row, match, **extra):
    return {**dict(row), "match": match, **extra}


def exact_articles(db, question, limit):
    matches = list(ARTICLE_RE.finditer(question))
    if not matches:
        return None
    aliases = {}
    for name, law_id in db.execute("SELECT name, law_id FROM aliases ORDER BY law_id"):
        aliases.setdefault(name, []).append(law_id)
    names = title_index(aliases)
    found = {}
    last_law_ids = []
    explicit = False
    previous_end = 0
    for match in matches:
        before = question[previous_end:match.start()].rstrip()
        title, quoted = preceding_title(before, names)
        if title:
            last_law_ids = aliases[title]
            explicit = True
        elif quoted:
            last_law_ids = []
            explicit = True
        elif not CONTINUATION.fullmatch(before):
            last_law_ids = []
        previous_end = match.end()
        for law_id in last_law_ids:
            rows = db.execute(f"""
                SELECT {ARTICLE_COLUMNS} FROM articles a JOIN laws l ON a.law_id = l.id
                WHERE a.law_id = ? AND a.number = ? ORDER BY a.id LIMIT ?
            """, (law_id, article_number(match.group()), limit))
            for row in rows:
                found[row["id"]] = evidence(row, "exact")
        if len(found) >= limit:
            break
    return list(found.values())[:limit] if explicit else None


def tfidf_scores(db, query_terms, original_terms, articles):
    """计算查询和候选法条的 TF-IDF 余弦相似度。"""
    counts = [Counter(grams(f"{row['title']} {row['section']} {row['body']}")) for row in articles]
    vocabulary = sorted(set(query_terms).union(*counts))
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.legal_term_stats "
               "USING fts5vocab(main, article_search, 'row')")
    total = db.execute("SELECT count(*) FROM articles").fetchone()[0]
    idf = {}
    for start in range(0, len(vocabulary), 400):
        batch = vocabulary[start:start + 400]
        placeholders = ", ".join("?" for _ in batch)
        rows = db.execute(f"SELECT term, doc FROM temp.legal_term_stats WHERE term IN ({placeholders})", batch)
        idf.update((term, 1 + math.log((total + 1) / (frequency + 1))) for term, frequency in rows)

    query_weights = {term: idf[term] * (2 if term in original_terms else 1)
                     for term in query_terms if term in idf}
    query_norm = math.hypot(*query_weights.values())
    for terms in counts:
        weights = {term: (1 + math.log(frequency)) * idf[term]
                   for term, frequency in terms.items() if term in idf}
        dot = sum(weight * weights.get(term, 0) for term, weight in query_weights.items())
        norm = query_norm * math.hypot(*weights.values())
        yield dot / norm if norm else 0.0


def search(db, question, limit=6, expand_graph=False, *, ranker="bm25"):
    if ranker not in RANKERS:
        raise ValueError(f"未知检索排序算法：{ranker}")
    question = normalize(question_text(question))
    exact = exact_articles(db, question, limit)
    if exact is not None:
        return with_citations(db, exact, limit) if expand_graph else exact

    related = tuple(dict.fromkeys(
        term for triggers, terms in EXPANSIONS if any(word in question for word in triggers)
        for term in terms
    ))
    original = dict.fromkeys(grams(FILLER.sub(" ", question)))
    terms = list(dict.fromkeys([*grams(" ".join(related)), *original]))[:50]
    if not terms:
        return []
    query = " OR ".join(f'"{term}"' for term in terms)
    rows = db.execute(f"""
        SELECT {ARTICLE_COLUMNS}, bm25(article_search, 1.1, 1.5) AS rank
        FROM article_search JOIN articles a ON a.rowid = article_search.rowid
        JOIN laws l ON l.id = a.law_id WHERE article_search MATCH ?
        ORDER BY rank, a.id LIMIT 60
    """, (query,))
    candidates = []
    minimum_matches = 4 if len(original) >= 12 else min(2, len(original))
    for row in rows:
        wording = normalize(row["body"] + " " + row["section"])
        term_count = sum(term in wording for term in related)
        title = normalize(row["title"])
        matched = sum(term in wording or term in title for term in original)
        if not term_count and matched < minimum_matches:
            continue
        candidates.append((row, term_count))
    if ranker == "tfidf" and candidates:
        scores = tfidf_scores(db, terms, original, [row for row, _ in candidates])
        ranked = [(-score, evidence(row, "keyword", rank=-score))
                  for (row, _), score in zip(candidates, scores)]
    else:
        ranked = [(row["rank"] - 1.4 * term_count, evidence(row, "keyword"))
                  for row, term_count in candidates]
    ranked.sort(key=lambda item: item[0])
    direct_limit = max(1, limit - 2) if expand_graph and limit >= 3 else limit
    hits = [record for _, record in ranked]
    if not expand_graph or limit < 3:
        return hits[:limit]
    expanded = with_citations(db, hits[:direct_limit], limit)
    included = {hit["id"] for hit in expanded}
    expanded.extend(hit for hit in hits[direct_limit:] if hit["id"] not in included)
    return expanded[:limit]


def with_citations(db, hits, limit):
    results = list(hits)
    included = {hit["id"] for hit in hits}
    added = 0
    for hit in hits:
        rows = db.execute(f"""
            SELECT {ARTICLE_COLUMNS}, c.evidence
            FROM citations c JOIN articles a ON a.id = c.target_id
            JOIN laws l ON l.id = a.law_id
            WHERE c.source_id = ? ORDER BY (a.law_id = ?), a.id
        """, (hit["id"], hit["law_id"]))
        for row in rows:
            if len(results) >= limit or added >= 2:
                return results
            if row["id"] not in included:
                results.append(evidence(row, "citation", referenced_by=hit["id"]))
                included.add(row["id"])
                added += 1
    return results
