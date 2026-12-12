"""Verify sources, FTS coverage and multi-turn WHO document/section selection."""
import json
from collections import Counter
from contextlib import closing

from corpus import ROOT, RESULTS, write_json
from literature import catalog, connect, counts
from qa_library import similar_questions
from rag import answer


def run():
    manifest = json.loads((ROOT / "sources/who.json").read_text("utf8"))
    assert len(manifest) == len(catalog()) == counts()["articles"]
    with closing(connect()) as db:
        for meta in manifest:
            actual = db.execute("SELECT digest FROM source WHERE id=?", (meta["id"],)).fetchone()
            assert actual == (meta["sha256"],)
            assert db.execute("SELECT count(*) FROM paragraph WHERE article=?", (meta["id"],)).fetchone()[0] == meta["chunks"]
    assert counts()["questions"] == json.loads((RESULTS / "questions.json").read_text("utf8"))["total"]
    # Save counts only. Never serialize the text of matched research questions.
    probes = ["什么是高血压", "怎么预防糖尿病", "哮喘的症状", "骨关节炎的病因", "贫血的表现",
              "冠心病的危险因素", "心血管病怎么预防", "糖尿病足是什么", "慢阻肺有哪些并发症", "血压计怎么用"]
    hits = Counter(name for query in probes for name, _ in similar_questions(query, limit=15))
    data = json.loads((ROOT/"eval/literature.json").read_text("utf8"))
    records = []
    with closing(connect()) as db:
        for scenario in data:
            history, memory = [], []
            for q, expected in scenario["turns"]:
                response = answer(q, history, collection="literature", history_ids=memory)
                actual = None
                for entry in response["sources"]:
                    original = db.execute("""
                        SELECT title, section, body, url FROM paragraph JOIN source
                        ON article=source.id WHERE paragraph.id=?
                    """, (entry["id"],)).fetchone()
                    assert original == (entry["document"],entry["title"],entry["answer"],entry["url"])
                    actual = (entry["document"], entry["title"])
                records.append(dict(query=q, expected=[scenario["title"],expected], predicted=actual,
                                    ids=response["ids"], action=response["action"],
                                    correct=actual == (scenario["title"],expected)))
                history.append(q)
                memory.append(response["ids"])
    result = dict(index=counts(), question_probe_matches=hits, probe_count=len(probes),
                  n=len(records), correct=sum(r["correct"] for r in records),
                  verified_passages=sum(len(r["ids"]) for r in records), cases=records)
    write_json(RESULTS/"library-check.json",result)
    print({k:v for k,v in result.items() if k != "cases"})
    print([r["query"] for r in records if not r["correct"]])


if __name__ == "__main__":
    run()
