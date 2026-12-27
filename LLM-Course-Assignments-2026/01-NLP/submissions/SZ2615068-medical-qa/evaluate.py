"""Run both RAG versions on the same gold cases and a separate cMedQA2 ranking benchmark."""
import argparse
import json
import math
import random
import time
from collections import Counter,defaultdict
from corpus import ROOT,RESULTS,Index,normalized,rows,terms,write_json
from rag import answer


def ratio(n,d):
    return n/d if d else None


def evaluate_dialogues(development=False,release=False,fusion=False,service=False):
    filename="service.json" if service else ("cases.json" if development else "heldout.json")
    cases=json.loads((ROOT/"eval"/filename).read_text(encoding="utf-8"))
    records=[]
    metrics={}
    versions=("baseline","optimized-v1","optimized") if development else ("baseline","optimized")
    if release:
        versions=("release",)
    if fusion:
        versions=("fusion",) if service else ("release","fusion")
    for version in versions:
        correct=tp=fp=fn=invalid=assertions=answered_gold=missed_answer=wrong_answer=0
        for case in cases:
            started=time.perf_counter()
            result=answer(case["question"],case.get("history",[]),version,collection="service" if service else "guide")
            predicted,gold=set(result["ids"]),set(case["gold"])
            ok=result["action"]==case["action"] and predicted==gold
            correct+=ok
            tp+=len(predicted & gold); fp+=len(predicted-gold); fn+=len(gold-predicted)
            assertions+=len(predicted); invalid+=len(predicted-gold)
            answered_gold+=bool(gold); missed_answer+=bool(gold and not predicted)
            wrong_answer+=bool(not gold and predicted)
            records.append({"case":case["id"],"version":version,"correct":ok,"action":result["action"],
                            "predicted":result["ids"],"gold":case["gold"],"trace":result["trace"],
                            "seconds":round(time.perf_counter()-started,3)})
        metrics[version]=dict(n=len(cases),correct=correct,accuracy=ratio(correct,len(cases)),
                              citation_tp=tp,citation_fp=fp,citation_fn=fn,citation_f1=ratio(2*tp,2*tp+fp+fn),
                              unsupported_assertions=invalid,assertions=assertions,hallucination_proxy=ratio(invalid,assertions),
                              answerable=answered_gold,missed_answer=missed_answer,answered_unanswerable=wrong_answer)
        print(version,metrics[version],flush=True)
        name="release-regression.json" if release else ("development.json" if development else "dialogues.json")
        if fusion:
            name="fusion-service.json" if service else "fusion-guide.json"
        write_json(RESULTS/("replay-" + name),{"metrics":metrics,"predictions":records})


def evaluate_candidates(n=100):
    groups=defaultdict(dict)
    for r in rows("test"):
        groups[r["question_id"]][r["ans_id"]]=int(r["label"])
    sample=random.Random(2026).sample(sorted(groups),n)
    needed={aid for q in sample for aid in groups[q]}
    answers={r["ans_id"]:r["content"] for r in rows("answers") if r["ans_id"] in needed}
    set_sample=set(sample)
    questions={r["question_id"]:r["content"] for r in rows("questions") if r["question_id"] in set_sample}
    idf=Index().idf
    def char_vector(s):
        counts=Counter(c for c in s.lower() if c.isalnum())
        norm=math.sqrt(sum(v*v for v in counts.values())) or 1
        return {t:v/norm for t,v in counts.items()}
    def score(a,b):
        return sum(v*b.get(k,0) for k,v in a.items())
    ranks={}
    metrics={}
    for name,encoder in [("char_tf",char_vector),("tfidf_1_2gram",lambda t:normalized(terms(t),idf))]:
        cache={k:encoder(v) for k,v in answers.items()}
        positions=[]
        for q in sample:
            query=encoder(questions[q])
            ordered=sorted(groups[q],key=lambda a:(-score(query,cache[a]),int(a)))
            positions.append(next(i for i,a in enumerate(ordered,1) if groups[q][a]==1))
        ranks[name]=positions
        metrics[name]={"mrr":sum(1/r for r in positions)/n,
                       "hit_at_k":{str(k):sum(r<=k for r in positions)/n for k in (1,3,5,10)}}
    write_json(RESULTS/"cmedqa-expanded.json",{"seed":2026,"n":n,"question_ids":sample,"first_positive_ranks":ranks,"metrics":metrics})
    print(metrics,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",choices=["all","dialogues","cmedqa","fusion"],default="all")
    parser.add_argument("--development",action="store_true")
    parser.add_argument("--release-check",action="store_true")
    options=parser.parse_args()
    suite=options.suite
    if suite in ("all","cmedqa"): evaluate_candidates()
    if options.release_check and options.development:
        parser.error("--release-check uses the acceptance cases")
    if suite in ("all","dialogues"): evaluate_dialogues(options.development,options.release_check)
    if suite in ("all","fusion") and not (options.development or options.release_check):
        evaluate_dialogues(fusion=True)
        evaluate_dialogues(fusion=True,service=True)
