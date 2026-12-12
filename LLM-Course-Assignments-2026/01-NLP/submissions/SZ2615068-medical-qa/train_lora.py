"""Optional supervised evidence-choice tuning; independent of the reported untuned runs."""
import argparse
import json
import random
import sqlite3
from corpus import CACHE,DATABASE,rows


def train(model_name,limit,seed):
    import torch
    from peft import LoraConfig,get_peft_model
    from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed

    set_seed(seed)
    rng=random.Random(seed)
    with sqlite3.connect(DATABASE) as db:
        indexed={row[0].split("-")[1]:row[1] for row in db.execute("SELECT id,title FROM doc WHERE kind='qa'")}
    if limit<2 or limit>len(indexed):
        raise ValueError("samples must be between 2 and the indexed QA count")
    chosen=set(rng.sample(sorted(indexed),limit))
    triples={}
    for row in rows("train"):
        q=row["question_id"]
        if q in chosen:
            triples.setdefault(q,(row["pos_ans_id"],row["neg_ans_id"]))
    needed={i for pair in triples.values() for i in pair}
    texts={r["ans_id"]:r["content"] for r in rows("answers") if r["ans_id"] in needed}
    tokenizer=AutoTokenizer.from_pretrained(model_name)
    device="cuda" if torch.cuda.is_available() else "cpu"
    dtype=torch.bfloat16 if device=="cuda" and torch.cuda.is_bf16_supported() else torch.float32
    base=AutoModelForCausalLM.from_pretrained(model_name,torch_dtype=dtype).to(device)
    model=get_peft_model(base,LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,lora_dropout=.05,target_modules=["q_proj","v_proj"]))
    model.train()
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-4)
    order=sorted(triples)
    rng.shuffle(order)
    for q in order:
        pos,neg=triples[q]
        candidates=[pos,neg]
        rng.shuffle(candidates)
        turns=[{"role":"system","content":"根据题面选择对应答案，只输出含 id 的 JSON。"},
               {"role":"user","content":indexed[q][:250]+"\n"+"\n".join(f"[{i}] {texts[a][:250]}" for i,a in enumerate(candidates,1))}]
        prefix=tokenizer.apply_chat_template(turns,tokenize=True,add_generation_prompt=True,enable_thinking=False)
        target=tokenizer.encode(json.dumps({"id":str(candidates.index(pos)+1)}),add_special_tokens=False)+[tokenizer.eos_token_id]
        ids=torch.tensor([prefix+target],device=device)
        labels=ids.clone()
        labels[:,:len(prefix)]=-100
        optimizer.zero_grad()
        loss=model(input_ids=ids,labels=labels,use_cache=False).loss
        loss.backward()
        optimizer.step()
    out=CACHE/"lora"
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    model.merge_and_unload().save_pretrained(CACHE/"merged")
    tokenizer.save_pretrained(CACHE/"merged")
    print(f"{len(order)} samples, seed={seed}, adapter={out}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="Qwen/Qwen3-0.6B")
    p.add_argument("--samples",type=int,default=128)
    p.add_argument("--seed",type=int,default=2026)
    args=p.parse_args()
    train(args.model,args.samples,args.seed)
