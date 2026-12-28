import json
from download import RESOURCES as DATA

CASES=[('晨间听写',17),('午间精读',43),('晚间翻译',26)]

def sample_notes(count=1703):
    docs=json.loads((DATA/'docs.json').read_text(encoding='utf8'))
    lines=[d['text']+' '+d['example'] for d in docs if d['kind']=='用法'][:count]
    for pos,(label,n) in zip([len(lines),len(lines)//2,0],reversed(CASES)):
        lines.insert(pos,f'本周个人计划：{label}每天安排{n}分钟。')
    return '\n'.join(lines)

