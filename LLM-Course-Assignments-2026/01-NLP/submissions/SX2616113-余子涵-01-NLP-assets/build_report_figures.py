"""Reproduce figures and exact-span citation metrics from the frozen local archives."""
import json
from hashlib import sha256
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ASSETS = OUT / 'assets'
SOURCE = RUNS / 'v060-model-ceiling-m1-m3'
ARMS = ('M1', 'M2', 'M3')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen_read(name, hashes):
    path = SOURCE / name
    if checksum(path) != hashes[name]:
        raise ValueError(f'Changed frozen file: {name}')
    return read(path)


def spans(citations):
    return sorted({(source['version_id'], source['pdf_sha256'], source['page_number'],
                    source['char_start'], source['char_end'])
                   for citation in citations for source in citation['sources']})


def matching_count(predictions, references):
    """One-to-one maximum cardinality for full containment on exact PDF identity."""
    edges = [[n for n, ref in enumerate(references)
              if pred[:3] == ref[:3] and pred[3] <= ref[3] and pred[4] >= ref[4]]
             for pred in predictions]
    matched = {}

    def augment(pred, visited):
        for ref in edges[pred]:
            if ref in visited:
                continue
            visited.add(ref)
            if ref not in matched or augment(matched[ref], visited):
                matched[ref] = pred
                return True
        return False

    for pred in range(len(predictions)):
        augment(pred, set())
    return len(matched)


def coordinate_f1():
    hashes = read(SOURCE / 'SHA256SUMS.json')['files']
    total = {arm: {'tp': 0, 'predicted_spans': 0, 'reference_spans': 0} for arm in ARMS}
    for case in range(1, 13):
        key = f'C{case:02d}'
        record = frozen_read(f'frozen/{key}.json', hashes)
        refs = spans(record['arms']['M3']['registry'])
        for arm, row in total.items():
            published = frozen_read(f'live/{key}-{arm}.json', hashes)['published']
            predicted = spans(published['citations'])
            row['tp'] += matching_count(predicted, refs)
            row['predicted_spans'] += len(predicted)
            row['reference_spans'] += len(refs)
    for row in total.values():
        tp, p, r = (row[name] for name in ('tp', 'predicted_spans', 'reference_spans'))
        row['precision'] = tp / p if p else None
        row['recall'] = tp / r if r else None
        row['f1'] = 2 * tp / (p + r) if p and r else None
    return total


def plot_line(ax, x, values, label, color, *, percent=False, linestyle='-'):
    ax.plot(x, values, marker='o', markersize=6, linewidth=2.2, color=color, label=label,
            linestyle=linestyle)


def setup_axes(ax, title, xlabels, ylabel, *, percent=False, top=None):
    ax.set_title(title, loc='left', weight='bold', fontsize=13, pad=12)
    ax.set_xticks(range(len(xlabels)), labels=xlabels)
    ax.set_ylabel(ylabel, labelpad=8)
    ax.grid(axis='y', alpha=.28)
    ax.set_axisbelow(True)
    ax.spines[['right', 'top']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#BAC7C4')
    if percent:
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=100))
        ax.set_ylim(-3, top or 110)
    elif top:
        ax.set_ylim(0, top)
    ax.legend(loc='best', frameon=False, fontsize=9)


def save(fig, name, title, subtitle):
    fig.suptitle(title, x=.065, y=.98, ha='left', va='top', fontsize=17, weight='bold', color='#173D38')
    fig.text(.065, .875, subtitle, ha='left', va='top', fontsize=10, color='#536660')
    fig.subplots_adjust(left=.09, right=.98, bottom=.15, top=.72, wspace=.29)
    fig.savefig(ASSETS / name, dpi=180, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    engineering_path = RUNS / 'review4-four-group/COURSE_400_DELIVERY/ENGINEERING_METRICS.json'
    blind_path = SOURCE / 'blind-review/UNBLINDED_PAIRED_RESULTS.json'
    engineering = read(engineering_path)['groups']
    blind = read(blind_path)['metrics']
    f1 = coordinate_f1()
    retrieval = {'candidate_pool': [3, 9, 9], 'top5': [3, 5, 8], 'registry_4096': [2, 2, 3],
                 'mrr_at5': [.1704, .3370, .5407], 'registry_8192_BC': [5, 8], 'reference_count': 9}
    metrics = {
        'display_names': {
            'course_groups': {'A':'直接问答','B':'普通 RAG','C':'混合检索','D':'科研核验'},
            'blind_review_groups': {'M1':'分段原文','M2':'连续原文','M3':'预选理想证据'},
        },
        'retrieval_reference_counts': retrieval,
        'four_group_engineering': {arm: {'states': row['delivery_states'], 'timing': row['timing'],
                                        'usage': row['usage']} for arm, row in engineering.items()},
        'm1_m3_blind_metrics': blind,
        'strict_coordinate_citation_f1': f1,
        'sources_sha256': {str(engineering_path.relative_to(RUNS)): checksum(engineering_path),
                           str(blind_path.relative_to(RUNS)): checksum(blind_path),
                           'v060-model-ceiling-m1-m3/SHA256SUMS.json': checksum(SOURCE / 'SHA256SUMS.json')},
        'reference_f1_definition': 'micro one-to-one full containment of single cited source interval; same version, PDF SHA-256, physical page; references are frozen M3 Oracle source intervals. Location proxy, not semantic citation F1.'
    }
    (OUT / 'figure_metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    font = font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
    plt.rcParams.update({'font.family': font, 'font.size': 10, 'axes.unicode_minus': False,
                         'figure.facecolor': 'white', 'axes.labelcolor': '#344C48', 'text.color': '#243E3A'})
    green, teal, orange, dark = '#21664E', '#256D88', '#B95F2A', '#63578E'

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    x = range(3)
    for label, key, color in [('初步检索结果', 'candidate_pool', teal), ('前五条结果', 'top5', green),
                              ('进入上下文（4,096）', 'registry_4096', orange)]:
        plot_line(ax, x, [n / 9 * 100 for n in retrieval[key]], label, color, percent=True)
    setup_axes(ax, '检索到的完整参考证据', ['全库向量检索', '按论文检索', '按论文检索\n并重排'], '完整参考覆盖率', percent=True)
    for row, key, color in [('按论文检索', 0, teal), ('按论文检索并重排', 1, green)]:
        plot_line(bx, [0, 1], [retrieval['registry_4096'][key + 1] / 9 * 100,
                               retrieval['registry_8192_BC'][key] / 9 * 100], row, color, percent=True)
    setup_axes(bx, '扩大上下文后的证据保留', ['4,096 token', '8,192 token'], '完整参考证据保留率', percent=True)
    save(fig, '01_retrieval_curves.png', '独立检索与上下文对照', '6 道题、9 处参考原文；重排使用与按论文检索相同的候选材料。')

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    arms4 = ('A', 'B', 'C', 'D')
    group_labels = ['直接问答', '普通 RAG', '混合检索', '科研核验']
    for label, key, color in [('给出回答', 'answer', green), ('拒答', 'refused', teal), ('运行错误', 'error', orange)]:
        plot_line(ax, range(4), [engineering[arm]['delivery_states'].get(key, 0) for arm in arms4], label, color, percent=True)
    setup_axes(ax, '最终运行状态', group_labels, '各组题目占比', percent=True)
    for label, key, color in [('中位数', 'seconds_median', green), ('95% 分位', 'seconds_p95', orange)]:
        plot_line(bx, range(4), [engineering[arm]['timing'][key] for arm in arms4], label, color)
    setup_axes(bx, '完整回答流程耗时', group_labels, '秒', top=21)
    save(fig, '02_four_group_curves.png', '100 题的四种问答方案', '每组 100 题，科研核验组另有 14 个待处理状态。给出回答的比例不代表科学准确率。')

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    labels = ['分段原文', '连续原文', '预选理想证据']
    for phase, label, color in [('candidate', '模型初稿', teal), ('delivery', '最终交付', green)]:
        plot_line(ax, range(3), [100 * blind[phase][arm]['fully_correct_per_scheduled']['rate'] for arm in ARMS],
                  label, color, percent=True)
        plot_line(bx, range(3), [100 * blind[phase][arm]['citation_support']['rate'] for arm in ARMS],
                  label, color, percent=True)
    setup_axes(ax, '完全正确率', labels, '占全部 12 道题', percent=True)
    setup_axes(bx, '直接引用支持率', labels, '实际引用中直接支持的比例', percent=True)
    save(fig, '03_praw_blind_review_curves.png', '证据组织方式对问答质量的影响', '12 道同题实验，独立 AI 评分；引用支持率按各阶段实际引用数计算。')

    screenshots = RUNS / 'v060-web-ui-refresh'
    for name in ('desktop-kaiti.png', 'desktop-answer.png', 'desktop-search.png', 'desktop-compare.png'):
        shutil.copyfile(screenshots / name, ASSETS / name)
    print(json.dumps(f1, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
