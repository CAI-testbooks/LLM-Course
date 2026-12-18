"""Draw the local latency curve from recorded HTTP inputs. No plotting dependency."""
import json
import math

from corpus import RESULTS


def plot():
    data = json.loads((RESULTS / "v4-long.json").read_text(encoding="utf8"))
    samples = data["samples"]
    ymax = max(5, math.ceil(max(s["seconds"] for s in samples) * 1.13 / 5) * 5)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 352" role="img" '
           'aria-labelledby="title desc"><title id="title">追问输入长度与接口耗时</title>',
           '<desc id="desc">同一追问，五种背景长度。横轴为实际词元数，纵轴为秒。</desc>',
           '<rect width="820" height="352" rx="12" fill="#f6f9f6"/>',
           '<g fill="#203d32" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" font-size="14">',
           '<text x="30" y="36" font-size="20" font-weight="bold">同一条追问，增加附加背景后的响应时间</text>',
           '<text x="30" y="62" fill="#51685d">FastAPI 本地实测 · 每档一次 · 标注为秒</text>']
    for i in range(6):
        y = 276 - i * 36
        out.append(f'<path d="M78 {y} H766" stroke="#d9e4dd"/>')
        out.append(f'<text x="60" y="{y+5}" text-anchor="end">{ymax*i//5}</text>')
    points = [(86 + 670 * s["tokens"] / samples[-1]["tokens"], 276 - 180 * s["seconds"] / ymax)
              for s in samples]
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    out.append(f'<polyline fill="none" stroke="#08775b" stroke-width="3" points="{coords}"/>')
    for (x, y), sample in zip(points, samples):
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#08775b"/>')
        out.append(f'<text x="{x:.1f}" y="{y-13:.1f}" font-weight="bold" text-anchor="middle">'
                   f'{sample["seconds"]:.2f}</text>')
        out.append(f'<text x="{x:.1f}" y="301" text-anchor="middle">{sample["tokens"]:,}</text>')
    out.append('<text x="415" y="335" text-anchor="middle">模型实际输入量（tokens）</text></g></svg>')
    (RESULTS / "v4-latency.svg").write_text("\n".join(out) + "\n", encoding="utf8")


if __name__ == "__main__":
    plot()
