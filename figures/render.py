"""Render both README figures from the published CSVs with no dependencies."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def load(name):
    with (root / "results" / name).open() as f:
        return list(csv.DictReader(f))


ink, muted, teal, blue, amber = "#102941", "#446077", "#067967", "#3059a8", "#a94018"


def text(x, y, s, size=17, fill=ink, weight=400, align="start"):
    return (f'<text x="{x}" y="{y}" font-family="DejaVu Sans,Arial,sans-serif" '
            f'font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{align}">{s}</text>')


def rect(x, y, w, h, fill, r=5):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'


def draw(name, h, title, parts):
    body = "\n".join([rect(0, 0, 1040, h, "#f6f9fc", 16), text(34, 45, title, 26, ink, 700)] + parts)
    (root / "figures" / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 {h}" width="1040" height="{h}" role="img">'
        f'<title>{title}</title>\n{body}\n</svg>\n', encoding="utf8")


metrics = {r["scope"]: r for r in load("summary.csv")
           if r["ref"] == "Upstream" and r["candidate"] == "Fusion enabled"}
labels = [("mono", "1 × 16,392", 224), ("four", "4 × 8,192–14,336", 192),
          ("mix", "8 × 528–11,776", 96), ("small", "4 × 96–768", 144),
          ("stagger", "8 × staggered", 112), ("chat", "8 × 512", 96),
          ("six", "6 × 9,216", 144), ("long", "8 × 8,192", 64)]
parts = [text(34, 78, "Qwen4-35B-A3B   /   A800 BF16   /   48 matched groups per workload", 16, muted)]
for x, label, color in [(34, "Requests × input", muted), (239, "Output", muted),
                        (368, "Batch time saved", blue), (709, "Time per token saved", teal)]:
    parts.append(text(x, 120, label, 16, color, 700))
for j, (key, label, out) in enumerate(labels):
    row = metrics["workload " + key]
    y = 160 + 45*j
    parts.extend([text(34, y, label), text(268, y, out, align="middle")])
    for x, field, color in [(368, "seconds_saved", blue), (709, "tpot_saved", teal)]:
        v = float(row[field])
        w = round(abs(v)*23, 2)
        parts += [rect(x, y-13, 210, 13, "#dfe8f1"),
                  rect(x if v >= 0 else x-w, y-13, w, 13, color if v >= 0 else amber, 2),
                  text(x+293, y, f"{v:.2f}%", 17, color if v >= 0 else amber, 700, "end")]
parts += [text(34, 527, "Both scales start at zero. Negative values indicate a slowdown. Output is per request.", 16, muted)]
draw("serving.svg", 552, "Decode savings vary with the workload", parts)
times = {(s["mode"], s["op"]):float(s["sum_us"])/1000 for s in load("trace.csv")}
parts = [text(34, 77, "16 decode steps   /   10 QSA layers   /   GPU kernel durations in milliseconds", 16, muted)]
for i, mode in enumerate(["Upstream", "Fusion disabled", "Fusion enabled"]):
    y = 125 + i*56
    a, b = times[mode, "relabel"], times[mode, "resolve"]
    parts += [text(34, y+8, mode), rect(232, y-18, a*425, 36, "#c05627", 0),
              rect(232+a*425, y-18, b*425, 36, teal, 0),
              text(995, y+8, f"{a+b:.3f} ms", 19, ink, 700, "end")]
    if a:
        parts.append(text(232+a*212.5, y+6, f"{a:.3f}", 16, "white", 700, "middle"))
    parts.append(text(232+(a+b/2)*425, y+6, f"{b:.3f}", 16, "white", 700, "middle"))
parts += [rect(34, 282, 16, 16, "#c05627"), text(60, 296, "Standalone relabel", 16),
          rect(270, 282, 16, 16, teal), text(296, 296, "Resolver (includes relabel when fused)", 16),
          text(34, 333, "Only these two operations are shown. Total GPU kernel time was essentially unchanged.", 16, muted)]
draw("trace.svg", 358, "Fusion removes 160 standalone launches", parts)
