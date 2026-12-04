"""Tiny server-side SVG line charts (no JavaScript, no external assets)."""

from __future__ import annotations

from html import escape


def line_chart(series: dict[str, list[tuple[str, float]]], width: int = 760, height: int = 240,
               money: bool = True) -> str:
    """series: name -> [(label, value)], all the same length. First series is primary."""
    names = [n for n, pts in series.items() if pts]
    if not names:
        return '<p class="muted">No data yet.</p>'
    values = [v for n in names for _, v in series[n]]
    lo, hi = min(values), max(values)
    if hi == lo:
        hi, lo = hi + 1, lo - 1
    pad_l, pad_r, pad_t, pad_b = 64, 12, 12, 24
    w, h = width - pad_l - pad_r, height - pad_t - pad_b
    n = max(len(series[names[0]]), 2)

    def xy(i: int, v: float) -> tuple[float, float]:
        return pad_l + w * i / (n - 1), pad_t + h * (1 - (v - lo) / (hi - lo))

    colors = ["var(--accent)", "var(--muted)", "var(--warn)"]
    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="chart">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        _, y = xy(0, v)
        label = f"{v:,.0f}" if money else f"{v:.2f}"
        parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                     f'<text x="{pad_l - 6}" y="{y + 4:.1f}" class="axis" text-anchor="end">{label}</text>')
    first = series[names[0]]
    for idx in (0, len(first) // 2, len(first) - 1):
        x, _ = xy(idx, lo)
        parts.append(f'<text x="{x:.1f}" y="{height - 6}" class="axis" text-anchor="middle">{escape(first[idx][0])}</text>')
    for ci, name in enumerate(names):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (xy(i, v) for i, (_, v) in enumerate(series[name])))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{colors[ci % 3]}" stroke-width="{2 if ci == 0 else 1.5}"/>')
    legend = " ".join(f'<span class="key" style="--c:{colors[i % 3]}">{escape(nm)}</span>' for i, nm in enumerate(names))
    parts.append("</svg>")
    return f'<figure>{"".join(parts)}<figcaption>{legend}</figcaption></figure>'
