"""Рендер фрагментов логов в PNG («скриншоты» консоли) для отчёта."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

F = Path(__file__).parent / "figures"
F.mkdir(exist_ok=True)


def render(lines, out, cmd):
    text = f"PS> {cmd}\n" + "\n".join(lines)
    fig = plt.figure(figsize=(12, 0.2 * (len(lines) + 2)))
    fig.patch.set_facecolor("#1e1e1e")
    fig.text(0.01, 0.98, text, family="DejaVu Sans Mono", fontsize=8, color="#d4d4d4", va="top")
    fig.savefig(F / out, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


if __name__ == "__main__":
    src, out, cmd = sys.argv[1], sys.argv[2], sys.argv[3]
    keep = sys.argv[4] if len(sys.argv) > 4 else ""
    lines = [l.rstrip() for l in Path(src).read_text(encoding="utf-8", errors="ignore").splitlines()
             if l.strip() and (not keep or any(k in l for k in keep.split("|")))]
    lines = [l if len(l) < 170 else l[:167] + "..." for l in lines]
    render(lines, out, cmd)
