"""Emit a reproducible LaTeX table of the two-bit control decomposition."""

import argparse
from pathlib import Path

from .menu import METHODS, SCENARIOS
from .report import read


def generate():
    data = read("round4_inference/results/menu_passes.csv")
    out = [
        r"\begin{table}[tbp]",
        r"\caption{Two-bit tracker replay. Entries give quantile / coverage-optimized results. All receivers took two probes on each sweep. Positive savings indicate fewer misses. Reach includes changing the zero-bit prioritization and cycling rule.}\label{tab:menucontrol}",
        r"\small\setlength{\tabcolsep}{2pt}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}crrrrrr@{}}",
        r"\toprule",
        r"& &\multicolumn{3}{c}{Misses} & \multicolumn{2}{c}{Net saves}\\",
        r"\cmidrule(lr){3-5}\cmidrule(l){6-7}",
        r"Rec. & Sweeps & \shortstack{Old ordered\\control} & \shortstack{Selected\\menu RF} & \shortstack{GPS-guided\\tracker} & Reach & Location\\",
        r"\midrule",
    ]
    for sc in SCENARIOS:
        pair = [
            [r for r in data if int(r["scenario"]) == sc and r["encoder"] == m]
            for m in METHODS
        ]
        pt = [
            {
                k: sum(int(r[k]) for r in bag)
                for k in ("old", "miss", "hybrid", "sweeps")
            }
            for bag in pair
        ]

        def both(a, b=None, rows=pt):
            return " / ".join(
                str(x[a] - (x[b] if b else 0)).replace("-", "$-$") for x in rows
            )

        out.append(
            f"{sc} & {pt[0]['sweeps']} & {both('old')} & {both('miss')} & {both('hybrid')} & {both('old', 'miss')} & {both('miss', 'hybrid')}"
            + r" \\"
        )
    out.extend([r"\bottomrule\end{tabular*}\end{table}"])
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.parse_args().path.write_text(generate())
