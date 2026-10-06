"""Write the GNN-pilot numbers used by reports/proposal/proposal.tex.

Reads results/gnn_pilot/metrics_pooled.csv and writes reports/proposal/pilot_numbers.tex
(LaTeX macros such as \\gcnRand = "3.41 $\\pm$ 0.05"). The summary sentence
(\\pilotSummary) is passed on the command line, so the text stays in our hands.

    python src/proposal_numbers.py "the GCN does not beat ElasticNet ..."
"""

import sys

import pandas as pd

from config import AGENT_DIR, RESULTS_DIR

MACROS = {"enet": "en", "mlp": "mlp", "gcn": "gcn", "gcn_rewired": "gcnRew", "gcn_empty": "gcnEmp",
          "enet+gcn": "engcn"}


def main() -> None:
    pooled = pd.read_csv(RESULTS_DIR / "gnn_pilot" / "metrics_pooled.csv")
    lines = ["% Written by src/proposal_numbers.py from results/gnn_pilot/metrics_pooled.csv"]
    for model, prefix in MACROS.items():
        sub = pooled[pooled.model == model]
        mae = sub.pivot(index="seed", columns="protocol", values="mae")
        bias = sub.pivot(index="seed", columns="protocol", values="bias")
        fmt = lambda s: f"${s.mean():.2f} \\pm {s.std():.2f}$" if len(s) > 1 else f"${s.mean():.2f}$"  # noqa: E731
        gap = (mae["lso"] - mae["random"]).mean()
        values = {"Rand": fmt(mae["random"]), "Lso": fmt(mae["lso"]), "Gap": f"${gap:+.2f}$",
                  "Bias": f"${bias['lso'].mean():+.2f}$"}
        lines += [f"\\newcommand{{\\{prefix}{k}}}{{{v}}}" for k, v in values.items()]
    summary = sys.argv[1] if len(sys.argv) > 1 else "see Table~\\ref{tab:results}."
    lines.append(f"\\newcommand{{\\pilotSummary}}{{{summary}}}")
    out = AGENT_DIR / "reports" / "proposal" / "pilot_numbers.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text())


if __name__ == "__main__":
    main()
