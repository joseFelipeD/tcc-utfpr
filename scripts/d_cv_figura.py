"""Figura da validacao cruzada (etapa D): macro-F1 agregado com IC 95% por metodo.

Execucao: .venv\\Scripts\\python scripts\\d_cv_figura.py   (requer resultados/tabelas/d_cv.csv)
Saida: resultados/figuras/d_cv_macro_f1.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.comum import DIR_FIGURAS, DIR_RESULTADOS  # noqa: E402

# cor por familia (paleta de referencia dataviz, ordem fixa)
CORES = {"Agente isolado": "#86b6ef", "Fusao simples (E4)": "#2a78d6", "LLM integradora (E5)": "#eb6834"}


def familia(chave):
    if chave.startswith("e4_"):
        return "Fusao simples (E4)"
    if chave.startswith("llm_"):
        return "LLM integradora (E5)"
    return "Agente isolado"


def main():
    d = pd.read_csv(DIR_RESULTADOS / "tabelas" / "d_cv.csv").sort_values("macro_f1_agregado")
    d["familia"] = d["chave"].map(familia)
    fig, ax = plt.subplots(figsize=(7.8, 0.42 * len(d) + 1.2))
    y = range(len(d))
    ax.barh(list(y), d["macro_f1_agregado"], color=[CORES[f] for f in d["familia"]], height=0.62,
            edgecolor="white", linewidth=2)
    ax.errorbar(d["macro_f1_agregado"], list(y), xerr=[d["macro_f1_agregado"] - d["ic_inf"], d["ic_sup"] - d["macro_f1_agregado"]],
                fmt="none", ecolor="#52514e", elinewidth=1, capsize=3)
    for yi, v in zip(y, d["macro_f1_agregado"]):
        ax.text(0.01, yi, f"{v:.3f}", va="center", ha="left", color="white", fontsize=8, fontweight="bold")
    ax.set_yticks(list(y), d["metodo"], fontsize=8.5)
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("Macro-F1 agregado fora da amostra (2.298 imagens) - IC 95% bootstrap por paciente")
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CORES.values()]
    ax.legend(handles, list(CORES), frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Validacao cruzada por paciente (5 particoes)", fontsize=10, loc="left")
    fig.savefig(DIR_FIGURAS / "d_cv_macro_f1.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
