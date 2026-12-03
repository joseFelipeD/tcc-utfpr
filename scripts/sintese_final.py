"""Sintese final: a LLM integradora supera a fusao simples (E4)? Todas as evidencias juntas.

Execucao: .venv\\Scripts\\python scripts\\sintese_final.py
Requer: resultados/tabelas/sens_clinico.csv (60 combinacoes LLM x visual x clinico, divisao original)
        resultados/tabelas/d_cv.csv e resultados/cv/ (validacao cruzada, etapa D)
Saidas: resultados/figuras/sintese_llm_vs_e4.png  (grafico de floresta da diferenca LLM - E4 no teste)
        resultados/tabelas/sintese_llm_vs_e4.{csv,md}
Nada aqui e escolhido: a figura apenas reune resultados ja calculados.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.comum import DIR_FIGURAS, DIR_RESULTADOS  # noqa: E402

# paleta categorica de referencia (dataviz), ordem fixa; formas distintas como codificacao secundaria
CLIN = [("Random Forest", "#2a78d6", "o"), ("XGBoost", "#eb6834", "s"), ("CatBoost", "#1baf7a", "D")]
LLMS = ["Gemma 2 9B", "Qwen2.5 7B", "Llama 3.1 8B", "Llama 3.2 3B"]
VIS = {"e3": "EfficientNet-B0", "convnext": "ConvNeXt-Tiny", "resnet50": "ResNet-50", "vitb16": "ViT-B/16",
       "dinov2": "DINOv2 ViT-S/14"}
TINTA, TINTA2, GRADE = "#0b0b0b", "#52514e", "#e6e5e0"


def main():
    d = pd.read_csv(DIR_RESULTADOS / "tabelas" / "sens_clinico.csv")
    fig, ax = plt.subplots(figsize=(8.2, 11))
    y, rotulos, ypos, separadores = 0, [], [], []
    for lk in LLMS:
        for vk, vnome in VIS.items():
            for k, (cn, cor, mk) in enumerate(CLIN):
                r = d[(d.LLM == lk) & (d.visual == vk) & (d.clinico == cn)]
                if not len(r):
                    continue
                r = r.iloc[0]
                yy = y + (k - 1) * 0.24
                ax.plot([r.dif_ic_inf, r.dif_ic_sup], [yy, yy], color=cor, lw=1.4, solid_capstyle="round")
                ax.plot(r.dif_llm_e4, yy, marker=mk, ms=6, color=cor, mec="white", mew=1.2, ls="none",
                        label=cn if (lk, vk) == (LLMS[0], "e3") else None)
            rotulos.append(f"{lk} + {vnome}")
            ypos.append(y)
            y += 1
        separadores.append(y - 0.5)
        y += 0.4
    ax.axvline(0, color=TINTA2, lw=1)
    for s in separadores[:-1]:
        ax.axhline(s + 0.2, color=GRADE, lw=1)
    ax.set_yticks(ypos, rotulos, fontsize=8, color=TINTA)
    ax.invert_yaxis()
    ax.set_xlabel("Diferenca de macro-F1 no teste: LLM - fusao simples E4 (mesmo agente clinico)\n"
                  "IC 95% por bootstrap pareado por paciente; a esquerda de 0 = LLM pior", fontsize=8.5, color=TINTA)
    ax.grid(axis="x", color=GRADE, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(title="Agente clinico", frameon=False, fontsize=8, title_fontsize=8, loc="upper left")
    ax.set_title("A integracao por LLM nao supera a fusao simples de forma reprodutivel\n"
                 "60 combinacoes (4 LLMs x 5 agentes visuais x 3 agentes clinicos), prompt P1_direto",
                 fontsize=9.5, loc="left", color=TINTA)
    fig.savefig(DIR_FIGURAS / "sintese_llm_vs_e4.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # tabela resumo (visao em tabela da figura + validacao cruzada)
    res = d.assign(melhor=d.dif_ic_inf > 0, pior=d.dif_ic_sup < 0).groupby("LLM").agg(
        combinacoes=("dif_llm_e4", "size"), dif_media=("dif_llm_e4", "mean"), dif_min=("dif_llm_e4", "min"),
        dif_max=("dif_llm_e4", "max"), llm_sig_melhor=("melhor", "sum"), llm_sig_pior=("pior", "sum"),
        llm_teste_medio=("llm_teste", "mean")).reindex(LLMS)
    res[["llm_sig_melhor", "llm_sig_pior"]] = res[["llm_sig_melhor", "llm_sig_pior"]].astype(int)
    res.to_csv(DIR_RESULTADOS / "tabelas" / "sintese_llm_vs_e4.csv")
    cv = pd.read_csv(DIR_RESULTADOS / "tabelas" / "d_cv.csv").set_index("chave")["macro_f1_agregado"]
    txt = ["# Sintese: LLM integradora x fusao simples (E4)\n",
           "## Divisao original (teste, 329 imagens): 5 agentes visuais x 3 agentes clinicos por LLM\n",
           res.round(3).astype(object).to_markdown(),
           "\n\n## Validacao cruzada por paciente (2.298 imagens; ver d_cv.md para os IC das diferencas)\n",
           "| Metodo | Macro-F1 agregado |", "|---|---:|"]
    txt += [f"| {k} | {v:.3f} |" for k, v in cv.sort_values(ascending=False).items()]
    (DIR_RESULTADOS / "tabelas" / "sintese_llm_vs_e4.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt[:3]))


if __name__ == "__main__":
    main()
