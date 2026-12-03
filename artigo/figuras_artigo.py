"""Figuras do artigo (rótulos em português), geradas a partir dos resultados já salvos.

Execução (raiz do TCC):  .venv\\Scripts\\python artigo\\figuras_artigo.py
Lê apenas arquivos de resultados/ (nada é recalculado nem alterado) e grava PDFs
vetoriais em artigo/figuras/. Paleta categórica de referência (azul, laranja,
água), validada para daltonismo; formas distintas como codificação secundária.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
TAB = RAIZ / "resultados" / "tabelas"
SAIDA = Path(__file__).resolve().parent / "figuras"

AZUL, AZUL_CLARO, LARANJA, AGUA = "#2a78d6", "#86b6ef", "#eb6834", "#1baf7a"
TINTA, TINTA2, GRADE = "#0b0b0b", "#52514e", "#e6e5e0"
COL = 3.0    # largura de uma coluna (pol.; 7,65 cm)
LARGA = 6.3  # largura das duas colunas (pol.)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": TINTA2,
    "axes.labelcolor": TINTA, "xtick.color": TINTA2, "ytick.color": TINTA2,
    "pdf.fonttype": 42, "axes.unicode_minus": True,
})


def virgula(x, casas=2):
    """Número com vírgula decimal e sinal de menos tipográfico."""
    s = f"{x:.{casas}f}".replace(".", ",")
    return s.replace("-", "−")


def eixo_virgula(ax, eixo="y", casas=1):
    fmt = FuncFormatter(lambda v, _: virgula(v, casas))
    (ax.yaxis if eixo == "y" else ax.xaxis).set_major_formatter(fmt)


def limpar(ax, grade="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grade, color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)


def salvar(fig, nome):
    fig.savefig(SAIDA / nome, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- E7 backbones
def fig_backbones():
    d = pd.read_csv(TAB / "e7_backbones.csv")
    ordem = ["EfficientNet-B0", "ResNet-50", "ConvNeXt-Tiny", "ViT-B/16", "DINOv2 ViT-S/14"]
    rot = ["Efficient-\nNet-B0", "ResNet-\n50", "ConvNeXt-\nTiny", "ViT-\nB/16", "DINOv2\nViT-S/14"]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    larg = 0.38
    for k, (estr, cor, nome) in enumerate((("congelado", AZUL_CLARO, "Congelado + regressão logística"),
                                           ("ft", AZUL, "Ajuste fino (média de 3 sementes)"))):
        sub = d[d.estrategia == estr].set_index("nome").loc[ordem]
        xs = [i + (k - 0.5) * larg for i in range(len(ordem))]
        ax.bar(xs, sub.teste_macro_f1, width=larg, color=cor, label=nome, edgecolor="white", linewidth=1)
        if estr == "ft":
            ax.errorbar(xs, sub.teste_macro_f1, yerr=sub.teste_macro_f1_dp, fmt="none", ecolor=TINTA2,
                        elinewidth=0.8, capsize=2)
        for x, v in zip(xs, sub.teste_macro_f1):
            ax.text(x, 0.02, virgula(v), ha="center", va="bottom", fontsize=7, color="white", rotation=90)
    ax.set_xticks(range(len(ordem)), rot, fontsize=7.5)
    ax.set_ylabel("Macro-F1 no teste")
    ax.set_ylim(0, 0.95)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    eixo_virgula(ax)
    limpar(ax)
    ax.legend(frameon=False, loc="upper left", ncol=1, borderaxespad=0.1)
    salvar(fig, "fig_backbones.pdf")


# --------------------------------------------------------- validação cruzada
def fig_cv():
    d = pd.read_csv(TAB / "d_cv.csv").set_index("chave")
    nomes = {
        "e4_produto_convnext": "Fusão produto + ConvNeXt", "e4_media_convnext": "Fusão média + ConvNeXt",
        "llm_gemma2_9b_convnext": "LLM Gemma 2 9B + ConvNeXt",
        "e4_produto_effnet": "Fusão produto + EfficientNet", "e4_media_effnet": "Fusão média + EfficientNet",
        "e4_ponderada_convnext": "Fusão ponderada + ConvNeXt",
        "e4_ponderada_effnet": "Fusão ponderada + EfficientNet",
        "llm_llama31_8b_effnet": "LLM Llama 3.1 8B + EfficientNet",
        "convnext": "Visual ConvNeXt-Tiny", "effnet": "Visual EfficientNet-B0",
        "clinico": "Clínico (Random Forest)",
    }
    fam = lambda k: ("Fusão simples" if k.startswith("e4_") else  # noqa: E731
                     "LLM integradora" if k.startswith("llm_") else "Agente isolado")
    cores = {"Agente isolado": AZUL_CLARO, "Fusão simples": AZUL, "LLM integradora": LARANJA}
    d = d.loc[list(nomes)].sort_values("macro_f1_agregado")
    fig, ax = plt.subplots(figsize=(COL * 0.62, 3.3))
    ys = range(len(d))
    ax.barh(list(ys), d.macro_f1_agregado, color=[cores[fam(k)] for k in d.index], height=0.65,
            edgecolor="white", linewidth=1)
    ax.errorbar(d.macro_f1_agregado, list(ys), xerr=[d.macro_f1_agregado - d.ic_inf, d.ic_sup - d.macro_f1_agregado],
                fmt="none", ecolor=TINTA2, elinewidth=0.8, capsize=2)
    for y, v in zip(ys, d.macro_f1_agregado):
        ax.text(0.01, y, virgula(v, 3), va="center", ha="left", fontsize=7.5, color="white", fontweight="bold")
    ax.set_yticks(list(ys), [nomes[k] for k in d.index])
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Macro-F1 agregado (2.298 imagens)")
    eixo_virgula(ax, "x")
    limpar(ax, "x")
    alcas = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cores.values()]
    ax.legend(alcas, list(cores), frameon=False, loc="lower right", bbox_to_anchor=(1.02, 1.0), ncol=2,
              handlelength=1.0, columnspacing=0.8)
    salvar(fig, "fig_validacao_cruzada.pdf")


# ------------------------------------------------- sensibilidade (60 diferenças)
def fig_sens():
    d = pd.read_csv(TAB / "sens_clinico.csv")
    clin = [("Random Forest", AZUL, "o"), ("XGBoost", LARANJA, "s"), ("CatBoost", AGUA, "D")]
    vis = {"e3": "EfficientNet-B0", "convnext": "ConvNeXt-Tiny", "resnet50": "ResNet-50",
           "vitb16": "ViT-B/16", "dinov2": "DINOv2 ViT-S/14"}
    paineis = [["Gemma 2 9B", "Qwen2.5 7B"], ["Llama 3.1 8B", "Llama 3.2 3B"]]
    fig, eixos = plt.subplots(1, 2, figsize=(LARGA, 3.9), sharex=True)
    for ax, llms in zip(eixos, paineis):
        y, ticks, rots, seps = 0, [], [], []
        for lk in llms:
            for vk, vn in vis.items():
                for k, (cn, cor, mk) in enumerate(clin):
                    r = d[(d.LLM == lk) & (d.visual == vk) & (d.clinico == cn)].iloc[0]
                    yy = y + (k - 1) * 0.25
                    ax.plot([r.dif_ic_inf, r.dif_ic_sup], [yy, yy], color=cor, lw=1.1, solid_capstyle="round")
                    ax.plot(r.dif_llm_e4, yy, marker=mk, ms=4.2, color=cor, mec="white", mew=0.6, ls="none",
                            label=cn if (lk, vk) == ("Gemma 2 9B", "e3") else None)
                ticks.append(y)
                rots.append(f"{lk} + {vn}")
                y += 1
            seps.append(y - 0.5)
            y += 0.4
        ax.axvline(0, color=TINTA2, lw=0.8)
        ax.axhline(seps[0] + 0.2, color=GRADE, lw=0.8)
        ax.set_yticks(ticks, rots, fontsize=7.5)
        ax.invert_yaxis()
        limpar(ax, "x")
        eixo_virgula(ax, "x")
        ax.set_xlabel("Diferença de macro-F1 no teste (LLM − fusão simples)")
    alcas, nomes = eixos[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.94))
    fig.legend(alcas, nomes, title="Agente clínico:", frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.55, 1.0), title_fontsize=7, alignment="left")
    leg = fig.legends[0]
    leg._legend_box.align = "left"
    salvar(fig, "fig_sensibilidade.pdf")


# ------------------------------------------------------------ custo × desempenho
def fig_custo():
    t = pd.read_csv(TAB / "teste_por_imagem.csv").set_index("id")
    b = pd.read_csv(TAB / "b_grade_llm.csv")
    b = b[b.visual == "e3"].set_index("LLM")
    e8 = json.loads((RAIZ / "resultados" / "metricas" / "e8_vlm_qwen25vl7b_teste.json").read_text(encoding="utf-8"))
    sem, com, vlm = "Sem LLM", "Com LLM", "Visão e linguagem"
    pts = [  # (rótulo, ms por imagem, macro-F1, família, deslocamento do rótulo em pontos)
        ("Clínico (E1)", t.loc["E1", "inferencia_ms_img"], t.loc["E1", "macro_f1"], sem, (4, -2)),
        ("Visual congelado (E2)", t.loc["E2", "inferencia_ms_img"], t.loc["E2", "macro_f1"], sem, (4, -2)),
        ("Visual com ajuste fino (E3)", t.loc["E3", "inferencia_ms_img"], t.loc["E3", "macro_f1"], sem, (4, -1)),
        ("Fusão intermediária (E6)", t.loc["E6", "inferencia_ms_img"], t.loc["E6", "macro_f1"], sem, (4, -6)),
        ("Fusão simples (E4)", t.loc["E4-ponderada-e3", "inferencia_ms_img"], t.loc["E4-ponderada-e3", "macro_f1"],
         sem, (4, 1)),
        ("Gemma 2 9B", b.loc["Gemma 2 9B", "latencia_s"] * 1000, b.loc["Gemma 2 9B", "teste_macro_f1"], com, (4, 2)),
        ("Qwen2.5 7B", b.loc["Qwen2.5 7B", "latencia_s"] * 1000, b.loc["Qwen2.5 7B", "teste_macro_f1"], com, (4, -3)),
        ("Llama 3.1 8B (E5)", b.loc["Llama 3.1 8B", "latencia_s"] * 1000, b.loc["Llama 3.1 8B", "teste_macro_f1"],
         com, (4, -1)),
        ("Llama 3.2 3B", b.loc["Llama 3.2 3B", "latencia_s"] * 1000, b.loc["Llama 3.2 3B", "teste_macro_f1"],
         com, (-4, -2)),
        ("Dois estágios (E5-MoMA)", t.loc["E5-MoMA_M2_e3", "inferencia_ms_img"], t.loc["E5-MoMA_M2_e3", "macro_f1"],
         com, (-4, -7)),
        ("Qwen2.5-VL-7B (E8)", e8["latencia_media_s"] * 1000, e8_macro(), vlm, (-4, -2)),
    ]
    cores = {sem: AZUL, com: LARANJA, vlm: AGUA}
    formas = {sem: "o", com: "s", vlm: "D"}
    fig, ax = plt.subplots(figsize=(COL, 3.4))
    for rot, x, y, f, (dx, dy) in pts:
        ax.plot(x, y, marker=formas[f], ms=4.5, color=cores[f], mec="white", mew=0.6, ls="none")
        ax.annotate(rot, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, color=TINTA,
                    ha="left" if dx > 0 else "right", va="center")
    for f in cores:
        ax.plot([], [], marker=formas[f], ms=4.5, color=cores[f], ls="none", label=f)
    ax.set_xscale("log")
    ax.set_xlim(0.12, 30000)
    marcas = [0.1, 1, 10, 100, 1000, 10000]
    ax.xaxis.set_major_locator(FixedLocator(marcas))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {0.1: "0,1", 1: "1", 10: "10", 100: "100",
                                                             1000: "1.000", 10000: "10.000"}.get(v, "")))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_ylim(0.25, 0.76)
    eixo_virgula(ax, "y", 2)
    ax.set_xlabel("Tempo de inferência por imagem (ms, escala logarítmica)")
    ax.set_ylabel("Macro-F1 no teste")
    limpar(ax, "both")
    # legenda acima da área do gráfico, para não se confundir com os pontos
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, handletextpad=0.2,
              columnspacing=0.9, borderaxespad=0.0)
    salvar(fig, "fig_custo.pdf")


def e8_macro():
    from sklearn.metrics import f1_score
    p = pd.read_csv(RAIZ / "resultados" / "predicoes" / "e8_vlm_qwen25vl7b_teste.csv")
    return f1_score(p.y_true, p.pred, labels=["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"], average="macro",
                    zero_division=0)


if __name__ == "__main__":
    fig_backbones()
    fig_cv()
    fig_sens()
    fig_custo()
    print("ok:", sorted(p.name for p in SAIDA.glob("fig_*.pdf")))
