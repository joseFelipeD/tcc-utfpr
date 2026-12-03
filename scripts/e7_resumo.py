"""Resumo do E7: backbones visuais x estrategia (congelado / fine-tuning).

Execucao: .venv\\Scripts\\python scripts\\e7_resumo.py

Inclui a EfficientNet-B0 a partir dos arquivos de E2 (congelado) e E3
(fine-tuning). Para o fine-tuning, media e desvio-padrao das sementes 42/7/123.
A ORDENACAO e a escolha dos agentes que seguem para as etapas com LLM usam
apenas a VALIDACAO (coluna val_macro_f1); as colunas de teste sao relatadas.
Saidas: resultados/tabelas/e7_backbones.csv, e7_backbones_por_semente.csv, e7_backbones.md
        resultados/figuras/e7_backbones_macro_f1.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.backbones import BACKBONES  # noqa: E402
from agentes.comum import DIR_FIGURAS, DIR_METRICAS, DIR_PREDICOES, DIR_RESULTADOS, metricas_de_predicoes  # noqa: E402

NOMES = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50", "convnext_tiny": "ConvNeXt-Tiny",
         "vit_b_16": "ViT-B/16", "dinov2_vits14": "DINOv2 ViT-S/14"}
PARAMS_M = {"efficientnet_b0": 4.0, "resnet50": 23.5, "convnext_tiny": 27.8, "vit_b_16": 85.8, "dinov2_vits14": 21.6}


def arquivos(bb, estr):
    """Lista de (tag_predicao, json_metricas) para um backbone/estrategia."""
    if bb == "efficientnet_b0":
        if estr == "congelado":
            return [("e2_visual_congelado", "e2_visual_congelado_validacao.json")]
        return [(f"e3_visual_finetuning_s{s}", f"e3_visual_finetuning_s{s}_validacao.json") for s in (42, 7, 123)]
    if estr == "congelado":
        return [(f"v_{bb}_congelado", f"v_{bb}_congelado_validacao.json")]
    return [(f"v_{bb}_ft_s{s}", f"v_{bb}_ft_s{s}_validacao.json") for s in (42, 7, 123)]


def main():
    linhas = []
    for bb in BACKBONES:
        for estr in ("congelado", "ft"):
            for tag, js in arquivos(bb, estr):
                if not (DIR_PREDICOES / f"{tag}_teste.csv").exists():
                    continue
                j = json.loads((DIR_METRICAS / js).read_text(encoding="utf-8"))
                mv = metricas_de_predicoes(pd.read_csv(DIR_PREDICOES / f"{tag}_validacao.csv"))["imagem"]
                mt = metricas_de_predicoes(pd.read_csv(DIR_PREDICOES / f"{tag}_teste.csv"))["imagem"]
                inf = (j.get("tempo_inferencia_por_imagem_ms_lote32") or j.get("tempo_inferencia_por_imagem_ms_lote64")
                       or j.get("tempo_inferencia_por_imagem_ms") or j.get("tempo_extracao_por_imagem_ms"))
                mem = j.get("memoria_gpu_pico_mib_treino") or j.get("memoria_gpu_pico_mib") or j.get("memoria_gpu_pico_mib_extracao")
                linhas.append({"backbone": bb, "nome": NOMES[bb], "estrategia": estr, "tag": tag,
                               "semente": j.get("semente", 42), "val_macro_f1": mv["macro_f1"],
                               "val_bacc": mv["acuracia_balanceada"], "val_auroc": mv["auroc_macro_ovr"],
                               "teste_macro_f1": mt["macro_f1"], "teste_bacc": mt["acuracia_balanceada"],
                               "teste_auroc": mt["auroc_macro_ovr"], "teste_f1_SCC": mt["por_classe"]["SCC"]["f1"],
                               "teste_f1_MEL": mt["por_classe"]["MEL"]["f1"], "treino_s": j.get("tempo_treino_total_s"),
                               "inferencia_ms_img": inf, "gpu_pico_mib": mem, "params_M": PARAMS_M[bb],
                               "melhor_epoca": j.get("melhor_epoca")})
    df = pd.DataFrame(linhas)
    out = DIR_RESULTADOS / "tabelas"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "e7_backbones_por_semente.csv", index=False)
    met = ["val_macro_f1", "val_bacc", "val_auroc", "teste_macro_f1", "teste_bacc", "teste_auroc", "teste_f1_SCC",
           "teste_f1_MEL", "treino_s", "inferencia_ms_img", "gpu_pico_mib"]
    g = df.groupby(["backbone", "nome", "estrategia"])
    res = g[met].mean()
    for c in ("val_macro_f1", "teste_macro_f1", "teste_auroc"):
        res[f"{c}_dp"] = g[c].std()
    res["n_sementes"] = g.size()
    res["params_M"] = g["params_M"].first()
    res = res.reset_index().sort_values("val_macro_f1", ascending=False)
    res.to_csv(out / "e7_backbones.csv", index=False)

    def fmt(m, s):
        return f"{m:.3f}" if pd.isna(s) else f"{m:.3f} ± {s:.3f}"
    txt = ["# E7: backbones visuais pre-treinados (ordenado pelo macro-F1 de VALIDACAO)\n",
           "Fine-tuning: media ± desvio-padrao de 3 sementes (42, 7, 123). Congelado: execucao unica (deterministica).\n",
           "| Backbone | Estrategia | Param. (M) | Macro-F1 val | Macro-F1 teste | AUROC teste | F1 SCC teste | F1 MEL teste | Treino (s) | Inferencia (ms/img) | Pico GPU (MiB) |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in res.iterrows():
        txt.append(f"| {r['nome']} | {'fine-tuning' if r['estrategia'] == 'ft' else 'congelado'} | {r['params_M']:.1f} | "
                   f"{fmt(r['val_macro_f1'], r['val_macro_f1_dp'])} | {fmt(r['teste_macro_f1'], r['teste_macro_f1_dp'])} | "
                   f"{fmt(r['teste_auroc'], r['teste_auroc_dp'])} | {r['teste_f1_SCC']:.2f} | {r['teste_f1_MEL']:.2f} | "
                   f"{r['treino_s']:.0f} | {r['inferencia_ms_img']:.2f} | {r['gpu_pico_mib']:.0f} |")
    (out / "e7_backbones.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))

    # figura: macro-F1 de teste por backbone, congelado x fine-tuning (barras agrupadas, IC = dp sementes)
    ordem = [b for b in BACKBONES if b in set(res["backbone"])]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(ordem)); w = 0.38
    for k, (estr, cor, rot) in enumerate((("congelado", "#86b6ef", "Congelado + reg. logistica"),
                                          ("ft", "#2a78d6", "Fine-tuning (media de 3 sementes)"))):
        sub = res[res["estrategia"] == estr].set_index("backbone").reindex(ordem)
        ax.bar(x + (k - 0.5) * w, sub["teste_macro_f1"], w, color=cor, label=rot, edgecolor="white", linewidth=2,
               yerr=sub["teste_macro_f1_dp"].fillna(0), ecolor="#52514e", capsize=3)
        for xi, v in zip(x + (k - 0.5) * w, sub["teste_macro_f1"]):
            if not pd.isna(v):
                ax.text(xi, 0.02, f"{v:.2f}", ha="center", va="bottom", color="white", fontsize=8, fontweight="bold")
    ax.set_xticks(x, [NOMES[b] for b in ordem])
    ax.set_ylabel("Macro-F1 no teste")
    ax.set_ylim(0, 0.85)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color="#e6e5e0"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Agentes visuais: backbone x estrategia (teste, por imagem)", fontsize=10, loc="left")
    fig.savefig(DIR_FIGURAS / "e7_backbones_macro_f1.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
