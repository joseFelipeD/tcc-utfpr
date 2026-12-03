"""Avaliacao final no CONJUNTO DE TESTE de todos os experimentos (E1-E5).

Execucao (raiz do TCC), somente apos todas as decisoes tomadas na validacao:
    .venv\\Scripts\\python scripts\\avaliacao_final.py

- Le as predicoes ja salvas em resultados/predicoes/*_teste.csv.
- Selecao das variantes de E4/E5 a reportar como "principal": maior macro-F1
  NA VALIDACAO (lido de resultados/metricas/*validacao.json). O teste nao
  participa de nenhuma escolha.
- Metricas por imagem (unidade principal) e por lesao (secundaria).
- IC 95% por bootstrap com reamostragem POR PACIENTE (2000 replicas, semente 42),
  e diferencas pareadas entre a arquitetura com LLM e as referencias.
- Saidas: resultados/metricas/teste/*.json, resultados/tabelas/*.{csv,md},
  resultados/figuras/*.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, f1_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.comum import (  # noqa: E402
    CLASSES, DIR_FIGURAS, DIR_METRICAS, DIR_PREDICOES, DIR_RESULTADOS, SEMENTE,
    info_ambiente, metricas_de_predicoes, salvar_json,
)

FAMILIAS_FIXAS = ("Agente isolado", "Complementar", "Multimodal tradicional")
DIR_TAB = DIR_RESULTADOS / "tabelas"
DIR_MT = DIR_METRICAS / "teste"
N_BOOT = 2000

# Paleta (referencia dataviz): azul para magnitude, tinta neutra para texto
AZUL, AZUL_CLARO, LARANJA = "#2a78d6", "#86b6ef", "#eb6834"
TINTA, TINTA2, SUPERFICIE = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA,
                     "xtick.color": TINTA2, "ytick.color": TINTA2, "figure.facecolor": "white",
                     "axes.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def jload(nome):
    p = DIR_METRICAS / nome
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def registrar_experimentos():
    exps = [
        dict(id="E1", rotulo="E1 Clinico (RF, base)", arq="e1_clinico_base", probs=True, familia="Agente isolado"),
        dict(id="E1b", rotulo="E1b Clinico (RF, estendido)*", arq="e1_clinico_estendido", probs=True, familia="Complementar"),
        dict(id="E2", rotulo="E2 Visual congelado", arq="e2_visual_congelado", probs=True, familia="Agente isolado"),
        dict(id="E3", rotulo="E3 Visual fine-tuning", arq="e3_visual_finetuning_s42", probs=True, familia="Agente isolado"),
        dict(id="E6", rotulo="E6 Fusao intermediaria CNN+metadados", arq="e6_fusao_intermediaria_s42", probs=True,
             familia="Multimodal tradicional"),
    ]
    e4 = jload("e4_fusao_validacao.json") or {}
    for vis in ("e2", "e3"):
        melhor = max((k for k in e4 if k.endswith(f"_{vis}") and not k.startswith("curva")),
                     key=lambda k: e4[k]["metricas_validacao"]["imagem"]["macro_f1"], default=None)
        for regra in ("media", "ponderada", "produto"):
            k = f"{regra}_{vis}"
            if k in e4:
                w = e4[k]["w_clinico"]
                exps.append(dict(id=f"E4-{regra}-{vis}", rotulo=f"E4 Fusao {regra}{'' if w is None else f' (w={w})'} + {vis.upper()}",
                                 arq=f"e4_{regra}_{vis}", probs=True, familia="Fusao simples",
                                 principal=(k == melhor)))
    # E5: variantes avaliadas na validacao; escolha da principal por familia
    # (1 estagio x 2 estagios estilo MoMA) e por agente visual.
    for vis in ("e2", "e3"):
        cand = {"LLM integradora": [], "LLM estilo MoMA": []}
        for p in sorted(DIR_METRICAS.glob(f"e5_llm_*_{vis}_validacao.json")):
            j = json.loads(p.read_text(encoding="utf-8"))
            if "lim" in j["tag"] or "semgram" in j["tag"]:
                continue
            fam = "LLM estilo MoMA" if "MoMA" in j["tag"] else "LLM integradora"
            cand[fam].append((j["metricas_validacao"]["imagem"]["macro_f1"], j["tag"]))
        for fam, lst in cand.items():
            if not lst:
                continue
            melhor = max(lst)[1]
            for _, tag in lst:
                if (DIR_PREDICOES / f"{tag}_teste.csv").exists():
                    exps.append(dict(id=tag.replace("e5_llm_", "E5-"), rotulo=f"E5 LLM {tag[7:]}",
                                     arq=tag, probs=False, familia=fam, principal=(tag == melhor)))
    return [e for e in exps if (DIR_PREDICOES / f"{e['arq']}_teste.csv").exists()]


def bootstrap(preds: dict, n=N_BOOT, semente=SEMENTE):
    """Reamostragem por paciente; mesmas replicas para todos os experimentos."""
    ref = next(iter(preds.values()))
    pacientes = ref["patient_id"].unique()
    idx_por_pac = ref.groupby("patient_id").indices
    rng = np.random.default_rng(semente)
    res = {k: {"macro_f1": [], "bacc": []} for k in preds}
    for _ in range(n):
        amostra = rng.choice(pacientes, len(pacientes), replace=True)
        idx = np.concatenate([idx_por_pac[p] for p in amostra])
        for k, p in preds.items():
            yt, yp = p["y_true"].values[idx], p["pred"].values[idx]
            res[k]["macro_f1"].append(f1_score(yt, yp, labels=CLASSES, average="macro", zero_division=0))
            res[k]["bacc"].append(balanced_accuracy_score(yt, yp))
    return {k: {m: np.array(v) for m, v in d.items()} for k, d in res.items()}


def fig_barras(df):
    d = df.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(d) + 1))
    y = np.arange(len(d))
    cores = [AZUL if pr else AZUL_CLARO for pr in d["principal"]]
    ax.barh(y, d["macro_f1"], color=cores, height=0.6, edgecolor="white", linewidth=2)
    ax.errorbar(d["macro_f1"], y, xerr=[d["macro_f1"] - d["ic_inf"], d["ic_sup"] - d["macro_f1"]],
                fmt="none", ecolor=TINTA2, elinewidth=1, capsize=3)
    for yi, v in zip(y, d["macro_f1"]):
        ax.text(0.01, yi, f"{v:.3f}", va="center", ha="left", color="white", fontsize=8, fontweight="bold")
    ax.set_yticks(y, d["rotulo"])
    ax.set_xlabel("Macro-F1 no teste (por imagem) - IC 95% bootstrap por paciente")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Comparacao dos experimentos (azul escuro = variante escolhida na validacao)",
                 fontsize=10, color=TINTA, loc="left")
    fig.savefig(DIR_FIGURAS / "teste_macro_f1_experimentos.png")
    plt.close(fig)


def fig_heatmap_f1(df):
    d = df[df["principal"]]
    M = d[[f"f1_{c}" for c in CLASSES]].values
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(d) + 1.2))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] > 0.6 else TINTA, fontsize=9)
    ax.set_xticks(range(6), CLASSES)
    ax.set_yticks(range(len(d)), d["rotulo"])
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03, label="F1")
    ax.set_title("F1 por classe no teste (por imagem)", fontsize=10, loc="left")
    fig.savefig(DIR_FIGURAS / "teste_f1_por_classe.png")
    plt.close(fig)


def fig_confusao(nome, rotulo, cm):
    cm = np.array(cm)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=7.5,
                    color="white" if norm[i, j] > 0.55 else TINTA)
    ax.set_xticks(range(6), CLASSES)
    ax.set_yticks(range(6), CLASSES)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Verdadeiro")
    ax.spines[:].set_visible(False)
    ax.set_title(rotulo, fontsize=9, loc="left")
    fig.savefig(DIR_FIGURAS / f"confusao_teste_{nome}.png")
    plt.close(fig)


def fig_custo(df):
    d = df[df["principal"] & df["inferencia_ms_img"].notna()]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(d["inferencia_ms_img"], d["macro_f1"], s=60, color=AZUL, edgecolor="white", linewidth=2, zorder=3)
    for _, r in d.iterrows():
        ax.annotate(r["id"], (r["inferencia_ms_img"], r["macro_f1"]), xytext=(6, 4),
                    textcoords="offset points", fontsize=8, color=TINTA)
    ax.set_xscale("log")
    ax.set_xlabel("Tempo de inferencia por imagem (ms, escala log; pipeline completo)")
    ax.set_ylabel("Macro-F1 no teste")
    ax.grid(color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Desempenho x custo computacional", fontsize=10, loc="left")
    fig.savefig(DIR_FIGURAS / "teste_desempenho_vs_custo.png")
    plt.close(fig)


def fig_curva_e3():
    p = DIR_METRICAS / "e3_historico_s42.csv"
    if not p.exists():
        return
    h = pd.read_csv(p)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    axs[0].plot(h["epoca"], h["perda_treino"], color=AZUL, lw=2)
    axs[0].set_title("Perda de treino", fontsize=10, loc="left")
    axs[1].plot(h["epoca"], h["val_macro_f1"], color=AZUL, lw=2)
    b = h["val_macro_f1"].idxmax()
    axs[1].scatter(h.loc[b, "epoca"], h.loc[b, "val_macro_f1"], s=50, color=LARANJA, zorder=3,
                   edgecolor="white", linewidth=2)
    axs[1].annotate(f"melhor epoca {int(h.loc[b, 'epoca'])}", (h.loc[b, "epoca"], h.loc[b, "val_macro_f1"]),
                    xytext=(-70, 8), textcoords="offset points", fontsize=8)
    axs[1].set_title("Macro-F1 na validacao", fontsize=10, loc="left")
    for a in axs:
        a.set_xlabel("Epoca")
        a.axvline(2.5, color=TINTA2, lw=0.8, ls="--")
        a.grid(color="#e6e5e0", linewidth=0.8)
    fig.savefig(DIR_FIGURAS / "e3_curvas_treinamento.png")
    plt.close(fig)


def custos():
    """Tempo de inferencia por imagem (ms) e treino (s) por experimento."""
    e1 = jload("e1_clinico_base_validacao.json")
    e1b = jload("e1_clinico_estendido_validacao.json")
    e2 = jload("e2_visual_congelado_validacao.json")
    e3 = jload("e3_visual_finetuning_s42_validacao.json")
    c = {
        "E1": (e1["tempo_inferencia_por_imagem_ms"], e1["tempo_treino_s"], None),
        "E1b": (e1b["tempo_inferencia_por_imagem_ms"], e1b["tempo_treino_s"], None),
        "E2": (e2["tempo_extracao_por_imagem_ms"], e2["tempo_treino_total_s"], e2["memoria_gpu_pico_mib_extracao"]),
        "E3": (e3["tempo_inferencia_por_imagem_ms_lote64"], e3["tempo_treino_total_s"], e3["memoria_gpu_pico_mib_treino"]),
    }
    e6 = jload("e6_fusao_intermediaria_s42_validacao.json")
    if e6:
        c["E6"] = (e6["tempo_inferencia_por_imagem_ms_lote64"], e6["tempo_treino_total_s"], e6["memoria_gpu_pico_mib_treino"])
    return c


def complexidade(eid: str, arq: str) -> dict:
    """Aspectos de custo listados no projeto (TCC 1): n. de modelos, GPU, servicos externos."""
    vis_e2 = eid.endswith("e2") or "_e2" in arq
    n_vis = 2 if vis_e2 else 1  # E2 = CNN congelada + regressao logistica
    if eid in ("E1", "E1b"):
        n, gpu = 1, "nao"
    elif eid == "E2":
        n, gpu = 2, "sim (extracao)"
    elif eid in ("E3", "E6"):
        n, gpu = 1, "sim"
    elif eid.startswith("E4"):
        n, gpu = 1 + n_vis, "sim (agente visual)"
    elif "MoMA" in eid:
        n, gpu = 1 + n_vis + 1, "sim (CNN e LLM, 2 chamadas por caso)"
    else:  # E5
        n, gpu = 1 + n_vis + 1, "sim (CNN e LLM, 1 chamada por caso)"
    return {"n_modelos": n, "usa_gpu": gpu, "servicos_externos": "nenhum (execucao local)"}


def main():
    for d in (DIR_TAB, DIR_MT, DIR_FIGURAS):
        d.mkdir(parents=True, exist_ok=True)
    exps = registrar_experimentos()
    preds = {e["id"]: pd.read_csv(DIR_PREDICOES / f"{e['arq']}_teste.csv") for e in exps}
    ordem = preds[exps[0]["id"]]["img_id"].values
    for k in preds:  # mesma ordem e mesmos registros
        preds[k] = preds[k].set_index("img_id").loc[ordem].reset_index()
        assert len(preds[k]) == 329
    boot = bootstrap(preds)
    c = custos()

    linhas, linhas_les = [], []
    for e in exps:
        m = metricas_de_predicoes(preds[e["id"]], com_probs=e["probs"])
        extra = {}
        if e["id"].startswith("E5"):
            j = jload(f"{e['arq']}_teste.json")
            extra = {"n_invalidas": j["n_invalidas"], "latencia_llm_ms": 1000 * j["latencia_media_s"]}
        salvar_json({"experimento": e, "metricas_teste": m, **extra}, DIR_MT / f"{e['id']}.json")
        b = boot[e["id"]]["macro_f1"]
        mi = m["imagem"]
        # custo de inferencia do pipeline completo por imagem
        inf, treino, mem = c.get(e["id"], (None, None, None))
        if e["id"].startswith("E4") or e["id"].startswith("E5"):
            vis = "E3" if e["id"].endswith("e3") or "_e3" in e["arq"] else "E2"
            inf = c["E1"][0] + c[vis][0] + extra.get("latencia_llm_ms", 0)
            treino = c["E1"][1] + c[vis][1]
            mem = c[vis][2]
        e["principal"] = e.get("principal", e["familia"] in FAMILIAS_FIXAS)
        linhas.append({
            "id": e["id"], "rotulo": e["rotulo"], "familia": e["familia"],
            "principal": e["principal"], **complexidade(e["id"], e["arq"]),
            "acuracia": mi["acuracia"], "acuracia_balanceada": mi["acuracia_balanceada"],
            "macro_f1": mi["macro_f1"], "ic_inf": np.percentile(b, 2.5), "ic_sup": np.percentile(b, 97.5),
            "auroc_macro": mi.get("auroc_macro_ovr"),
            **{f"f1_{cl}": mi["por_classe"][cl]["f1"] for cl in CLASSES},
            **{f"rec_{cl}": mi["por_classe"][cl]["revocacao"] for cl in CLASSES},
            **{f"prec_{cl}": mi["por_classe"][cl]["precisao"] for cl in CLASSES},
            "inferencia_ms_img": inf, "treino_s": treino, "gpu_pico_mib": mem,
            "invalidas_llm": extra.get("n_invalidas"),
        })
        ml = m["lesao"]
        linhas_les.append({"id": e["id"], "rotulo": e["rotulo"], "n_lesoes": ml["n"],
                           "acuracia": ml["acuracia"], "acuracia_balanceada": ml["acuracia_balanceada"],
                           "macro_f1": ml["macro_f1"], "auroc_macro": ml.get("auroc_macro_ovr"),
                           **{f"f1_{cl}": ml["por_classe"][cl]["f1"] for cl in CLASSES}})
        if e["principal"] and e["id"] != "E1b":
            fig_confusao(e["id"], f"{e['rotulo']} - teste (n=329)", mi["matriz_confusao"])

    df = pd.DataFrame(linhas)
    dl = pd.DataFrame(linhas_les)
    df.to_csv(DIR_TAB / "teste_por_imagem.csv", index=False)
    dl.to_csv(DIR_TAB / "teste_por_lesao.csv", index=False)

    # diferencas pareadas (bootstrap) entre E5 principal e referencias
    comp = []
    principais = df[df["principal"]]
    for _, r5 in principais[principais["familia"].isin(["LLM integradora", "LLM estilo MoMA"])].iterrows():
        vis = "e3" if r5["id"].endswith("e3") else "e2"
        refs = ["E1", vis.upper()] + (["E6"] if "E6" in boot else []) + list(
            principais[(principais["familia"] == "Fusao simples") & principais["id"].str.endswith(vis)]["id"])
        if r5["familia"] == "LLM estilo MoMA":  # MoMA (2 estagios) x E5 de 1 estagio
            refs += list(principais[(principais["familia"] == "LLM integradora") & principais["id"].str.endswith(vis)]["id"])
        for ref in refs:
            dif = boot[r5["id"]]["macro_f1"] - boot[ref]["macro_f1"]
            comp.append({"comparacao": f"{r5['id']} - {ref}",
                         "dif_macro_f1": float(df.set_index("id").loc[r5["id"], "macro_f1"] - df.set_index("id").loc[ref, "macro_f1"]),
                         "ic95_inf": np.percentile(dif, 2.5), "ic95_sup": np.percentile(dif, 97.5),
                         "p_bootstrap_dif<=0": float((dif <= 0).mean())})
    for vis in ("E2", "E3"):
        ids4 = principais[(principais["familia"] == "Fusao simples") & principais["id"].str.endswith(vis.lower())]["id"]
        for ref in ["E1", vis] + (["E6"] if "E6" in boot else []):
            for i4 in ids4:
                dif = boot[i4]["macro_f1"] - boot[ref]["macro_f1"]
                comp.append({"comparacao": f"{i4} - {ref}",
                             "dif_macro_f1": float(df.set_index("id").loc[i4, "macro_f1"] - df.set_index("id").loc[ref, "macro_f1"]),
                             "ic95_inf": np.percentile(dif, 2.5), "ic95_sup": np.percentile(dif, 97.5),
                             "p_bootstrap_dif<=0": float((dif <= 0).mean())})
    dif3 = boot["E3"]["macro_f1"] - boot["E2"]["macro_f1"]
    comp.append({"comparacao": "E3 - E2", "dif_macro_f1": float(df.set_index("id").loc["E3", "macro_f1"] - df.set_index("id").loc["E2", "macro_f1"]),
                 "ic95_inf": np.percentile(dif3, 2.5), "ic95_sup": np.percentile(dif3, 97.5),
                 "p_bootstrap_dif<=0": float((dif3 <= 0).mean())})
    dc = pd.DataFrame(comp)
    dc.to_csv(DIR_TAB / "teste_comparacoes_pareadas.csv", index=False)

    # Tabelas em Markdown para o texto
    def md(d, cols, fmt):
        cab = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
        return cab + "".join("| " + " | ".join(fmt(r[cl]) for cl in cols) + " |\n" for _, r in d.iterrows())

    f3 = lambda v: (f"{v:.3f}" if isinstance(v, (float, np.floating)) and not pd.isna(v) else ("-" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)))  # noqa: E731
    dd = df.copy()
    dd["IC95 macro-F1"] = [f"[{a:.3f}; {b:.3f}]" for a, b in zip(dd["ic_inf"], dd["ic_sup"])]
    txt = "# Resultados no conjunto de teste (329 imagens, 197 pacientes)\n\n"
    txt += "Variantes marcadas com `principal=True` foram escolhidas pela validacao.\n\n## Por imagem\n\n"
    txt += md(dd, ["id", "rotulo", "principal", "acuracia", "acuracia_balanceada", "macro_f1", "IC95 macro-F1", "auroc_macro"], f3)
    txt += "\n## F1 por classe (por imagem)\n\n" + md(dd, ["id"] + [f"f1_{c}" for c in CLASSES], f3)
    txt += "\n## Revocacao por classe (por imagem)\n\n" + md(dd, ["id"] + [f"rec_{c}" for c in CLASSES], f3)
    txt += "\n## Precisao por classe (por imagem)\n\n" + md(dd, ["id"] + [f"prec_{c}" for c in CLASSES], f3)
    txt += f"\n## Por lesao ({dl['n_lesoes'].iloc[0]} lesoes; media das probabilidades ou voto majoritario no E5)\n\n"
    txt += md(dl, ["id", "acuracia", "acuracia_balanceada", "macro_f1", "auroc_macro"] + [f"f1_{c}" for c in CLASSES], f3)
    txt += ("\n## Custo computacional\n\ninferencia_ms_img = pipeline completo por imagem (soma dos agentes; "
            "no E5 inclui a latencia media da LLM, sem as pausas termicas). treino_s = soma dos treinos dos "
            "componentes. gpu_pico_mib = pico do PyTorch no treino/extracao; a LLM ocupa ~5,2 GB adicionais (NVML).\n\n")
    txt += md(dd, ["id", "n_modelos", "usa_gpu", "servicos_externos", "inferencia_ms_img", "treino_s",
                   "gpu_pico_mib", "invalidas_llm"], f3)
    txt += "\n## Diferencas pareadas de macro-F1 (bootstrap por paciente)\n\n" + md(dc, list(dc.columns), f3)
    txt += "\n*E1b usa variaveis cuja ausencia so ocorre em lesoes nao biopsiadas (proxy de `biopsed`); apenas complementar.\n"
    (DIR_TAB / "resultados_teste.md").write_text(txt, encoding="utf-8")

    fig_barras(df)
    fig_heatmap_f1(df)
    fig_custo(df)
    fig_curva_e3()
    salvar_json({"n_bootstrap": N_BOOT, "semente": SEMENTE, "ambiente": info_ambiente()},
                DIR_MT / "_execucao.json")
    print(df[["id", "principal", "acuracia", "acuracia_balanceada", "macro_f1", "ic_inf", "ic_sup", "auroc_macro"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print(dc.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
