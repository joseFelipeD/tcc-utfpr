"""Analise de sensibilidade ao agente clinico (RF x XGBoost x CatBoost).

Execucao: .venv\\Scripts\\python scripts\\analise_sens_clinico.py
Para cada agente clinico, cada LLM (P1_direto) e cada agente visual (FT s42):
- macro-F1 da LLM na validacao e no teste;
- fusao simples E4 recalculada com o MESMO agente clinico, com a regra (media / ponderada com
  w em {0,...,1} / produto) escolhida pelo macro-F1 na VALIDACAO;
- diferenca LLM - E4 no teste com IC 95% (bootstrap pareado por paciente, 2000 replicas).
Pergunta: as conclusoes da etapa B (Gemma ~ E4; demais LLMs < E4) dependem do agente clinico?
Saidas: resultados/tabelas/sens_clinico.{csv,md}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.comum import CLASSES, COLS_PROB, DIR_PREDICOES, DIR_RESULTADOS, SEMENTE  # noqa: E402

CLIN = {"rf": ("e1_clinico_base", "", "Random Forest"), "xgboost": ("e1c_xgboost", "_cxgb", "XGBoost"),
        "catboost": ("e1c_catboost", "_ccat", "CatBoost")}
LLMS = {"gemma2_9b": ("e5_gemma2_9b_", "Gemma 2 9B"), "llama31_8b": ("e5_llm_", "Llama 3.1 8B"),
        "qwen25_7b": ("e5_qwen25_7b_", "Qwen2.5 7B"), "llama32_3b": ("e5_llama32_3b_", "Llama 3.2 3B")}
VIS = {"e3": "e3_visual_finetuning_s42", "convnext": "v_convnext_tiny_ft_s42", "resnet50": "v_resnet50_ft_s42",
       "vitb16": "v_vit_b_16_ft_s42", "dinov2": "v_dinov2_vits14_ft_s42"}
PESOS = np.round(np.arange(0, 1.0001, 0.05), 2)


def ler(stem, div):
    p = DIR_PREDICOES / f"{stem}_{div}.csv"
    return pd.read_csv(p).set_index("img_id") if p.exists() else None


def mf1(yt, yp):
    return f1_score(yt, yp, labels=CLASSES, average="macro", zero_division=0)


def fundir_pred(pc, pv, regra, w):
    a, b = pc[COLS_PROB].values, pv.loc[pc.index, COLS_PROB].values
    p = a * b if regra == "produto" else w * a + (1 - w) * b
    return np.array([COLS_PROB[i][5:] for i in p.argmax(1)])


def e4_escolhida(clin_stem, vis_stem):
    pcv, pvv = ler(clin_stem, "validacao"), ler(vis_stem, "validacao")
    yv = pcv["y_true"].values
    cand = [("media", 0.5), ("produto", None)] + [("ponderada", w) for w in PESOS]
    melhor_pond = max((mf1(yv, fundir_pred(pcv, pvv, "ponderada", w)), w) for w in PESOS)
    opcoes = {"media": (mf1(yv, fundir_pred(pcv, pvv, "media", 0.5)), 0.5),
              "produto": (mf1(yv, fundir_pred(pcv, pvv, "produto", None)), None),
              "ponderada": melhor_pond}
    regra = max(opcoes, key=lambda r: opcoes[r][0])
    pct, pvt = ler(clin_stem, "teste"), ler(vis_stem, "teste")
    del cand
    return regra, opcoes[regra][1], opcoes[regra][0], fundir_pred(pct, pvt, regra, opcoes[regra][1] or 0.5), pct.index


def main():
    ref = ler("e1_clinico_base", "teste")
    ordem, pac, yt = ref.index, ref["patient_id"].values, ref["y_true"].values
    idx = pd.Series(range(len(pac))).groupby(pac).indices
    pacs = np.array(list(idx))
    rng = np.random.default_rng(SEMENTE)
    amostras = [np.concatenate([idx[q] for q in rng.choice(pacs, len(pacs), replace=True)]) for _ in range(2000)]
    boot = lambda pr: np.array([mf1(yt[i], pr[i]) for i in amostras])  # noqa: E731

    linhas = []
    for ck, (cstem, csuf, cnome) in CLIN.items():
        for vk, vstem in VIS.items():
            regra, w, f4_val, p4, ind = e4_escolhida(cstem, vstem)
            p4 = pd.Series(p4, index=ind).loc[ordem].values
            b4 = boot(p4)
            for lk, (lpref, lnome) in LLMS.items():
                tag = f"{lpref}P1_direto_{vk}{csuf}"
                lv, lt = ler(tag, "validacao"), ler(tag, "teste")
                if lv is None or lt is None:
                    continue
                pl = lt.loc[ordem]["pred"].values
                bl = boot(pl)
                linhas.append({"clinico": cnome, "LLM": lnome, "visual": vk,
                               "llm_val": mf1(lv["y_true"], lv["pred"]), "llm_teste": mf1(yt, pl),
                               "e4_regra": regra if regra != "ponderada" else f"ponderada w={w}",
                               "e4_val": f4_val, "e4_teste": mf1(yt, p4), "dif_llm_e4": mf1(yt, pl) - mf1(yt, p4),
                               "dif_ic_inf": np.percentile(bl - b4, 2.5), "dif_ic_sup": np.percentile(bl - b4, 97.5),
                               "invalidas": int((lt["pred"] == "INVALIDA").sum())})
    df = pd.DataFrame(linhas)
    df.to_csv(DIR_RESULTADOS / "tabelas" / "sens_clinico.csv", index=False)
    if not len(df):
        print("sem dados ainda"); return
    resumo = df.groupby(["LLM", "clinico"])[["llm_teste", "e4_teste", "dif_llm_e4"]].mean().unstack("clinico")
    sig = df.assign(llm_melhor=df["dif_ic_inf"] > 0, llm_pior=df["dif_ic_sup"] < 0).groupby(["LLM", "clinico"])[
        ["llm_melhor", "llm_pior"]].sum().unstack("clinico")
    txt = ["# Sensibilidade ao agente clinico (RF x XGBoost x CatBoost), prompt P1_direto, teste por imagem\n",
           "E4 recalculada com o mesmo agente clinico; regra escolhida na validacao. Medias sobre os 5 agentes visuais.\n",
           "## Medias por LLM e agente clinico\n", resumo.to_markdown(floatfmt=".3f"),
           "\n\n## Numero de combinacoes (de 5) em que a LLM e significativamente melhor / pior que a E4\n",
           sig.to_markdown(), "\n\n## Tabela completa\n", df.to_markdown(index=False, floatfmt=".3f")]
    (DIR_RESULTADOS / "tabelas" / "sens_clinico.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt[:6]))


if __name__ == "__main__":
    main()
