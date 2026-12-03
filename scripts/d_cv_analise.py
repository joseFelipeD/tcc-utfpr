"""Etapa D (3/3): analise da validacao cruzada por paciente (5 particoes, 2.298 imagens).

Execucao: .venv\\Scripts\\python scripts\\d_cv_analise.py
- Macro-F1 por particao (media +- dp) e no conjunto agregado fora da amostra (2.298 imagens),
  com IC 95% por bootstrap por paciente (2000 replicas, semente 42).
- Diferencas pareadas no agregado: fusao x agentes isolados, LLM x fusao, LLM x visual.
Saidas: resultados/tabelas/d_cv.{csv,md}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.comum import CLASSES, DIR_RESULTADOS, SEMENTE  # noqa: E402

DIR_CV = DIR_RESULTADOS / "cv"
METODOS = {
    "clinico": "E1 Clinico (RF)", "effnet": "Visual EfficientNet-B0 (FT)", "convnext": "Visual ConvNeXt-Tiny (FT)",
    "e4_media_effnet": "E4 media + EfficientNet", "e4_ponderada_effnet": "E4 ponderada + EfficientNet",
    "e4_produto_effnet": "E4 produto + EfficientNet", "e4_media_convnext": "E4 media + ConvNeXt",
    "e4_ponderada_convnext": "E4 ponderada + ConvNeXt", "e4_produto_convnext": "E4 produto + ConvNeXt",
    "llm_llama31_8b_effnet": "E5 Llama 3.1 8B + EfficientNet", "llm_gemma2_9b_convnext": "E5 Gemma 2 9B + ConvNeXt",
}
COMPARACOES = [("e4_ponderada_effnet", "effnet"), ("e4_ponderada_effnet", "clinico"),
               ("e4_produto_convnext", "convnext"), ("e4_produto_convnext", "clinico"),
               ("llm_llama31_8b_effnet", "effnet"), ("llm_llama31_8b_effnet", "e4_ponderada_effnet"),
               ("llm_gemma2_9b_convnext", "convnext"), ("llm_gemma2_9b_convnext", "e4_produto_convnext"),
               ("convnext", "effnet")]


def mf1(yt, yp):
    return f1_score(yt, yp, labels=CLASSES, average="macro", zero_division=0)


def main():
    dados = {}
    for m in METODOS:
        partes = [DIR_CV / f"f{k}_{m}_externa.csv" for k in range(5)]
        if all(p.exists() for p in partes):
            dados[m] = pd.concat([pd.read_csv(p).assign(fold=k) for k, p in enumerate(partes)]).set_index("img_id")
    ordem = dados["clinico"].index
    dados = {m: d.loc[ordem] for m, d in dados.items()}
    yt = dados["clinico"]["y_true"].values
    pac = dados["clinico"]["patient_id"].values
    idx = pd.Series(range(len(pac))).groupby(pac).indices
    pacs = np.array(list(idx))
    rng = np.random.default_rng(SEMENTE)
    amostras = [np.concatenate([idx[p] for p in rng.choice(pacs, len(pacs), replace=True)]) for _ in range(2000)]
    boot = {m: np.array([mf1(yt[i], d["pred"].values[i]) for i in amostras]) for m, d in dados.items()}

    linhas = []
    for m, d in dados.items():
        por_fold = d.groupby("fold").apply(lambda g: mf1(g["y_true"], g["pred"]))
        linhas.append({"metodo": METODOS[m], "chave": m, "macro_f1_agregado": mf1(yt, d["pred"].values),
                       "ic_inf": np.percentile(boot[m], 2.5), "ic_sup": np.percentile(boot[m], 97.5),
                       "macro_f1_folds_media": por_fold.mean(), "macro_f1_folds_dp": por_fold.std(),
                       "acuracia_balanceada": balanced_accuracy_score(yt, d["pred"].values),
                       "f1_SCC": f1_score(yt, d["pred"], labels=["SCC"], average="macro", zero_division=0),
                       "f1_MEL": f1_score(yt, d["pred"], labels=["MEL"], average="macro", zero_division=0),
                       "invalidas": int((d["pred"] == "INVALIDA").sum())})
    tab = pd.DataFrame(linhas).sort_values("macro_f1_agregado", ascending=False)
    tab.to_csv(DIR_RESULTADOS / "tabelas" / "d_cv.csv", index=False)
    comp = []
    for a, b in COMPARACOES:
        if a in boot and b in boot:
            dif = boot[a] - boot[b]
            comp.append({"comparacao": f"{METODOS[a]} - {METODOS[b]}",
                         "dif": mf1(yt, dados[a]["pred"].values) - mf1(yt, dados[b]["pred"].values),
                         "ic95": f"[{np.percentile(dif, 2.5):.3f}; {np.percentile(dif, 97.5):.3f}]",
                         "P(dif<=0)": float((dif <= 0).mean())})
    comp = pd.DataFrame(comp)
    txt = ["# Etapa D: validacao cruzada por paciente (5 particoes; 2.298 imagens fora da amostra)\n",
           "| Metodo | Macro-F1 agregado [IC 95%] | Macro-F1 por particao (media ± dp) | Acur. balanc. | F1 SCC | F1 MEL | Invalidas |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in tab.iterrows():
        txt.append(f"| {r['metodo']} | {r['macro_f1_agregado']:.3f} [{r['ic_inf']:.3f}; {r['ic_sup']:.3f}] | "
                   f"{r['macro_f1_folds_media']:.3f} ± {r['macro_f1_folds_dp']:.3f} | {r['acuracia_balanceada']:.3f} | "
                   f"{r['f1_SCC']:.2f} | {r['f1_MEL']:.2f} | {r['invalidas']} |")
    txt += ["\n## Diferencas pareadas (agregado, bootstrap por paciente)\n", comp.to_markdown(index=False, floatfmt=".3f")]
    (DIR_RESULTADOS / "tabelas" / "d_cv.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
