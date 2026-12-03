"""E1c - Comparacao de modelos para o agente clinico (opcoes listadas no TCC 1).

Execucao: .venv\\Scripts\\python scripts\\e1c_comparacao_clinico.py

Mesmo protocolo do E1 para todos os modelos:
- atributos base (age + region, itch, grew, hurt, changed, bleed, elevation; UNK = categoria);
- uma observacao por lesao no treino; predicao por lesao replicada para as imagens;
- pre-processamento ajustado so no treino (imputacao + one-hot; padronizacao para a reg. logistica);
- tratamento do desbalanceamento em todos (pesos balanceados);
- grade pequena de hiperparametros escolhida pelo macro-F1 POR IMAGEM na validacao;
- o teste e avaliado uma unica vez, depois das escolhas. Semente 42; 4 threads.
Modelos: regressao logistica, Random Forest (mesma grade do E1), HistGradientBoosting (scikit-learn),
XGBoost, LightGBM, CatBoost.
Saidas: resultados/predicoes/e1c_<modelo>_{validacao,teste}.csv, resultados/tabelas/e1c_agente_clinico.{csv,md}
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.agente_clinico import CAT_BASE, NUM_BASE, AgenteClinico  # noqa: E402
from agentes.comum import (  # noqa: E402
    CLASSES, DIR_PREDICOES, DIR_RESULTADOS, SEMENTE, carregar_divisao, metricas_de_predicoes, montar_predicoes,
)

NJ = 4
GRADES = {
    "reg_logistica": {"C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    "random_forest": {"n_estimators": [500], "max_depth": [None, 8, 16], "min_samples_leaf": [1, 3, 5],
                      "max_features": ["sqrt", 0.5], "class_weight": ["balanced", "balanced_subsample"]},
    "hist_gradient_boosting": {"learning_rate": [0.03, 0.1], "max_depth": [3, None], "min_samples_leaf": [10, 20]},
    "xgboost": {"learning_rate": [0.03, 0.1], "max_depth": [3, 5], "n_estimators": [200, 500]},
    "lightgbm": {"learning_rate": [0.03, 0.1], "num_leaves": [7, 15], "n_estimators": [200, 500]},
    "catboost": {"learning_rate": [0.03, 0.1], "depth": [4, 6], "iterations": [300, 800]},
}
NOMES = {"reg_logistica": "Regressao logistica", "random_forest": "Random Forest", "hist_gradient_boosting":
         "HistGradientBoosting (sklearn)", "xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost"}


def preproc(escala):
    num = Pipeline([("imp", SimpleImputer(strategy="median"))] + ([("esc", StandardScaler())] if escala else []))
    return ColumnTransformer([("num", num, NUM_BASE),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_BASE)])


def criar(nome, p):
    if nome == "reg_logistica":
        return LogisticRegression(C=p["C"], class_weight="balanced", max_iter=5000, random_state=SEMENTE)
    if nome == "random_forest":
        return RandomForestClassifier(n_jobs=NJ, random_state=SEMENTE, **p)
    if nome == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=SEMENTE, max_iter=300, **p)
    if nome == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(objective="multi:softprob", n_jobs=NJ, random_state=SEMENTE, tree_method="hist", **p)
    if nome == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(class_weight="balanced", n_jobs=NJ, random_state=SEMENTE, verbose=-1, **p)
    if nome == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(auto_class_weights="Balanced", thread_count=NJ, random_seed=SEMENTE, verbose=0,
                                  allow_writing_files=False, **p)


def treinar_prever(nome, p, les_tr, dfs, ax):
    le = LabelEncoder().fit(CLASSES)
    y = le.transform(les_tr["diagnostic"])
    # pre-processamento e classificador separados (o CatBoost nao e compativel com o Pipeline do
    # scikit-learn 1.9); o pre-processamento continua ajustado somente no treino.
    prep, clf = preproc(nome == "reg_logistica"), criar(nome, p)
    kw = {"sample_weight": compute_sample_weight("balanced", y)} if nome == "xgboost" else {}
    t0 = time.perf_counter()
    clf.fit(prep.fit_transform(ax._X(les_tr)), y, **kw)
    t = time.perf_counter() - t0
    assert list(le.inverse_transform(np.asarray(clf.classes_).ravel().astype(int))) == CLASSES
    out = {}
    for n, d in dfs.items():
        les = AgenteClinico.por_lesao(d)
        mapa = dict(zip(les["lesao_id"], clf.predict_proba(prep.transform(ax._X(les)))))
        out[n] = montar_predicoes(d, np.vstack([mapa[k] for k in d["lesao_id"]]))
    return out, t


def main():
    tr, va, te = (carregar_divisao(n) for n in ("treino", "validacao", "teste"))
    les_tr = AgenteClinico.por_lesao(tr)
    ax = AgenteClinico("base")  # usado so para montar a matriz de atributos (mesma do E1)
    linhas, preds = [], {}
    for nome, grade in GRADES.items():
        melhor = None
        for vals in itertools.product(*grade.values()):
            p = dict(zip(grade.keys(), vals))
            pr, _ = treinar_prever(nome, p, les_tr, {"validacao": va}, ax)
            f = metricas_de_predicoes(pr["validacao"])["imagem"]["macro_f1"]
            if melhor is None or f > melhor[0]:
                melhor = (f, p)
        pr, t = treinar_prever(nome, melhor[1], les_tr, {"validacao": va, "teste": te}, ax)
        for n, p_ in pr.items():
            p_.to_csv(DIR_PREDICOES / f"e1c_{nome}_{n}.csv", index=False)
        preds[nome] = pr["teste"]
        mv, mt = metricas_de_predicoes(pr["validacao"])["imagem"], metricas_de_predicoes(pr["teste"])["imagem"]
        linhas.append({"modelo": NOMES[nome], "chave": nome, "n_configuracoes": int(np.prod([len(v) for v in grade.values()])),
                       "melhores_parametros": str(melhor[1]), "val_macro_f1": mv["macro_f1"], "val_bacc": mv["acuracia_balanceada"],
                       "val_auroc": mv["auroc_macro_ovr"], "teste_macro_f1": mt["macro_f1"], "teste_bacc": mt["acuracia_balanceada"],
                       "teste_auroc": mt["auroc_macro_ovr"], "teste_f1_SCC": mt["por_classe"]["SCC"]["f1"],
                       "teste_f1_MEL": mt["por_classe"]["MEL"]["f1"], "tempo_treino_s": t})
        print(f"{NOMES[nome]:32s} val={mv['macro_f1']:.3f} teste={mt['macro_f1']:.3f} {melhor[1]}", flush=True)

    # IC e diferencas pareadas vs. Random Forest (teste, bootstrap por paciente)
    ref = preds["random_forest"]
    yt, pac = ref["y_true"].values, ref["patient_id"].values
    idx = pd.Series(range(len(pac))).groupby(pac).indices
    pacs = np.array(list(idx))
    rng = np.random.default_rng(SEMENTE)
    am = [np.concatenate([idx[q] for q in rng.choice(pacs, len(pacs), replace=True)]) for _ in range(2000)]
    mf = lambda pr, i: f1_score(yt[i], pr[i], labels=CLASSES, average="macro", zero_division=0)  # noqa: E731
    b = {k: np.array([mf(v["pred"].values, i) for i in am]) for k, v in preds.items()}
    for lin in linhas:
        k = lin["chave"]
        lin["teste_ic95"] = f"[{np.percentile(b[k], 2.5):.3f}; {np.percentile(b[k], 97.5):.3f}]"
        d = b[k] - b["random_forest"]
        lin["dif_vs_RF_teste"] = f"{lin['teste_macro_f1'] - linhas[1]['teste_macro_f1']:+.3f} [{np.percentile(d, 2.5):.3f}; {np.percentile(d, 97.5):.3f}]"
    df = pd.DataFrame(linhas).sort_values("val_macro_f1", ascending=False)
    out = DIR_RESULTADOS / "tabelas"
    df.to_csv(out / "e1c_agente_clinico.csv", index=False)
    cols = ["modelo", "n_configuracoes", "val_macro_f1", "teste_macro_f1", "teste_ic95", "dif_vs_RF_teste", "teste_bacc",
            "teste_auroc", "teste_f1_SCC", "teste_f1_MEL", "tempo_treino_s"]
    txt = ["# E1c: modelos para o agente clinico (ordenado pelo macro-F1 de VALIDACAO)\n",
           "Mesmo protocolo do E1; escolha de hiperparametros na validacao; teste avaliado uma vez.\n",
           df[cols].to_markdown(index=False, floatfmt=".3f"), "\n\n## Hiperparametros escolhidos\n",
           df[["modelo", "melhores_parametros"]].to_markdown(index=False)]
    (out / "e1c_agente_clinico.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
