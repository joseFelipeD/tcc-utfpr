"""E1 - Agente clinico isolado (Random Forest).

Execucao (raiz do TCC):
    .venv\\Scripts\\python scripts\\e1_agente_clinico.py

Protocolo:
- Busca em grade de hiperparametros: treino no conjunto de treino, selecao pelo
  macro-F1 POR IMAGEM na validacao. O teste nao participa da selecao.
- Dois conjuntos de atributos: "base" (principal) e "estendido" (analise
  complementar; ver aviso sobre ausencia em agentes/agente_clinico.py).
- Saidas:
    resultados/predicoes/e1_clinico_<conjunto>_{validacao,teste}.csv
    resultados/metricas/e1_clinico_<conjunto>_validacao.json
    resultados/metricas/e1_busca_hiperparametros.csv
    modelos/e1_clinico_<conjunto>.joblib
"""
import itertools
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.agente_clinico import AgenteClinico  # noqa: E402
from agentes.comum import (  # noqa: E402
    DIR_METRICAS, DIR_MODELOS, DIR_PREDICOES, carregar_divisao, garantir_dirs,
    info_ambiente, metricas_de_predicoes, montar_predicoes, resumo_linha, salvar_json,
)

GRADE = {
    "n_estimators": [500],
    "max_depth": [None, 8, 16],
    "min_samples_leaf": [1, 3, 5],
    "max_features": ["sqrt", 0.5],
    "class_weight": ["balanced", "balanced_subsample"],
}


def main():
    garantir_dirs()
    tr, va, te = (carregar_divisao(n) for n in ("treino", "validacao", "teste"))
    print(f"Treino: {len(tr)} imagens / {tr.lesao_id.nunique()} lesoes")
    linhas = []
    for conjunto in ("base", "estendido"):
        melhor = None
        for valores in itertools.product(*GRADE.values()):
            params = dict(zip(GRADE.keys(), valores))
            ag = AgenteClinico(conjunto, **params).treinar(tr)
            pred = montar_predicoes(va, ag.prever_proba(va))
            m = metricas_de_predicoes(pred)["imagem"]
            linhas.append({"conjunto": conjunto, **params, "val_macro_f1": m["macro_f1"],
                           "val_bacc": m["acuracia_balanceada"], "val_auroc": m["auroc_macro_ovr"]})
            if melhor is None or m["macro_f1"] > melhor[0]:
                melhor = (m["macro_f1"], params)
        params = melhor[1]
        print(f"\n[{conjunto}] melhores parametros (val macro-F1={melhor[0]:.3f}): {params}")

        t0 = time.perf_counter()
        ag = AgenteClinico(conjunto, **params).treinar(tr)
        t_treino = time.perf_counter() - t0
        t0 = time.perf_counter()
        p_va = ag.prever_proba(va)
        t_inf_va = time.perf_counter() - t0
        p_te = ag.prever_proba(te)

        pred_va = montar_predicoes(va, p_va)
        pred_te = montar_predicoes(te, p_te)
        pred_va.to_csv(DIR_PREDICOES / f"e1_clinico_{conjunto}_validacao.csv", index=False)
        pred_te.to_csv(DIR_PREDICOES / f"e1_clinico_{conjunto}_teste.csv", index=False)
        joblib.dump(ag, DIR_MODELOS / f"e1_clinico_{conjunto}.joblib")

        met = metricas_de_predicoes(pred_va)
        imp = ag.importancias()
        salvar_json({
            "experimento": "E1", "conjunto_atributos": conjunto,
            "atributos_numericos": ag.num, "atributos_categoricos": ag.cat,
            "parametros_rf": ag.params_rf, "n_lesoes_treino": ag.n_lesoes_treino,
            "tempo_treino_s": t_treino,
            "tempo_inferencia_validacao_s": t_inf_va,
            "tempo_inferencia_por_imagem_ms": 1000 * t_inf_va / len(va),
            "metricas_validacao": met,
            "importancias_top20": imp.head(20).to_dict(),
            "ambiente": info_ambiente(),
        }, DIR_METRICAS / f"e1_clinico_{conjunto}_validacao.json")
        print(f"  treino {t_treino:.2f}s | inferencia {1000*t_inf_va/len(va):.3f} ms/img")
        print("  VAL imagem:", resumo_linha(met["imagem"]))
        print("  VAL lesao :", resumo_linha(met["lesao"]))
        print("  top-8 importancias:", ", ".join(f"{k}={v:.3f}" for k, v in imp.head(8).items()))

    pd.DataFrame(linhas).to_csv(DIR_METRICAS / "e1_busca_hiperparametros.csv", index=False)


if __name__ == "__main__":
    main()
