"""Variabilidade entre sementes do E3 (fine-tuning) e do E6 (fusao intermediaria).

Execucao (apos rodar os treinos com --semente 42, 7 e 123):
    .venv\\Scripts\\python scripts\\e3_resumo_sementes.py

A semente 42 e a usada na arquitetura (E4/E5) e nas tabelas principais; as
demais servem apenas para estimar a variancia do procedimento de treino.
Nenhuma escolha e feita com base nestes resultados de teste.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.comum import DIR_METRICAS, DIR_PREDICOES, DIR_RESULTADOS, metricas_de_predicoes  # noqa: E402

linhas = []
for exp, prefixo in (("E3", "e3_visual_finetuning"), ("E6", "e6_fusao_intermediaria")):
    for p in sorted(DIR_PREDICOES.glob(f"{prefixo}_s*_teste.csv")):
        tag = p.stem.replace("_teste", "")
        j = json.loads((DIR_METRICAS / f"{tag}_validacao.json").read_text(encoding="utf-8"))
        mt = metricas_de_predicoes(pd.read_csv(p))["imagem"]
        mv = j["metricas_validacao"]["imagem"]
        linhas.append({"experimento": exp, "semente": int(tag.split("_s")[-1]), "melhor_epoca": j["melhor_epoca"],
                       "treino_s": j["tempo_treino_total_s"], "val_macro_f1": mv["macro_f1"],
                       "val_bacc": mv["acuracia_balanceada"], "teste_macro_f1": mt["macro_f1"],
                       "teste_bacc": mt["acuracia_balanceada"], "teste_auroc": mt["auroc_macro_ovr"],
                       "teste_acc": mt["acuracia"], "teste_f1_MEL": mt["por_classe"]["MEL"]["f1"]})
df = pd.DataFrame(linhas).sort_values(["experimento", "semente"])
resumo = df.drop(columns="semente").groupby("experimento").agg(["mean", "std"])
(DIR_RESULTADOS / "tabelas").mkdir(exist_ok=True)
df.to_csv(DIR_RESULTADOS / "tabelas" / "sementes_e3_e6.csv", index=False)
resumo.to_csv(DIR_RESULTADOS / "tabelas" / "sementes_e3_e6_resumo.csv")
print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print()
print(resumo[["val_macro_f1", "teste_macro_f1", "teste_bacc", "teste_auroc"]].to_string(float_format=lambda v: f"{v:.3f}"))
