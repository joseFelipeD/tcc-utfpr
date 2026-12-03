"""E4 - Fusao tardia simples das probabilidades (sem LLM).

Execucao (raiz do TCC):
    .venv\\Scripts\\python scripts\\e4_fusao_simples.py

Combina o agente clinico (E1, conjunto base) com cada agente visual (E2, E3):
- media:     p = 0.5*p_clin + 0.5*p_vis           (sem parametros)
- ponderada: p = w*p_clin + (1-w)*p_vis, w em {0, 0.05, ..., 1}
             escolhido pelo macro-F1 por imagem na VALIDACAO
- produto:   p ~ p_clin * p_vis (normalizado)    (sem parametros)
Saidas:
    resultados/predicoes/e4_<regra>_<visual>_{validacao,teste}.csv
    resultados/metricas/e4_fusao_validacao.json
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.comum import (  # noqa: E402
    COLS_PROB, DIR_METRICAS, DIR_PREDICOES, metricas_de_predicoes, resumo_linha, salvar_json,
)

CLINICO = "e1_clinico_base"
VISUAIS = {"e2": "e2_visual_congelado", "e3": "e3_visual_finetuning_s42",
           # E7: demais backbones (fine-tuning semente 42 e congelados); mesmos nomes do E5
           "resnet50": "v_resnet50_ft_s42", "convnext": "v_convnext_tiny_ft_s42",
           "vitb16": "v_vit_b_16_ft_s42", "dinov2": "v_dinov2_vits14_ft_s42",
           "resnet50_cg": "v_resnet50_congelado", "convnext_cg": "v_convnext_tiny_congelado",
           "vitb16_cg": "v_vit_b_16_congelado", "dinov2_cg": "v_dinov2_vits14_congelado"}
PESOS = np.round(np.arange(0, 1.0001, 0.05), 2)


def ler(nome, divisao):
    return pd.read_csv(DIR_PREDICOES / f"{nome}_{divisao}.csv")


def fundir(pc, pv, regra, w=0.5):
    assert (pc["img_id"].values == pv["img_id"].values).all()
    a, b = pc[COLS_PROB].values, pv[COLS_PROB].values
    if regra == "produto":
        p = a * b + 1e-12
        p = p / p.sum(1, keepdims=True)
    else:
        p = w * a + (1 - w) * b
    out = pc[["img_id", "patient_id", "lesao_id", "y_true"]].copy()
    out[COLS_PROB] = p
    out["pred"] = [COLS_PROB[i][5:] for i in p.argmax(1)]
    return out


def main():
    relatorio = {}
    for tag, nome_vis in VISUAIS.items():
        if not (DIR_PREDICOES / f"{nome_vis}_validacao.csv").exists():
            print(f"[{tag}] predicoes ausentes ({nome_vis}); pulando.")
            continue
        pc = {d: ler(CLINICO, d) for d in ("validacao", "teste")}
        pv = {d: ler(nome_vis, d) for d in ("validacao", "teste")}
        # alinhamento por img_id
        for d in pc:
            pv[d] = pv[d].set_index("img_id").loc[pc[d]["img_id"]].reset_index()

        curva = []
        for w in PESOS:
            m = metricas_de_predicoes(fundir(pc["validacao"], pv["validacao"], "ponderada", w))["imagem"]
            curva.append({"w_clinico": float(w), "val_macro_f1": m["macro_f1"],
                          "val_bacc": m["acuracia_balanceada"], "val_auroc": m["auroc_macro_ovr"]})
        w_best = max(curva, key=lambda c: c["val_macro_f1"])["w_clinico"]

        for regra, w in (("media", 0.5), ("ponderada", w_best), ("produto", None)):
            res = {}
            for d in ("validacao", "teste"):
                f = fundir(pc[d], pv[d], regra, w if w is not None else 0.5)
                f.to_csv(DIR_PREDICOES / f"e4_{regra}_{tag}_{d}.csv", index=False)
                if d == "validacao":
                    res = metricas_de_predicoes(f)
            relatorio[f"{regra}_{tag}"] = {"visual": nome_vis, "regra": regra, "w_clinico": w,
                                          "metricas_validacao": res}
            print(f"[{regra:9s} {tag}] w={w} VAL img: {resumo_linha(res['imagem'])}")
        relatorio[f"curva_peso_{tag}"] = curva
    salvar_json(relatorio, DIR_METRICAS / "e4_fusao_validacao.json")


if __name__ == "__main__":
    main()
