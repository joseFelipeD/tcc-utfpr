"""Etapa D (1/3): validacao cruzada por paciente - agentes especialistas e fusoes.

Execucao (raiz do TCC): .venv\\Scripts\\python scripts\\d_cv_agentes.py --fold 0   (0..4)

ANALISE COMPLEMENTAR de robustez. A divisao original (treino/validacao/teste) continua sendo a
avaliacao principal e NAO e alterada. Aqui:
- 5 particoes por paciente (StratifiedGroupKFold, shuffle, semente 42) sobre as 2.298 imagens
  (uniao de treino, validacao e teste); cada imagem e predita uma vez, fora da amostra.
- Em cada particao, ~15% dos pacientes de treino formam a VALIDACAO INTERNA (StratifiedGroupKFold
  com 7 dobras, a primeira), usada so para early stopping e para o peso da fusao ponderada.
- Agentes com configuracoes fixadas antes (sem nova busca): RF base com os hiperparametros do E1;
  EfficientNet-B0 e ConvNeXt-Tiny com a receita do fine-tuning (semente 1000+fold, para nao
  sobrescrever checkpoints principais; os checkpoints da CV sao apagados apos as predicoes).
- Fusoes E4 (media, produto, ponderada com w escolhido na validacao interna).
Saidas: resultados/cv/folds.csv; resultados/cv/f<k>_<metodo>_{interna,externa}.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agentes.agente_clinico import AgenteClinico  # noqa: E402
from agentes.agente_visual import carregar_imagens, fixar_sementes  # noqa: E402
from agentes.comum import COLS_PROB, DIR_METRICAS, DIR_RESULTADOS, RAIZ, carregar_divisao, metricas_de_predicoes, montar_predicoes  # noqa: E402
import e7_backbones_visuais as e7  # noqa: E402

DIR_CV = DIR_RESULTADOS / "cv"
VISUAIS = {"effnet": "efficientnet_b0", "convnext": "convnext_tiny"}
PESOS = np.round(np.arange(0, 1.0001, 0.05), 2)


def base_completa():
    df = pd.concat([carregar_divisao(n).assign(divisao_original=n) for n in ("treino", "validacao", "teste")],
                   ignore_index=True)
    assert df["img_id"].is_unique and len(df) == 2298
    return df


def folds(df):
    arq = DIR_CV / "folds.csv"
    if arq.exists():
        f = pd.read_csv(arq)
        return df.merge(f[["img_id", "fold"]], on="img_id")
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    df = df.copy()
    df["fold"] = -1
    for k, (_, te) in enumerate(sgk.split(df, df["diagnostic"], df["patient_id"])):
        df.loc[df.index[te], "fold"] = k
    assert (df.groupby("patient_id")["fold"].nunique() == 1).all()
    DIR_CV.mkdir(parents=True, exist_ok=True)
    df[["img_id", "patient_id", "lesao_id", "diagnostic", "divisao_original", "fold"]].to_csv(arq, index=False)
    print(pd.crosstab(df["fold"], df["diagnostic"]))
    return df


def fundir(pc, pv, regra, w=0.5):
    a, b = pc[COLS_PROB].values, pv[COLS_PROB].values
    p = a * b + 1e-12 if regra == "produto" else w * a + (1 - w) * b
    p = p / p.sum(1, keepdims=True)
    out = pc[["img_id", "patient_id", "lesao_id", "y_true"]].copy()
    out[COLS_PROB] = p
    out["pred"] = [COLS_PROB[i][5:] for i in p.argmax(1)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    a = ap.parse_args()
    k = a.fold
    df = folds(base_completa())
    tr_all, ext = df[df["fold"] != k].reset_index(drop=True), df[df["fold"] == k].reset_index(drop=True)
    inner = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
    _, iv = next(inner.split(tr_all, tr_all["diagnostic"], tr_all["patient_id"]))
    m_iv = np.zeros(len(tr_all), bool); m_iv[iv] = True
    tr, va = tr_all[~m_iv].reset_index(drop=True), tr_all[m_iv].reset_index(drop=True)
    assert not set(tr.patient_id) & set(va.patient_id) and not set(tr_all.patient_id) & set(ext.patient_id)
    print(f"fold {k}: treino {len(tr)} | validacao interna {len(va)} | externa {len(ext)} imagens")
    salvar = lambda p, nome, parte: p.to_csv(DIR_CV / f"f{k}_{nome}_{parte}.csv", index=False)  # noqa: E731

    # agente clinico
    params = json.loads((DIR_METRICAS / "e1_clinico_base_validacao.json").read_text(encoding="utf-8"))["parametros_rf"]
    clin = AgenteClinico("base", **{x: v for x, v in params.items() if x != "n_jobs"}).treinar(tr)
    pc = {"interna": montar_predicoes(va, clin.prever_proba(va)), "externa": montar_predicoes(ext, clin.prever_proba(ext))}
    for parte, p in pc.items():
        salvar(p, "clinico", parte)

    disp = torch.device("cuda")
    imgs = {"treino": carregar_imagens(tr["caminho_abs"]), "validacao": carregar_imagens(va["caminho_abs"]),
            "teste": carregar_imagens(ext["caminho_abs"])}
    dfs = {"treino": tr, "validacao": va, "teste": ext}
    for vnome, bb in VISUAIS.items():
        sem = 1000 + k
        fixar_sementes(sem)
        preds, info, _ = e7.finetuning(bb, dfs, imgs, disp, sem, False)
        (RAIZ / "modelos" / f"v_{bb}_ft_s{sem}.pt").unlink(missing_ok=True)
        pv = {"interna": preds["validacao"], "externa": preds["teste"]}
        for parte, p in pv.items():
            salvar(p, vnome, parte)
        print(f"  {vnome}: melhor epoca {info['melhor_epoca']} | externa macroF1="
              f"{metricas_de_predicoes(pv['externa'])['imagem']['macro_f1']:.3f}", flush=True)
        # fusoes (peso escolhido na validacao interna)
        curva = [(metricas_de_predicoes(fundir(pc["interna"], pv["interna"], "ponderada", w))["imagem"]["macro_f1"], w)
                 for w in PESOS]
        w_best = max(curva)[1]
        for regra, w in (("media", 0.5), ("ponderada", w_best), ("produto", None)):
            salvar(fundir(pc["externa"], pv["externa"], regra, w if w is not None else 0.5), f"e4_{regra}_{vnome}", "externa")
        with open(DIR_CV / f"f{k}_pesos.txt", "a") as fh:
            fh.write(f"{vnome} w_clinico={w_best}\n")
        torch.cuda.empty_cache()
    print(f"fold {k} concluido")


if __name__ == "__main__":
    main()
