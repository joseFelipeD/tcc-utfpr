"""Etapa C (preparacao): exemplos few-shot com probabilidades FORA DA AMOSTRA.

Execucao (raiz do TCC): .venv\\Scripts\\python scripts\\c_fewshot_preparar.py --visual e3
                        .venv\\Scripts\\python scripts\\c_fewshot_preparar.py --visual convnext

Desenho fixado a priori:
- k = 6 exemplos, 1 por classe, sorteados do TREINO (semente 42): sorteia-se uma lesao de
  cada classe e uma imagem dessa lesao.
- Para que as probabilidades mostradas nos exemplos reflitam o comportamento real dos
  agentes (e nao probabilidades de treino, superconfiantes), treinam-se agentes NOVOS
  sem os pacientes dos 6 exemplos: o Random Forest base (hiperparametros do E1) e o agente
  visual (mesma receita do fine-tuning; semente 4242, para nao sobrescrever os checkpoints
  principais). A validacao e usada apenas para o early stopping, como nos agentes originais.
- O texto de cada exemplo usa o mesmo formato v1 da estruturacao textual; a resposta do
  exemplo e o diagnostico confirmado (rotulo do treino).
Saida: resultados/fewshot/exemplos_<visual>.json
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agentes.agente_clinico import AgenteClinico  # noqa: E402
from agentes.agente_visual import carregar_imagens, fixar_sementes  # noqa: E402
from agentes.comum import CLASSES, DIR_METRICAS, DIR_RESULTADOS, carregar_divisao, montar_predicoes  # noqa: E402
from agentes.estruturacao_textual import VERSAO_FORMATO, montar_casos  # noqa: E402
import e7_backbones_visuais as e7  # noqa: E402

VISUAIS = {"e3": ("efficientnet_b0", "EfficientNet-B0, fine-tuned"),
           "convnext": ("convnext_tiny", "ConvNeXt-Tiny, fine-tuned")}
SEMENTE_EX, SEMENTE_AGENTE = 42, 4242


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visual", choices=VISUAIS, required=True)
    a = ap.parse_args()
    backbone, desc = VISUAIS[a.visual]
    tr, va = carregar_divisao("treino"), carregar_divisao("validacao")

    # 1) sorteio dos exemplos (1 lesao por classe -> 1 imagem)
    ex = []
    for i, c in enumerate(CLASSES):
        les = tr[tr["diagnostic"] == c]["lesao_id"].drop_duplicates().sample(1, random_state=SEMENTE_EX + i).iloc[0]
        ex.append(tr[tr["lesao_id"] == les].sample(1, random_state=SEMENTE_EX).iloc[0])
    ex = pd.DataFrame(ex).reset_index(drop=True)
    excl = set(ex["patient_id"])
    tr_red = tr[~tr["patient_id"].isin(excl)].reset_index(drop=True)
    print(f"Exemplos: {ex['img_id'].tolist()}; pacientes excluidos do treino dos agentes: {len(excl)} "
          f"({len(tr) - len(tr_red)} imagens)")

    # 2) agente clinico sem esses pacientes
    params = json.loads((DIR_METRICAS / "e1_clinico_base_validacao.json").read_text(encoding="utf-8"))["parametros_rf"]
    params = {k: v for k, v in params.items() if k not in ("n_jobs",)}
    clin = AgenteClinico("base", **params).treinar(tr_red)
    pc = montar_predicoes(ex, clin.prever_proba(ex))

    # 3) agente visual sem esses pacientes (mesma receita do fine-tuning)
    fixar_sementes(SEMENTE_AGENTE)
    disp = torch.device("cuda")
    dfs = {"treino": tr_red, "validacao": va, "teste": ex}
    imgs = {n: carregar_imagens(d["caminho_abs"]) for n, d in dfs.items()}
    preds, info, _ = e7.finetuning(backbone, dfs, imgs, disp, SEMENTE_AGENTE, False)
    pv = preds["teste"]

    # 4) textos (mesmo formato do E5) + respostas
    casos = montar_casos(ex, pc, pv, desc)
    saida = {"versao_formato": VERSAO_FORMATO, "visual": a.visual, "k": len(ex), "semente_sorteio": SEMENTE_EX,
             "semente_agente_visual": SEMENTE_AGENTE, "pacientes_excluidos": sorted(excl),
             "melhor_epoca_agente_visual": info.get("melhor_epoca"),
             "exemplos": [{"img_id": r["img_id"], "diagnostico": r["diagnostic"], "texto": t,
                           "pred_clinico": pc.loc[i, "pred"], "pred_visual": pv.loc[i, "pred"]}
                          for i, (r, t) in enumerate(zip(ex.to_dict("records"), casos["texto"]))]}
    d = DIR_RESULTADOS / "fewshot"
    d.mkdir(exist_ok=True)
    (d / f"exemplos_{a.visual}.json").write_text(json.dumps(saida, indent=2, ensure_ascii=False), encoding="utf-8")
    ck = Path(__file__).resolve().parents[1] / "modelos" / f"v_{backbone}_ft_s{SEMENTE_AGENTE}.pt"
    print("Agentes dos exemplos: clinico", pc["pred"].tolist(), "| visual", pv["pred"].tolist(), "| verdade", ex["diagnostic"].tolist())
    print(f"checkpoint do agente dos exemplos: {ck.name}")


if __name__ == "__main__":
    main()
