"""E2 - Agente visual com EfficientNet-B0 congelada + classificador leve.

Execucao (raiz do TCC):
    .venv\\Scripts\\python scripts\\e2_visual_congelado.py            # completo
    .venv\\Scripts\\python scripts\\e2_visual_congelado.py --rapido   # teste com 64 imagens/divisao

Protocolo:
- Extrai o vetor de 1280 dimensoes (pooling global) de cada imagem, com
  recorte central (sem aumento de dados). Backbone em modo eval, sem gradiente.
- Classificador: StandardScaler + regressao logistica multinomial com
  class_weight="balanced". C escolhido pelo macro-F1 por imagem na validacao.
- Saidas:
    modelos/e2_caracteristicas_effnetb0.npz
    modelos/e2_classificador.joblib
    resultados/predicoes/e2_visual_congelado_{validacao,teste}.csv
    resultados/metricas/e2_visual_congelado_validacao.json
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.agente_visual import (  # noqa: E402
    carregar_imagens, efficientnet_b0, fixar_sementes, inferir, transf_avaliacao,
)
from agentes.comum import (  # noqa: E402
    DIR_METRICAS, DIR_MODELOS, DIR_PREDICOES, SEMENTE, carregar_divisao, garantir_dirs,
    info_ambiente, metricas_de_predicoes, montar_predicoes, resumo_linha, salvar_json,
)

GRADE_C = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    garantir_dirs()
    fixar_sementes(SEMENTE)
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", disp, torch.cuda.get_device_name(0) if disp.type == "cuda" else "")

    dfs = {n: carregar_divisao(n) for n in ("treino", "validacao", "teste")}
    if args.rapido:
        dfs = {n: d.sample(64, random_state=SEMENTE) for n, d in dfs.items()}

    t0 = time.perf_counter()
    imgs = {n: carregar_imagens(d["caminho_abs"]) for n, d in dfs.items()}
    t_leitura = time.perf_counter() - t0
    print(f"Leitura/redimensionamento: {t_leitura:.1f}s")

    modelo = efficientnet_b0(None).to(disp)
    for p in modelo.parameters():
        p.requires_grad_(False)
    tf = transf_avaliacao()
    inferir(modelo, imgs["validacao"][:16], tf, disp)  # aquecimento
    if disp.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()

    feats, tempos = {}, {}
    for n, im in imgs.items():
        t0 = time.perf_counter()
        feats[n] = inferir(modelo, im, tf, disp)
        if disp.type == "cuda":
            torch.cuda.synchronize()
        tempos[n] = time.perf_counter() - t0
        print(f"  {n}: {feats[n].shape} em {tempos[n]:.2f}s ({1000*tempos[n]/len(im):.2f} ms/img)")
    mem_pico = torch.cuda.max_memory_allocated() / 2**20 if disp.type == "cuda" else None
    del modelo
    torch.cuda.empty_cache()

    if args.rapido:
        print("Teste rapido OK. Memoria de pico GPU (MiB):", mem_pico)
        return

    np.savez_compressed(DIR_MODELOS / "e2_caracteristicas_effnetb0.npz",
                        **{f"{n}_x": f for n, f in feats.items()},
                        **{f"{n}_img_id": dfs[n]["img_id"].values for n in feats})

    ytr = dfs["treino"]["diagnostic"].values
    busca, melhor = [], None
    for C in GRADE_C:
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            C=C, class_weight="balanced", max_iter=5000, random_state=SEMENTE))
        clf.fit(feats["treino"], ytr)
        pv = montar_predicoes(dfs["validacao"], clf.predict_proba(feats["validacao"]))
        m = metricas_de_predicoes(pv)["imagem"]
        busca.append({"C": C, "val_macro_f1": m["macro_f1"], "val_bacc": m["acuracia_balanceada"],
                      "val_auroc": m["auroc_macro_ovr"]})
        print(f"  C={C:<7} val macroF1={m['macro_f1']:.3f} bacc={m['acuracia_balanceada']:.3f} AUROC={m['auroc_macro_ovr']:.3f}")
        if melhor is None or m["macro_f1"] > melhor[0]:
            melhor = (m["macro_f1"], C)
    C = melhor[1]

    t0 = time.perf_counter()
    clf = make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight="balanced", max_iter=5000, random_state=SEMENTE))
    clf.fit(feats["treino"], ytr)
    t_clf = time.perf_counter() - t0
    assert list(clf.classes_) == ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
    joblib.dump(clf, DIR_MODELOS / "e2_classificador.joblib")

    preds = {}
    for n in ("validacao", "teste"):
        preds[n] = montar_predicoes(dfs[n], clf.predict_proba(feats[n]))
        preds[n].to_csv(DIR_PREDICOES / f"e2_visual_congelado_{n}.csv", index=False)

    met = metricas_de_predicoes(preds["validacao"])
    n_tot = sum(len(d) for d in dfs.values())
    salvar_json({
        "experimento": "E2", "backbone": "torchvision efficientnet_b0 IMAGENET1K_V1 (congelado)",
        "dim_caracteristicas": 1280, "classificador": "StandardScaler + LogisticRegression(balanced)",
        "C_escolhido": C, "busca_C": busca,
        "tempo_leitura_imagens_s": t_leitura,
        "tempo_extracao_s": tempos, "tempo_extracao_por_imagem_ms": 1000 * sum(tempos.values()) / n_tot,
        "tempo_treino_classificador_s": t_clf,
        "tempo_treino_total_s": tempos["treino"] + t_clf,
        "memoria_gpu_pico_mib_extracao": mem_pico,
        "lote_inferencia": 64, "precisao": "fp16 (autocast)",
        "metricas_validacao": met, "ambiente": info_ambiente(),
    }, DIR_METRICAS / "e2_visual_congelado_validacao.json")
    print(f"\nC escolhido = {C}; treino do classificador {t_clf:.1f}s; pico GPU {mem_pico:.0f} MiB")
    print("VAL imagem:", resumo_linha(met["imagem"]))
    print("VAL lesao :", resumo_linha(met["lesao"]))


if __name__ == "__main__":
    main()
