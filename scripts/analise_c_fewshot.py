"""Analise da etapa C (few-shot com 6 exemplos fixos do treino).

Execucao: .venv\\Scripts\\python scripts\\analise_c_fewshot.py
Validacao: todas as 6 combinacoes (3 LLMs x E3/ConvNeXt), zero-shot x few-shot.
Teste: so as combinacoes em que o few-shot superou o zero-shot na validacao
(resultados/fewshot/decisao_teste.txt), com diferencas pareadas (bootstrap por paciente)
contra o zero-shot correspondente e contra a fusao E4 escolhida na validacao.
Saida: resultados/tabelas/c_fewshot.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.comum import CLASSES, DIR_PREDICOES, DIR_RESULTADOS, SEMENTE  # noqa: E402

PREF = {"gemma2_9b": ("e5_gemma2_9b_", "Gemma 2 9B"), "qwen25_7b": ("e5_qwen25_7b_", "Qwen2.5 7B"),
        "llama31_8b": ("e5_llm_", "Llama 3.1 8B")}
VIS = {"e3": ("EfficientNet-B0", "e4_ponderada_e3"), "convnext": ("ConvNeXt-Tiny", "e4_produto_convnext")}


def mf1(d):
    return f1_score(d["y_true"], d["pred"], labels=CLASSES, average="macro", zero_division=0)


def ler(t, div):
    p = DIR_PREDICOES / f"{t}_{div}.csv"
    return pd.read_csv(p).set_index("img_id") if p.exists() else None


def main():
    val = []
    for llm, (p, nome) in PREF.items():
        for vis, (nv, _) in VIS.items():
            zs, fs = ler(f"{p}P1_direto_{vis}", "validacao"), ler(f"{p}P1_direto_{vis}_fs6", "validacao")
            if zs is None or fs is None:
                continue
            val.append({"LLM": nome, "Agente visual": nv, "zero-shot val": mf1(zs), "few-shot val": mf1(fs),
                        "diferenca": mf1(fs) - mf1(zs), "vai ao teste": mf1(fs) > mf1(zs)})
    val = pd.DataFrame(val)

    ref = ler("e1_clinico_base", "teste")
    ordem, pac = ref.index, ref["patient_id"].values
    idx = pd.Series(range(len(pac))).groupby(pac).indices
    pacs = np.array(list(idx))
    rng = np.random.default_rng(SEMENTE)
    amostras = [np.concatenate([idx[q] for q in rng.choice(pacs, len(pacs), replace=True)]) for _ in range(2000)]
    yt = ref["y_true"].values
    boot = lambda pr: np.array([f1_score(yt[i], pr[i], labels=CLASSES, average="macro", zero_division=0) for i in amostras])  # noqa: E731

    tes = []
    for llm, (p, nome) in PREF.items():
        for vis, (nv, e4) in VIS.items():
            fs = ler(f"{p}P1_direto_{vis}_fs6", "teste")
            if fs is None:
                continue
            zs, f4 = ler(f"{p}P1_direto_{vis}", "teste").loc[ordem], ler(e4, "teste").loc[ordem]
            fs = fs.loc[ordem]
            bf, bz, b4 = boot(fs["pred"].values), boot(zs["pred"].values), boot(f4["pred"].values)
            tes.append({"LLM": nome, "Agente visual": nv, "few-shot teste": mf1(fs),
                        "IC95": f"[{np.percentile(bf, 2.5):.3f}; {np.percentile(bf, 97.5):.3f}]",
                        "zero-shot teste": mf1(zs), "few - zero [IC]": f"{mf1(fs) - mf1(zs):+.3f} [{np.percentile(bf - bz, 2.5):.3f}; {np.percentile(bf - bz, 97.5):.3f}]",
                        "E4 teste": mf1(f4), "few - E4 [IC]": f"{mf1(fs) - mf1(f4):+.3f} [{np.percentile(bf - b4, 2.5):.3f}; {np.percentile(bf - b4, 97.5):.3f}]",
                        "F1 SCC few / zero": f"{f1_score(yt, fs['pred'], labels=['SCC'], average='macro'):.2f} / "
                                              f"{f1_score(yt, zs['pred'], labels=['SCC'], average='macro'):.2f}"})
    tes = pd.DataFrame(tes)
    txt = ["# Etapa C: few-shot (6 exemplos fixos do treino, probabilidades fora da amostra)\n",
           "## Validacao (decisao de ir ao teste: few-shot > zero-shot)\n", val.to_markdown(index=False, floatfmt=".3f"),
           "\n\n## Teste (somente as combinacoes escolhidas na validacao)\n", tes.to_markdown(index=False, floatfmt=".3f")]
    (DIR_RESULTADOS / "tabelas" / "c_fewshot.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
