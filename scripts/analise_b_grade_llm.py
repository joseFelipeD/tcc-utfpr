"""Analise da etapa B: grade LLM x agente visual (prompt P1_direto fixo).

Execucao: .venv\\Scripts\\python scripts\\analise_b_grade_llm.py

Para cada combinacao (LLM, agente visual com fine-tuning s42):
- macro-F1 na validacao e no teste (por imagem), IC 95% bootstrap por paciente;
- diferenca pareada no teste vs. (a) agente visual isolado e (b) fusao simples E4 com a
  regra escolhida NA VALIDACAO para aquele agente visual;
- vies de integracao: nas discordancias entre agentes, fracao de respostas iguais ao
  agente visual / ao clinico (analise A generalizada);
- respostas invalidas e latencia media.
Tambem resume a checagem de robustez do prompt (P2_raciocinio, so validacao, agente E3).
Nenhuma escolha de modelo e feita com o teste; a grade e relatada inteira.
Saidas: resultados/tabelas/b_grade_llm.{csv,md}, resultados/figuras/b_grade_*.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.comum import CLASSES, DIR_FIGURAS, DIR_METRICAS, DIR_PREDICOES, DIR_RESULTADOS, SEMENTE  # noqa: E402

LLMS = {"llama31_8b": ("e5_llm_", "Llama 3.1 8B"), "qwen25_7b": ("e5_qwen25_7b_", "Qwen2.5 7B"),
        "llama32_3b": ("e5_llama32_3b_", "Llama 3.2 3B"), "gemma2_9b": ("e5_gemma2_9b_", "Gemma 2 9B")}
VISUAIS = {"e3": ("e3_visual_finetuning_s42", "EfficientNet-B0"), "convnext": ("v_convnext_tiny_ft_s42", "ConvNeXt-Tiny"),
           "resnet50": ("v_resnet50_ft_s42", "ResNet-50"), "vitb16": ("v_vit_b_16_ft_s42", "ViT-B/16"),
           "dinov2": ("v_dinov2_vits14_ft_s42", "DINOv2 ViT-S/14")}
N_BOOT = 2000


def ler(stem, div):
    p = DIR_PREDICOES / f"{stem}_{div}.csv"
    return pd.read_csv(p).set_index("img_id") if p.exists() else None


def mf1(yt, yp):
    return f1_score(yt, yp, labels=CLASSES, average="macro", zero_division=0)


def main():
    e4 = json.loads((DIR_METRICAS / "e4_fusao_validacao.json").read_text(encoding="utf-8"))
    clin = {d: ler("e1_clinico_base", d) for d in ("validacao", "teste")}
    ordem = clin["teste"].index
    pac = clin["teste"]["patient_id"].values
    idx_pac = pd.Series(range(len(pac))).groupby(pac).indices
    pacs = np.array(list(idx_pac))
    rng = np.random.default_rng(SEMENTE)
    amostras = [np.concatenate([idx_pac[p] for p in rng.choice(pacs, len(pacs), replace=True)]) for _ in range(N_BOOT)]
    yt = clin["teste"]["y_true"].values

    def boot(pred):
        return np.array([mf1(yt[i], pred[i]) for i in amostras])

    linhas = []
    for vis, (stem_v, nome_v) in VISUAIS.items():
        v = {d: ler(stem_v, d) for d in ("validacao", "teste")}
        if v["teste"] is None:
            continue
        regras = [k for k in e4 if k.endswith(f"_{vis}") and not k.startswith("curva") and k.split("_")[0] in ("media", "ponderada", "produto")
                  and k == f"{k.split('_')[0]}_{vis}"]
        r4 = max(regras, key=lambda k: e4[k]["metricas_validacao"]["imagem"]["macro_f1"])
        f4 = ler(f"e4_{r4}", "teste").loc[ordem]
        pv_t = v["teste"].loc[ordem]["pred"].values
        b_vis, b_e4 = boot(pv_t), boot(f4["pred"].values)
        for llm, (pref, nome_l) in LLMS.items():
            tag = f"{pref}P1_direto_{vis}"
            L = {d: ler(tag, d) for d in ("validacao", "teste")}
            if L["teste"] is None or L["validacao"] is None:
                continue
            lt = L["teste"].loc[ordem]
            pl = lt["pred"].values
            b_l = boot(pl)
            ct, vt = clin["teste"].loc[ordem]["pred"].values, pv_t
            disc = ct != vt
            js = DIR_METRICAS / f"{tag}_teste.json"
            jj = json.loads(js.read_text(encoding="utf-8")) if js.exists() else {}
            linhas.append({
                "llm": llm, "LLM": nome_l, "visual": vis, "Agente visual": nome_v,
                "val_macro_f1": mf1(L["validacao"]["y_true"], L["validacao"]["pred"]),
                "teste_macro_f1": mf1(yt, pl), "ic_inf": np.percentile(b_l, 2.5), "ic_sup": np.percentile(b_l, 97.5),
                "teste_visual": mf1(yt, pv_t), "e4_regra": r4.split("_")[0], "teste_e4": mf1(yt, f4["pred"].values),
                "dif_vs_visual": mf1(yt, pl) - mf1(yt, pv_t),
                "dif_vs_visual_ic": f"[{np.percentile(b_l - b_vis, 2.5):.3f}; {np.percentile(b_l - b_vis, 97.5):.3f}]",
                "dif_vs_e4": mf1(yt, pl) - mf1(yt, f4['pred'].values),
                "dif_vs_e4_ic": f"[{np.percentile(b_l - b_e4, 2.5):.3f}; {np.percentile(b_l - b_e4, 97.5):.3f}]",
                "p_boot_llm_ge_e4": float((b_l - b_e4 >= 0).mean()),
                "disc_segue_visual": float((pl[disc] == vt[disc]).mean()), "disc_segue_clinico": float((pl[disc] == ct[disc]).mean()),
                "e4_disc_segue_visual": float((f4["pred"].values[disc] == vt[disc]).mean()),
                "f1_SCC": f1_score(yt, pl, labels=["SCC"], average="macro", zero_division=0),
                "invalidas": int((lt["pred"] == "INVALIDA").sum()), "latencia_s": jj.get("latencia_media_s"),
            })
    df = pd.DataFrame(linhas)
    out = DIR_RESULTADOS / "tabelas"
    df.to_csv(out / "b_grade_llm.csv", index=False)

    # robustez do prompt (P2 x P1, validacao, E3)
    rob = []
    for llm, (pref, nome_l) in LLMS.items():
        r = {"LLM": nome_l}
        for p in ("P1_direto", "P2_raciocinio"):
            L = ler(f"{pref}{p}_e3", "validacao")
            r[p] = mf1(L["y_true"], L["pred"]) if L is not None else np.nan
        rob.append(r)
    rob = pd.DataFrame(rob)
    rob.to_csv(out / "b_robustez_prompt.csv", index=False)

    txt = ["# Etapa B: LLM integradora x agente visual (prompt P1_direto, fine-tuning s42)\n",
           "Macro-F1 por imagem. IC 95% e diferencas por bootstrap pareado por paciente (2000 replicas). "
           "E4 = fusao simples com a regra escolhida na validacao para cada agente visual.\n",
           "| LLM | Agente visual | Macro-F1 val | Macro-F1 teste [IC 95%] | Visual so (teste) | E4 (teste) | LLM - visual [IC] | LLM - E4 [IC] | Discord.: segue visual / clinico | Inval. | Latencia (s) |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        txt.append(f"| {r['LLM']} | {r['Agente visual']} | {r['val_macro_f1']:.3f} | {r['teste_macro_f1']:.3f} [{r['ic_inf']:.3f}; {r['ic_sup']:.3f}] | "
                   f"{r['teste_visual']:.3f} | {r['teste_e4']:.3f} ({r['e4_regra']}) | {r['dif_vs_visual']:+.3f} {r['dif_vs_visual_ic']} | "
                   f"{r['dif_vs_e4']:+.3f} {r['dif_vs_e4_ic']} | {r['disc_segue_visual']:.2f} / {r['disc_segue_clinico']:.2f} | "
                   f"{r['invalidas']} | {r['latencia_s'] or float('nan'):.2f} |")
    txt += ["\n## Robustez do prompt (validacao, agente E3)\n", rob.to_markdown(index=False, floatfmt=".3f")]
    if len(df):
        txt += ["\n## Medias por LLM (5 agentes visuais)\n",
                df.groupby("LLM")[["val_macro_f1", "teste_macro_f1", "dif_vs_visual", "dif_vs_e4", "disc_segue_visual"]].mean()
                .to_markdown(floatfmt=".3f")]
    (out / "b_grade_llm.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))

    if len(df):
        piv = df.pivot(index="LLM", columns="Agente visual", values="teste_macro_f1")
        fig, ax = plt.subplots(figsize=(8, 0.6 * len(piv) + 1.4))
        im = ax.imshow(piv.values, cmap="Blues", vmin=0.5, vmax=0.8, aspect="auto")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9, color="white" if val > 0.68 else "#0b0b0b")
        ax.set_xticks(range(piv.shape[1]), piv.columns, fontsize=8)
        ax.set_yticks(range(piv.shape[0]), piv.index)
        ax.spines[:].set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.03, label="Macro-F1 (teste)")
        ax.set_title("LLM integradora x agente visual (teste, por imagem)", fontsize=10, loc="left")
        fig.savefig(DIR_FIGURAS / "b_grade_llm_teste.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
