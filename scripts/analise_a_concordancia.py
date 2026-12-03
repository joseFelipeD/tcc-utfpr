"""Analise A - concordancia entre agentes e comportamento da LLM integradora.

Execucao (raiz do TCC):
    .venv\\Scripts\\python scripts\\analise_a_concordancia.py

Analise descritiva (nenhuma decisao de modelo e tomada aqui). Para validacao e
teste, cruza por imagem: argmax do agente clinico (E1), do visual (E3), da
fusao ponderada (E4) e a resposta da LLM (E5 P1_direto e E5-MoMA M2).
Perguntas:
  1. Quando os agentes concordam/discordam, quem a LLM segue e quanto acerta?
  2. A LLM "resgata" casos que a fusao erra, ou o contrario? (teste de McNemar)
  3. A confianca declarada pela LLM separa acertos de erros?
  4. A LLM apenas reproduz o argmax da media das probabilidades?
Saidas: resultados/analises/A_*.csv, A_resumo.md, figuras A_*.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.comum import CLASSES, COLS_PROB, DIR_FIGURAS, DIR_PREDICOES, DIR_RESULTADOS  # noqa: E402

DIR_A = DIR_RESULTADOS / "analises"
LLMS = {"E5": "e5_llm_P1_direto_e3", "E5-MoMA": "e5_llm_MoMA_M2_e3"}
AZUL, AZUL_CLARO, CINZA, LARANJA = "#2a78d6", "#86b6ef", "#c3c2b7", "#eb6834"


def carregar(div):
    c = pd.read_csv(DIR_PREDICOES / f"e1_clinico_base_{div}.csv").set_index("img_id")
    v = pd.read_csv(DIR_PREDICOES / f"e3_visual_finetuning_s42_{div}.csv").set_index("img_id")
    f = pd.read_csv(DIR_PREDICOES / f"e4_ponderada_e3_{div}.csv").set_index("img_id")
    m = pd.read_csv(DIR_PREDICOES / f"e4_media_e3_{div}.csv").set_index("img_id")
    d = pd.DataFrame({"y": c["y_true"], "clin": c["pred"], "vis": v.loc[c.index, "pred"],
                      "fusao": f.loc[c.index, "pred"], "media": m.loc[c.index, "pred"],
                      "conf_clin": c[COLS_PROB].max(1), "conf_vis": v.loc[c.index, COLS_PROB].max(1)})
    for nome, arq in LLMS.items():
        p = pd.read_csv(DIR_PREDICOES / f"{arq}_{div}.csv").set_index("img_id").loc[c.index]
        d[nome] = p["pred"]
        d[f"{nome}_conf"] = p["confianca"]
    return d


def categoria(r):
    if r["clin"] == r["vis"]:
        return "concordam, certos" if r["clin"] == r["y"] else "concordam, errados"
    if r["clin"] == r["y"]:
        return "discordam, so clinico certo"
    if r["vis"] == r["y"]:
        return "discordam, so visual certo"
    return "discordam, ambos errados"


ORDEM = ["concordam, certos", "concordam, errados", "discordam, so clinico certo",
         "discordam, so visual certo", "discordam, ambos errados"]


def mcnemar(a_certo, b_certo):
    b = int((a_certo & ~b_certo).sum())  # a acerta, b erra
    c = int((~a_certo & b_certo).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def main():
    DIR_A.mkdir(parents=True, exist_ok=True)
    md = ["# Analise A - concordancia entre agentes e comportamento da LLM\n",
          "Agentes: E1 (clinico) e E3 (visual, semente 42). Fusao: E4 ponderada (w=0,6). "
          "LLM: E5 P1_direto e E5-MoMA M2 (ambos com E3).\n"]
    for div in ("validacao", "teste"):
        d = carregar(div)
        d["cat"] = d.apply(categoria, axis=1)
        linhas = []
        for cat in ORDEM:
            s = d[d["cat"] == cat]
            if not len(s):
                continue
            lin = {"categoria": cat, "n": len(s), "pct": len(s) / len(d)}
            for met in ("fusao", "E5", "E5-MoMA"):
                lin[f"acerto_{met}"] = (s[met] == s["y"]).mean()
            for met in ("E5", "E5-MoMA", "fusao"):
                lin[f"{met}_segue_clin"] = (s[met] == s["clin"]).mean()
                lin[f"{met}_segue_vis"] = (s[met] == s["vis"]).mean()
                lin[f"{met}_outra"] = ((s[met] != s["clin"]) & (s[met] != s["vis"])).mean()
            linhas.append(lin)
        tab = pd.DataFrame(linhas)
        tab.to_csv(DIR_A / f"A_categorias_{div}.csv", index=False)

        # quando discordam: segue o agente mais confiante?
        disc = d[d["clin"] != d["vis"]].copy()
        disc["mais_conf"] = np.where(disc["conf_clin"] >= disc["conf_vis"], disc["clin"], disc["vis"])
        segue_mais_conf = {m: float((disc[m] == disc["mais_conf"]).mean()) for m in ("E5", "E5-MoMA", "fusao")}
        segue = {m: ((disc[m] == disc["vis"]).mean(), (disc[m] == disc["clin"]).mean()) for m in ("fusao", "E5", "E5-MoMA")}
        acerto_mais_conf = float((disc["mais_conf"] == disc["y"]).mean())

        # resgates x perdas (McNemar) vs fusao e vs visual
        certo = {m: (d[m] == d["y"]).values for m in ("clin", "vis", "fusao", "media", "E5", "E5-MoMA")}
        testes = []
        for a, b in (("E5", "fusao"), ("E5", "vis"), ("E5", "clin"), ("E5-MoMA", "E5"), ("E5-MoMA", "fusao")):
            n_ab, n_ba, p = mcnemar(certo[a], certo[b])
            testes.append({"A": a, "B": b, "A_certo_B_errado": n_ab, "A_errado_B_certo": n_ba, "p_mcnemar_exato": p})
        tt = pd.DataFrame(testes)
        tt.to_csv(DIR_A / f"A_mcnemar_{div}.csv", index=False)

        # confianca declarada
        conf = []
        for m in ("E5", "E5-MoMA"):
            ok = (d[m] == d["y"]).astype(int)
            cf = d[f"{m}_conf"].astype(float)
            bins = pd.cut(cf, [0, 0.6, 0.7, 0.8, 0.9, 1.0001], right=False)
            cal = d.assign(ok=ok, faixa=bins).groupby("faixa", observed=True)["ok"].agg(["count", "mean"])
            cal.to_csv(DIR_A / f"A_calibracao_{m}_{div}.csv")
            conf.append({"metodo": m, "conf_media_acertos": cf[ok == 1].mean(), "conf_media_erros": cf[ok == 0].mean(),
                         "auroc_conf_vs_acerto": roc_auc_score(ok, cf) if ok.nunique() > 1 else np.nan,
                         "n_valores_distintos_conf": cf.nunique()})
        conf = pd.DataFrame(conf)

        # LLM reproduz a media?
        igual_media = {m: float((d[m] == d["media"]).mean()) for m in ("E5", "E5-MoMA")}
        igual_fusao = {m: float((d[m] == d["fusao"]).mean()) for m in ("E5", "E5-MoMA")}

        # matriz de transicao: o que a LLM faz com SCC verdadeiro
        scc = d[d["y"] == "SCC"]
        trans_scc = pd.DataFrame({m: scc[m].value_counts() for m in ("clin", "vis", "fusao", "E5", "E5-MoMA")}).fillna(0).astype(int)
        trans_scc.to_csv(DIR_A / f"A_transicao_SCC_{div}.csv")

        md.append(f"\n## {div.capitalize()} ({len(d)} imagens)\n")
        md.append("### Categorias de concordancia entre agentes (argmax)\n")
        cols = ["categoria", "n", "pct", "acerto_fusao", "acerto_E5", "acerto_E5-MoMA", "E5_segue_clin", "E5_segue_vis", "E5_outra"]
        md.append(tab[cols].to_markdown(index=False, floatfmt=".2f"))
        md.append(f"\n\nQuando os agentes discordam ({len(disc)} imagens): o agente mais confiante acerta "
                  f"{acerto_mais_conf:.2f}; a LLM (E5) segue o mais confiante em {segue_mais_conf['E5']:.2f}, "
                  f"o E5-MoMA em {segue_mais_conf['E5-MoMA']:.2f} e a fusao em {segue_mais_conf['fusao']:.2f}.\n")
        md.append("\nNas discordancias, fracao de respostas iguais ao agente visual / ao agente clinico: "
                  + "; ".join(f"{m} {v:.2f} / {c:.2f}" for m, (v, c) in segue.items()) + ".\n")
        md.append(f"\nConcordancia da resposta da LLM com o argmax da media simples das probabilidades: "
                  f"E5 {igual_media['E5']:.2f}, E5-MoMA {igual_media['E5-MoMA']:.2f}; com a fusao ponderada: "
                  f"E5 {igual_fusao['E5']:.2f}, E5-MoMA {igual_fusao['E5-MoMA']:.2f}.\n")
        md.append("\n### Acertos discordantes (teste de McNemar exato)\n")
        md.append(tt.to_markdown(index=False, floatfmt=".3f"))
        md.append("\n\n### Confianca declarada pela LLM\n")
        md.append(conf.to_markdown(index=False, floatfmt=".3f"))
        md.append("\n\n### Imagens com SCC verdadeiro: classe predita por metodo\n")
        md.append(trans_scc.to_markdown())
        md.append("\n")

        if div == "teste":
            fig, ax = plt.subplots(figsize=(8, 3.6))
            x = np.arange(len(tab))
            w = 0.27
            for k, (met, cor, rot) in enumerate((("fusao", AZUL, "Fusao ponderada (E4)"),
                                                 ("E5", LARANJA, "LLM (E5)"),
                                                 ("E5-MoMA", CINZA, "LLM 2 estagios (E5-MoMA)"))):
                ax.bar(x + (k - 1) * w, tab[f"acerto_{met}"], w, color=cor, label=rot, edgecolor="white", linewidth=1.5)
            ax.set_xticks(x, [f"{c.replace(', ', chr(10))}\n(n={n})" for c, n in zip(tab["categoria"], tab["n"])],
                          fontsize=8)
            ax.set_ylabel("Taxa de acerto")
            ax.set_ylim(0, 1.05)
            ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
            ax.grid(axis="y", color="#e6e5e0")
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title("Acerto por situacao de concordancia entre os agentes (teste)", fontsize=10, loc="left")
            fig.savefig(DIR_FIGURAS / "A_acerto_por_concordancia_teste.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
    (DIR_A / "A_resumo.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
