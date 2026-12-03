"""Estruturacao textual das saidas dos agentes especialistas.

Converte, para cada imagem, (i) as informacoes clinicas relevantes,
(ii) as probabilidades do agente clinico e (iii) as probabilidades do agente
visual em um bloco de texto padronizado, que e a entrada da LLM integradora.

Regras:
- NAO inclui diagnostico verdadeiro, "biopsed", identificadores (patient_id,
  lesion_id, img_id) ou qualquer campo que revele o rotulo.
- Usa apenas as variaveis clinicas do conjunto "base" (completas), evitando o
  padrao de ausencia das variaveis estendidas (associado a biopsia).
- Os sintomas sao descritos como texto, mas pertencem a modalidade de
  metadados clinicos (nao sao uma terceira modalidade).
- O texto esta em ingles porque o Llama 3.1 8B Instruct apresenta melhor
  desempenho nesse idioma. A versao do formato e registrada em VERSAO_FORMATO.
"""
from __future__ import annotations

import pandas as pd

from .comum import CLASSES, COLS_PROB

VERSAO_FORMATO = "v1"

NOMES_EN = {
    "ACK": "actinic keratosis",
    "BCC": "basal cell carcinoma",
    "MEL": "melanoma",
    "NEV": "melanocytic nevus",
    "SCC": "squamous cell carcinoma",
    "SEK": "seborrheic keratosis",
}

SINTOMAS = [
    ("itch", "Itching"),
    ("grew", "Lesion has grown"),
    ("hurt", "Pain"),
    ("changed", "Lesion has changed"),
    ("bleed", "Bleeding"),
    ("elevation", "Elevation"),
]

_SIMNAO = {"True": "yes", "False": "no", "UNK": "unknown", "nan": "unknown"}


def _fmt_probs(linha: pd.Series) -> str:
    pares = sorted(((c, float(linha[f"prob_{c}"])) for c in CLASSES), key=lambda t: -t[1])
    return ", ".join(f"{c} {p:.2f}" for c, p in pares)


def texto_caso(clinico: pd.Series, prob_clinico: pd.Series, prob_visual: pd.Series,
               nome_visual: str = "EfficientNet-B0") -> str:
    """Monta o bloco textual de um caso (uma imagem).

    clinico: linha do CSV de divisao (usa apenas age, region e sintomas).
    prob_clinico / prob_visual: linhas dos CSVs de predicao (colunas prob_*).
    """
    regiao = str(clinico["region"]).lower().replace("_", " ")
    sint = "\n".join(f"- {rotulo}: {_SIMNAO.get(str(clinico[col]), 'unknown')}" for col, rotulo in SINTOMAS)
    return (
        "## Clinical information\n"
        f"- Age: {int(clinico['age'])} years\n"
        f"- Anatomical region: {regiao}\n"
        f"{sint}\n\n"
        "## Specialist agent outputs (class probabilities, sorted)\n"
        f"- Clinical agent (Random Forest on clinical data): {_fmt_probs(prob_clinico)}\n"
        f"- Image agent ({nome_visual} on the lesion photograph): {_fmt_probs(prob_visual)}\n"
    )


def montar_casos(df_divisao: pd.DataFrame, pred_clinico: pd.DataFrame, pred_visual: pd.DataFrame,
                 nome_visual: str = "EfficientNet-B0") -> pd.DataFrame:
    """Associa as tres fontes por img_id e devolve DataFrame com img_id e texto."""
    pc = pred_clinico.set_index("img_id")[COLS_PROB]
    pv = pred_visual.set_index("img_id")[COLS_PROB]
    faltam = set(df_divisao["img_id"]) - set(pc.index) - set(pv.index)
    if faltam:
        raise ValueError(f"{len(faltam)} imagens sem predicao")
    textos = [texto_caso(r, pc.loc[r["img_id"]], pv.loc[r["img_id"]], nome_visual)
              for _, r in df_divisao.iterrows()]
    out = pd.DataFrame({"img_id": df_divisao["img_id"].values, "texto": textos})
    for proibido in ("diagnostic", "biopsed", "PAT_"):
        assert not out["texto"].str.contains(proibido).any(), proibido
    return out
