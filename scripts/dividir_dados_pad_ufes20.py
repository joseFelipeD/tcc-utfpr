"""Separa PAD-UFES-20 por paciente em treino/validacao/teste.

Execucao (na raiz do projeto TCC):
    py scripts/dividir_dados_pad_ufes20.py

Entrada:
    resultados/metadata_validado.csv
Saidas:
    resultados/treino.csv
    resultados/validacao.csv
    resultados/teste.csv
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

origem = Path("resultados/metadata_validado.csv")
saida = Path("resultados")

if not origem.exists():
    raise SystemExit(f"Arquivo nao encontrado: {origem}. Execute na pasta raiz do TCC.")

df = pd.read_csv(origem)
obrigatorias = {"patient_id", "diagnostic", "img_id", "image_path"}
faltantes = obrigatorias - set(df.columns)
if faltantes:
    raise SystemExit(f"Colunas ausentes: {', '.join(sorted(faltantes))}")
if df[["patient_id", "diagnostic", "img_id"]].isna().any().any():
    raise SystemExit("Existem valores ausentes em patient_id, diagnostic ou img_id.")
if df["img_id"].duplicated().any():
    raise SystemExit("Existem img_id duplicados. Verifique os metadados antes de dividir.")

# Sete grupos de folds resultam em aproximadamente 71% / 14% / 14%.
# Os percentuais reais podem variar para respeitar a separacao por paciente.
divisor = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
folds = list(divisor.split(df, y=df["diagnostic"], groups=df["patient_id"]))

indices_teste = folds[0][1]
indices_validacao = folds[1][1]
indices_treino = [i for j in range(2, 7) for i in folds[j][1]]

partes = {
    "treino": df.iloc[indices_treino].copy(),
    "validacao": df.iloc[indices_validacao].copy(),
    "teste": df.iloc[indices_teste].copy(),
}

# Garantir que nao haja pacientes repetidos entre as divisoes.
ids = {nome: set(parte["patient_id"]) for nome, parte in partes.items()}
for primeiro, segundo in [("treino", "validacao"), ("treino", "teste"), ("validacao", "teste")]:
    if ids[primeiro] & ids[segundo]:
        raise SystemExit(f"ERRO: pacientes compartilhados entre {primeiro} e {segundo}.")

classes = set(df["diagnostic"])
for nome, parte in partes.items():
    if set(parte["diagnostic"]) != classes:
        faltam = classes - set(parte["diagnostic"])
        raise SystemExit(
            f"A divisao '{nome}' nao contem todas as classes: {sorted(faltam)}. "
            "Nao use essa divisao; entre em contato para ajustar o metodo."
        )

if sum(len(parte) for parte in partes.values()) != len(df):
    raise SystemExit("ERRO: a divisao perdeu ou duplicou registros.")

for nome, parte in partes.items():
    parte.to_csv(saida / f"{nome}.csv", index=False)
    print(f"{nome.capitalize()}: {len(parte)} imagens, "
          f"{parte['patient_id'].nunique()} pacientes "
          f"({len(parte) / len(df):.1%} do total)")

print("\nQuantidade de imagens por classe:")
contagens = pd.DataFrame({
    nome: parte["diagnostic"].value_counts() for nome, parte in partes.items()
}).fillna(0).astype(int).sort_index()
print(contagens.to_string())
print("\nVerificacao: nenhum paciente aparece em mais de uma divisao.")
print("Arquivos gerados em resultados/: treino.csv, validacao.csv, teste.csv")
