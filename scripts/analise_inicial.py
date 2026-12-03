
from pathlib import Path
import pandas as pd

base = Path("dados/pad_ufes_20")
df = pd.read_csv(base / "metadata.csv")

print("Quantidade de registros:", len(df))
print("Pacientes:", df["patient_id"].nunique())
print("Lesoes:", df["lesion_id"].nunique())

print("\nColunas disponiveis:")
print(df.columns.tolist())

print("\nDistribuicao dos diagnosticos:")
print(df["diagnostic"].value_counts())

print("\nDados ausentes (%):")
print((df.isna().mean() * 100).round(2))


from pathlib import Path
import pandas as pd

# Localizar as imagens
arquivos = list(base.rglob("*.png"))

# Examinar exemplos reais
print("\nPrimeiros IDs do metadata.csv:")
print(df["img_id"].head(5).tolist())

print("\nPrimeiros arquivos encontrados:")
for arquivo in arquivos[:5]:
    print(arquivo.name)

# Normalizar os identificadores
ids = (
    df["img_id"]
    .astype(str)
    .str.strip()
    .str.replace("\\", "/", regex=False)
    .str.split("/")
    .str[-1]
    .str.replace(r"(?i)\.png$", "", regex=True)
    .str.lower()
)

# Criar índice das imagens
mapa_imagens = {
    arquivo.stem.strip().lower(): arquivo
    for arquivo in arquivos
}

# Conferir correspondência
encontradas = ids.isin(mapa_imagens)

print("\nTotal de imagens:", len(arquivos))
print("Registros associados:", encontradas.sum())
print("Registros sem associação:", (~encontradas).sum())

if (~encontradas).any():
    print("\nExemplos sem associação:")
    print(df.loc[~encontradas, "img_id"].head(10).tolist())

# Guardar o caminho das imagens associadas
df["image_path"] = [
    str(mapa_imagens.get(img_id, ""))
    for img_id in ids
]

# Exportar somente se todas as imagens forem encontradas
if encontradas.all():
    saida = Path("resultados")
    saida.mkdir(parents=True, exist_ok=True)

    df.to_csv(saida / "metadata_validado.csv", index=False)
    print("\nArquivo metadata_validado.csv criado!")
