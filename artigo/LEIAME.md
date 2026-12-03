# Artigo do TCC 2

- `artigo.tex`: artigo completo, baseado no `artigo_simplificado_colunadupla.tex` do modelo oficial COENC-AP, com a opção `[semdicas]`.
- `referencias.bib`: referências no formato abnTeX2. Todas foram conferidas em fontes primárias (Crossref, arXiv, PMLR).
- `coenc-utfpr.sty` e `figuras/`: cópias do estilo e dos brasões do modelo.
- `figuras_artigo.py`: gera as figuras de resultados do artigo (`figuras/fig_*.pdf`, vetoriais e com rótulos em português). Ele só lê os arquivos de `resultados/`, sem recalcular nem alterar nada. Para gerá-las, rode na raiz do TCC: `.venv\Scripts\python artigo\figuras_artigo.py`. A Figura 1 (arquitetura) é desenhada em TikZ dentro do `artigo.tex`.
- `artigo.pdf`: versão compilada mais recente.
- `versoes/`: cópias de cada versão (`artigo_vN.pdf` e o `.tex` correspondente), para não sobrescrever as anteriores. A cada nova compilação, copie o PDF e o `.tex` com o próximo número.
- `conferencia/`: scripts que recalculam, só lendo `resultados/`, a contagem de consultas às LLMs e as métricas citadas no artigo, com as saídas em `.txt`. Rode na raiz do TCC: `.venv\Scripts\python -I artigo\conferencia\contar_consultas.py resultados` (e o mesmo para `conferir_metricas.py`).
- `figuras/fig_sensibilidade.pdf` deixou de ser usada a partir da v3 (a Tabela 6 traz a mesma informação), mas continua sendo gerada pelo script.

## Como compilar

Overleaf: use o arquivo `overleaf/artigo_v8_overleaf.zip` (New Project > Upload Project). Ele traz só o necessário: `artigo.tex`, `referencias.bib`, `coenc-utfpr.sty` e as figuras usadas. O compilador padrão (pdfLaTeX + BibTeX) deve funcionar, e o documento principal é `artigo.tex`.

Neste computador:

```
ferramentas\tectonic\tectonic.exe -X compile artigo.tex
```

O Tectonic 0.15.0 baixa sob demanda os pacotes do TeX Live. Ele usa o motor XeTeX, por isso a saída pode diferir levemente da do pdfLaTeX.

## Campos preenchidos

Desde a v8 não há mais campos em cinza: e-mails, data da defesa (9 de dezembro de 2026) e repositório (`https://github.com/joseFelipeD/tcc-utfpr`, versão v1.0.0).

## Histórico

- v2: fluxograma redesenhado, figuras vetoriais em português, texto reduzido (13 páginas).
- v3: novos cortes de repetições, Figura de sensibilidade removida, CPU (Ryzen 5 5600X), redação mais precisa sobre o uso do teste e sobre a comparação com a fusão, limitação da escolha do prompt, DINOv2 citado pela TMLR (12 páginas).
- v4: legenda da Figura 4 (custo) movida para fora da área do gráfico e rótulos dos pontos reposicionados.
- v5: ajustes da verificação externa: validação cruzada tratada como análise de robustez, justificativas da LLM descritas como não avaliadas, MoMA citado como 2026 (v. 9, art. 46), E5-MoMA descrito como adaptação, rótulos sem biópsia registrados na base e nas limitações.
- v6: referência do MoMA no padrão do modelo da UTFPR (sem a nota de data on-line); informação sobre biópsias atribuída ao artigo da base; resumo e abstract com o teste original como resultado principal e a validação cruzada como análise de robustez.
- v7: Tabela 3 identificada como configuração-base, com remissão às Seções 5.2 e 5.3; "empate" substituído por ausência de diferença significativa; números conferidos contra os registros brutos (pasta `conferencia/`).
- v8: e-mails, data da defesa e endereço do repositório preenchidos (versão para a banca).
