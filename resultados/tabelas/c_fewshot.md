# Etapa C: few-shot (6 exemplos fixos do treino, probabilidades fora da amostra)

## Validacao (decisao de ir ao teste: few-shot > zero-shot)

| LLM          | Agente visual   |   zero-shot val |   few-shot val |   diferenca | vai ao teste   |
|:-------------|:----------------|----------------:|---------------:|------------:|:---------------|
| Gemma 2 9B   | EfficientNet-B0 |           0.740 |          0.717 |      -0.022 | False          |
| Gemma 2 9B   | ConvNeXt-Tiny   |           0.756 |          0.705 |      -0.051 | False          |
| Qwen2.5 7B   | EfficientNet-B0 |           0.723 |          0.725 |       0.002 | True           |
| Qwen2.5 7B   | ConvNeXt-Tiny   |           0.729 |          0.681 |      -0.048 | False          |
| Llama 3.1 8B | EfficientNet-B0 |           0.689 |          0.718 |       0.029 | True           |
| Llama 3.1 8B | ConvNeXt-Tiny   |           0.712 |          0.695 |      -0.016 | False          |


## Teste (somente as combinacoes escolhidas na validacao)

| LLM          | Agente visual   |   few-shot teste | IC95           |   zero-shot teste | few - zero [IC]        |   E4 teste | few - E4 [IC]          | F1 SCC few / zero   |
|:-------------|:----------------|-----------------:|:---------------|------------------:|:-----------------------|-----------:|:-----------------------|:--------------------|
| Qwen2.5 7B   | EfficientNet-B0 |            0.703 | [0.582; 0.778] |             0.696 | +0.007 [-0.040; 0.053] |      0.707 | -0.005 [-0.074; 0.056] | 0.34 / 0.33         |
| Llama 3.1 8B | EfficientNet-B0 |            0.658 | [0.563; 0.724] |             0.671 | -0.012 [-0.105; 0.097] |      0.707 | -0.049 [-0.113; 0.009] | 0.28 / 0.21         |
