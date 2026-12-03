# E1c: modelos para o agente clinico (ordenado pelo macro-F1 de VALIDACAO)

Mesmo protocolo do E1; escolha de hiperparametros na validacao; teste avaliado uma vez.

| modelo                         |   n_configuracoes |   val_macro_f1 |   teste_macro_f1 | teste_ic95     | dif_vs_RF_teste        |   teste_bacc |   teste_auroc |   teste_f1_SCC |   teste_f1_MEL |   tempo_treino_s |
|:-------------------------------|------------------:|---------------:|-----------------:|:---------------|:-----------------------|-------------:|--------------:|---------------:|---------------:|-----------------:|
| XGBoost                        |                 8 |          0.640 |            0.529 | [0.455; 0.603] | -0.036 [-0.105; 0.045] |        0.566 |         0.864 |          0.385 |          0.222 |            0.205 |
| CatBoost                       |                 8 |          0.627 |            0.578 | [0.481; 0.653] | +0.013 [-0.075; 0.110] |        0.640 |         0.882 |          0.378 |          0.455 |            1.277 |
| Random Forest                  |                36 |          0.624 |            0.565 | [0.462; 0.642] | +0.000 [0.000; 0.000]  |        0.579 |         0.889 |          0.361 |          0.571 |            1.082 |
| LightGBM                       |                 8 |          0.614 |            0.520 | [0.442; 0.604] | -0.044 [-0.126; 0.046] |        0.537 |         0.870 |          0.358 |          0.182 |            0.229 |
| Regressao logistica            |                 7 |          0.601 |            0.547 | [0.458; 0.624] | -0.017 [-0.071; 0.036] |        0.604 |         0.873 |          0.350 |          0.421 |            0.050 |
| HistGradientBoosting (sklearn) |                 8 |          0.582 |            0.508 | [0.424; 0.596] | -0.057 [-0.141; 0.033] |        0.510 |         0.843 |          0.357 |          0.200 |            3.349 |


## Hiperparametros escolhidos

| modelo                         | melhores_parametros                                                                                                        |
|:-------------------------------|:---------------------------------------------------------------------------------------------------------------------------|
| XGBoost                        | {'learning_rate': 0.1, 'max_depth': 3, 'n_estimators': 200}                                                                |
| CatBoost                       | {'learning_rate': 0.03, 'depth': 4, 'iterations': 800}                                                                     |
| Random Forest                  | {'n_estimators': 500, 'max_depth': 8, 'min_samples_leaf': 1, 'max_features': 'sqrt', 'class_weight': 'balanced_subsample'} |
| LightGBM                       | {'learning_rate': 0.03, 'num_leaves': 15, 'n_estimators': 200}                                                             |
| Regressao logistica            | {'C': 0.3}                                                                                                                 |
| HistGradientBoosting (sklearn) | {'learning_rate': 0.03, 'max_depth': None, 'min_samples_leaf': 20}                                                         |
