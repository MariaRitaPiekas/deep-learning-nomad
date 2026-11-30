# NoMaD com BatchNorm nos encoders visuais no subconjunto RECON

Execução `batchnorm-seed0`, semente de treino 0, 30 épocas, batch 16, 1615 exemplos de treino.

Reprodução parcial, treinada do zero com as 24 trajetórias selecionadas do RECON. A função de treino dos autores foi preservada; GroupNorm foi substituída pela BatchNorm das duas EfficientNet-B0, com epsilon 1e-5 igual ao baseline. A GroupNorm da U-Net e a LayerNorm do Transformer foram mantidas. O checkpoint é o EMA da última época, sem seleção usando o teste.

Teste: 474 exemplos; 347 válidos para métricas de ação. Semente de avaliação: 12345.

| Métrica | Média | N | Unidade |
| --- | ---: | ---: | --- |
| distance_sq_error_steps2 | 37.003826 | 474 | steps^2 |
| gc_mse_normalized | 1.358735 | 347 | dimensionless |
| gc_ade_m | 0.293805 | 347 | m |
| gc_fde_m | 0.608480 | 347 | m |
| gc_waypoint_cosine | 0.967606 | 347 | dimensionless |
| gc_trajectory_cosine | 0.951896 | 347 | dimensionless |
| uc_mse_normalized | 1.393210 | 347 | dimensionless |
| uc_ade_m | 0.299975 | 347 | m |
| uc_fde_m | 0.621447 | 347 | m |
| uc_waypoint_cosine | 0.966513 | 347 | dimensionless |
| uc_trajectory_cosine | 0.951132 | 347 | dimensionless |
| gc_noise_mse | 0.020004 | 474 | dimensionless |
| uc_noise_mse | 0.020271 | 474 | dimensionless |
| random_noise_mse | 0.020091 | 474 | dimensionless |

Tempo de treinamento acumulado: 870.47 s. Tempo de avaliação, incluindo dados e gravação dos CSVs: 10.28 s.

SHA256 do checkpoint: `2fff35b73ad81cd9c6c91170066c37d558d6169b935ae85016b29dbc5be672ef`.

Os CSVs usam ponto decimal e vírgula como separador. As métricas de ação excluem `action_valid=0`; MSE de ruído e de distância incluem todos os exemplos. ADE/FDE usam a escala de 0,25 m por unidade normalizada do RECON.

Uma trajetória é amostrada por modo e exemplo. Não há seleção da melhor amostra. MSE/ADE/FDE contra uma única trajetória demonstrada podem penalizar outras ações válidas, especialmente no modo exploratório. Estes resultados offline não medem sucesso ou colisões em um robô, e uma única semente de treino não estima variabilidade entre treinamentos.

O scheduler foi avançado duas vezes por época, como no loop original; o mascaramento da perda de distância também mantém o comportamento dos autores. Detalhes do protocolo: `docs/TREINAR_ORIGINAL.md`.

Justificativa, fontes e protocolo da troca de normalização: [NORMALIZACAO.md](../../../../docs/NORMALIZACAO.md).
