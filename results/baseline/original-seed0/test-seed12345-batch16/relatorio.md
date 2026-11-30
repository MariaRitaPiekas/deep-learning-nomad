# NoMaD original no subconjunto RECON

Execução `original-seed0`, semente de treino 0, 30 épocas, batch 16, 1615 exemplos de treino.

Reprodução parcial, treinada do zero com as 24 trajetórias selecionadas do RECON. A arquitetura e a função de treino dos autores foram preservadas. O checkpoint é o EMA da última época, sem seleção usando o teste.

Teste: 474 exemplos; 347 válidos para métricas de ação. Semente de avaliação: 12345.

| Métrica | Média | N | Unidade |
| --- | ---: | ---: | --- |
| distance_sq_error_steps2 | 37.031915 | 474 | steps^2 |
| gc_mse_normalized | 1.621481 | 347 | dimensionless |
| gc_ade_m | 0.316545 | 347 | m |
| gc_fde_m | 0.662641 | 347 | m |
| gc_waypoint_cosine | 0.961751 | 347 | dimensionless |
| gc_trajectory_cosine | 0.942925 | 347 | dimensionless |
| uc_mse_normalized | 1.866751 | 347 | dimensionless |
| uc_ade_m | 0.339723 | 347 | m |
| uc_fde_m | 0.718600 | 347 | m |
| uc_waypoint_cosine | 0.955510 | 347 | dimensionless |
| uc_trajectory_cosine | 0.934416 | 347 | dimensionless |
| gc_noise_mse | 0.022518 | 474 | dimensionless |
| uc_noise_mse | 0.022988 | 474 | dimensionless |
| random_noise_mse | 0.022788 | 474 | dimensionless |

Tempo de treinamento acumulado: 935.22 s. Tempo de avaliação, incluindo dados e gravação dos CSVs: 10.32 s.

SHA256 do checkpoint: `923c5380271504e496573ba10cc8f66479f58ad1715b49c107cd8ce1f345f149`.

Os CSVs usam ponto decimal e vírgula como separador. As métricas de ação excluem `action_valid=0`; MSE de ruído e de distância incluem todos os exemplos. ADE/FDE usam a escala de 0,25 m por unidade normalizada do RECON.

Uma trajetória é amostrada por modo e exemplo. Não há seleção da melhor amostra. MSE/ADE/FDE contra uma única trajetória demonstrada podem penalizar outras ações válidas, especialmente no modo exploratório. Estes resultados offline não medem sucesso ou colisões em um robô, e uma única semente de treino não estima variabilidade entre treinamentos.

O scheduler foi avançado duas vezes por época, como no loop original; o mascaramento da perda de distância também mantém o comportamento dos autores. Detalhes do protocolo: `docs/TREINAR_ORIGINAL.md`.

## Por que o NoMaD substitui BatchNorm por GroupNorm

O artigo-base Diffusion Policy, seção 3.2, justifica a troca pela estabilidade do treinamento, especialmente ao usar média móvel exponencial dos pesos (EMA). O NoMaD implementa a mesma combinação de GroupNorm e EMA, mas a versão arXiv consultada não explica essa decisão em detalhe. A aplicação dessa justificativa ao NoMaD é uma interpretação técnica fundamentada na implementação e no método-base. [Diffusion Policy](https://arxiv.org/html/2303.04137v5#S3.SS2).

BatchNorm usa estatísticas do lote no treino e estatísticas acumuladas na inferência; GroupNorm calcula estatísticas por exemplo e grupo nos dois modos. Na EMA instalada, os parâmetros são suavizados, mas os buffers da BatchNorm são copiados do modelo corrente, o que pode gerar incompatibilidade entre pesos médios e estatísticas. GroupNorm não depende desses buffers. Robustez a lotes pequenos é outra vantagem geral potencial, não uma motivação explicitamente demonstrada para o NoMaD. [BatchNorm](https://docs.pytorch.org/docs/2.9/generated/torch.nn.BatchNorm2d.html), [GroupNorm](https://docs.pytorch.org/docs/2.9/generated/torch.nn.GroupNorm.html), [Wu e He, 2018](https://arxiv.org/abs/1803.08494).

Foi preparada uma variante que troca somente as normalizações dos dois encoders EfficientNet-B0: 98 camadas GroupNorm → BatchNorm, mantendo epsilon 1e-5, U-Net, Transformer, EMA e o protocolo de treino. Os 19.049.675 parâmetros aprendíveis são preservados. A variante ainda não foi treinada; não há resultados experimentais que confirmem ou refutem a hipótese. Implementação, fontes e comandos em [NORMALIZACAO.md](../../../../docs/NORMALIZACAO.md).
