# GroupNorm e BatchNorm no NoMaD

O NoMaD cria dois encoders EfficientNet-B0 e troca suas BatchNorm2d por GroupNorm. A justificativa técnica mais direta vem do método-base Diffusion Policy: a seção 3.2 declara que essa troca melhora a estabilidade, especialmente quando o treinamento usa média móvel exponencial dos pesos, ou EMA. O NoMaD implementa a mesma combinação de GroupNorm e EMA; a versão arXiv consultada não apresenta uma justificativa detalhada para essa escolha. Portanto, a ligação causal para o NoMaD é uma interpretação fundamentada na implementação e no método-base, não uma afirmação explícita dos autores do NoMaD.

## Evidência e mecanismo

1. **Diffusion Policy, seção 3.2:** os autores explicam que substituem BatchNorm por GroupNorm para estabilizar o treinamento com EMA. A configuração pública do método também registra essa motivação. [Artigo](https://arxiv.org/html/2303.04137v5#S3.SS2), [configuração no commit utilizado](https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/config/train_diffusion_unet_image_workspace.yaml#L105-L107).
2. **Código do NoMaD:** o construtor converte as normalizações dos encoders de observação e de objetivo; o treinamento cria um modelo EMA para avaliação. A função `replace_bn_with_gn` usa `num_groups=C//16`. [Encoder original](https://github.com/robodhruv/visualnav-transformer/blob/dca79815b704e5aa9c6bdc3082351f9e3b2848c2/train/vint_train/models/nomad/nomad_vint.py), [loop original](https://github.com/robodhruv/visualnav-transformer/blob/dca79815b704e5aa9c6bdc3082351f9e3b2848c2/train/vint_train/training/train_eval_loop.py).
3. **BatchNorm:** usa estatísticas do lote durante o treino e, por padrão, estatísticas acumuladas durante a inferência. **GroupNorm:** calcula estatísticas dentro dos grupos de canais de cada exemplo tanto no treino quanto na inferência, sem depender de estatísticas acumuladas do lote. [BatchNorm2d no PyTorch 2.9](https://docs.pytorch.org/docs/2.9/generated/torch.nn.BatchNorm2d.html), [GroupNorm no PyTorch 2.9](https://docs.pytorch.org/docs/2.9/generated/torch.nn.GroupNorm.html).
4. **Lotes pequenos:** o artigo de Group Normalization mostra que a dependência das estatísticas do lote pode prejudicar BatchNorm quando o lote diminui. Isso é uma vantagem geral potencial de GroupNorm, mas não prova que seja a motivação específica do NoMaD. [Wu e He, 2018](https://arxiv.org/abs/1803.08494).

As duas camadas aplicam a transformação

```text
y = gamma * (x - media) / sqrt(variancia + epsilon) + beta
```

O que muda é o conjunto de valores usado para estimar média e variância. Em BatchNorm2d, as estatísticas de um canal são estimadas sobre lote e dimensões espaciais. Em GroupNorm, são estimadas sobre os canais de um grupo e dimensões espaciais de um mesmo exemplo.

Há duas médias móveis distintas a considerar: a EMA dos pesos da rede e as estatísticas acumuladas da BatchNorm. A implementação instalada, `diffusers==0.11.1`, faz média dos parâmetros e copia os buffers do modelo corrente para a rede EMA, incluindo `running_mean`, `running_var` e `num_batches_tracked`. Verificamos esse comportamento em um teste unitário. Assim, as estatísticas copiadas podem não corresponder às ativações produzidas pelos pesos médios. Esse é um mecanismo plausível para perda de qualidade, não uma demonstração de que BatchNorm e EMA sejam universalmente incompatíveis. Outras estratégias de atualização ou recalibração podem tratar esse problema, mas não fazem parte deste experimento.

## Hipótese do experimento

Pergunta: substituir GroupNorm por BatchNorm nos encoders visuais altera a qualidade das trajetórias e o custo do NoMaD, mantendo seu regime de EMA?

A hipótese motivada pela literatura é que GroupNorm pode oferecer treinamento e avaliação mais estáveis nesse regime. Não assumimos que BatchNorm terá resultados piores: a conclusão dependerá dos números do nosso subconjunto. Nosso batch de treino é 16; no encoder de observação, as quatro imagens do contexto são empilhadas, de modo que a BatchNorm recebe 64 imagens correlacionadas por lote. O encoder de objetivo recebe 16 entradas de seis canais.

## Alteração implementada

Somente a pasta `workspaces/experiments/` foi alterada. O construtor do encoder aceita `vision_norm="group"` ou `"batch"`. Com `batch`, conserva as 49 BatchNorm2d de cada EfficientNet, totalizando 98 camadas. O epsilon é fixado em `1e-5`, igual ao GroupNorm do baseline; o padrão nativo da EfficientNet seria `1e-3`. O momentum da BatchNorm permanece aproximadamente 0,01, com parâmetros affine e estatísticas acumuladas ativados.

Os parâmetros aprendíveis continuam sendo 19.049.675. Uma comparação com a mesma semente confirmou os mesmos valores iniciais de todos os parâmetros aprendíveis antes de qualquer atualização. Os buffers adicionais da BatchNorm não são parâmetros aprendíveis. A GroupNorm da U-Net e a LayerNorm do Transformer permanecem intactas.

Também removemos a reconversão incondicional no inicializador experimental `train.py`: caso contrário, ele converteria a BatchNorm de volta para GroupNorm. O runner manual verifica a normalização de ambos os encoders e grava contagens e hiperparâmetros em `config.json`.

São mantidos dados, divisão, batch 16, 30 épocas, semente de treino 0, scheduler original, função de perda, EMA e semente de avaliação 12345. Não há inicialização a partir dos pesos do baseline nem recalibração de BatchNorm com dados de teste. A variante deve ser treinada do zero.

## Comandos manuais

Execute na pasta principal do projeto, sem outro treino usando a GPU:

```bash
cd /home/maria/Documents/Faculdade/deep_learning
NOMAD_PY=environments/experiments/bin/python

# Verificar o plano sem treinamento
$NOMAD_PY scripts/baseline_manual.py train --workspace experiments --vision-norm batch --name batchnorm-seed0 --epochs 30 --batch-size 16 --seed 0 --dry-run

# Treinar a variante
$NOMAD_PY -u scripts/baseline_manual.py train --workspace experiments --vision-norm batch --name batchnorm-seed0 --epochs 30 --batch-size 16 --seed 0

# Avaliar todo o teste
$NOMAD_PY -u scripts/baseline_manual.py evaluate --workspace experiments --vision-norm batch --name batchnorm-seed0 --batch-size 16 --eval-seed 12345

# Exportar CSVs, relatório e curvas
$NOMAD_PY scripts/export_baseline.py --workspace experiments --name batchnorm-seed0 --eval-batch-size 16 --eval-seed 12345
```

Para retomar um treino interrompido, repita o comando de treino com `--resume`, conservando todos os outros argumentos. A retomada exige a mesma configuração e o mesmo código. Se a avaliação for interrompida, repita com `--retry-incomplete`.

Os pesos e logs ficam em `runs/experiments/batchnorm-seed0/`. Os resultados leves exportados ficam em `results/experiments/batchnorm-seed0/test-seed12345-batch16/`. Compare-os com os arquivos do baseline em `results/baseline/original-seed0/test-seed12345-batch16/`, usando principalmente ADE, FDE, MSE das ações, perdas de ruído, tempo, memória e parâmetros.

## Validação sem treinar

```bash
environments/experiments/bin/python scripts/test_normalization_variant.py
environments/baseline/bin/python scripts/test_baseline_manual.py
```

Os testes cobrem tipos e contagens das normalizações, inicialização igual, forward com saídas finitas, atualização de estatísticas somente em modo de treino, máscara do objetivo em modo de avaliação, cópia de buffers pela EMA e integridade do código baseline. Os forwards de teste não executam passos do otimizador. A variante foi preparada e validada, mas o treinamento e suas métricas finais continuam pendentes de execução manual.
