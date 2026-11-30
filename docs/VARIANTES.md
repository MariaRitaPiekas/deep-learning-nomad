# Variantes, branches e inferência

## Estratégia recomendada

Use uma branch Git por variante. Cada branch altera somente
`workspaces/experiments/`, scripts auxiliares e documentação; a pasta
`workspaces/baseline/` não muda.

Exemplo:

```bash
git switch -c variant-gm-0
git switch -c variant-gm-05
git switch -c variant-transformer-2
git switch -c variant-transformer-1
git switch -c variant-pooling
git switch -c variant-token-mlp
git switch -c variant-action-mlp
git switch -c variant-unet-layernorm
git switch -c variant-unet-none
```

Para uma variante já criada:

```bash
git switch variant-transformer-2
git status
git --no-pager diff --stat
git --no-pager diff -- workspaces/experiments/train
```

Commit e push:

```bash
git add workspaces/experiments scripts docs
git commit -m "Adiciona variante Transformer com 2 camadas"
git push -u origin variant-transformer-2
```

Não faça commit das pastas ignoradas:

```text
environments/
vendor/
data/raw/
data/processed/
data/splits/*/
runs/
```

Resultados exportáveis leves podem ser adicionados:

```bash
git add results/
git commit -m "Adiciona resultados da variante Transformer com 2 camadas"
git push
```

## Protocolo comum

Treine todas as variantes com o mesmo protocolo:

```bash
--epochs 30 --batch-size 16 --seed 0
```

Avalie todas com:

```bash
--batch-size 16 --eval-seed 12345
```

Use um nome que identifique a variante:

```bash
environments/experiments/bin/python -u scripts/baseline_manual.py train \
  --workspace experiments --vision-norm batch --name batchnorm-seed0 \
  --epochs 30 --batch-size 16 --seed 0
```

O runner agora suporta `--workspace experiments` e `--vision-norm batch` para
a troca GroupNorm → BatchNorm nos dois encoders visuais. O baseline continua
como padrão e seus arquivos não são alterados. A justificativa, os testes e os
comandos completos estão em [NORMALIZACAO.md](NORMALIZACAO.md).

As demais alterações de arquitetura listadas abaixo são possibilidades futuras:
precisam ser implementadas e expostas pelo runner antes de executar. O runner
manual não lê automaticamente todas as opções do YAML. O checkpoint, a
configuração e os arquivos de avaliação devem conter o nome da variante.

## Configurações principais

Altere a configuração sem mudar o baseline:

```text
workspaces/experiments/train/config/nomad.yaml
workspaces/experiments/train/vint_train/models/nomad/nomad_vint.py
workspaces/experiments/train/vint_train/models/nomad/nomad.py
workspaces/experiments/train/train.py
vendor/diffusion_policy/diffusion_policy/model/diffusion/conv1d_components.py
```

Valores fixos para o protocolo:

```yaml
context_size: 3
len_traj_pred: 8
image_size: [96, 96]
encoding_size: 256
mha_num_attention_heads: 4
```

Variantes existentes de encoder:

```yaml
mha_num_attention_layers: 4
mha_num_attention_layers: 2
mha_num_attention_layers: 1
goal_mask_prob: 0.0
goal_mask_prob: 0.5
goal_mask_prob: 1.0
```

## Inferência com o checkpoint já treinado

O script avalia o EMA final de uma execução:

```bash
bash scripts/test_inference.sh baseline original-seed0
bash scripts/test_inference.sh experiments variant-transformer-2
```

O loop testa:

- DDPM com 5, 10 e 20 passos.
- DDIM com 5, 10 e 20 passos.
- Batch 16.
- Semente de avaliação 12345.
- Todo o conjunto de teste.

Para uma configuração isolada:

```bash
environments/baseline/bin/python scripts/evaluate_inference.py \
  --workspace baseline \
  --name original-seed0 \
  --scheduler ddim \
  --steps 20 \
  --eval-seed 12345 \
  --batch-size 16
```

Os resultados ficam em:

```text
results/<workspace>/<run_name>/inference-<scheduler>-K<steps>-seed12345-batch16/
```

Use o mesmo checkpoint EMA e a mesma semente para todos os métodos. Não
reentreinar o modelo entre DDPM e DDIM.

## Agregação

O script lê todos os `summary.json` encontrados em `runs/` e `results/`:

```bash
environments/baseline/bin/python scripts/aggregate_results.py \
  --output-dir results/comparison
```

Ele gera:

```text
results/comparison/comparison.csv
results/comparison/comparison.md
```

A tabela contém métricas agregadas, parâmetros, tempos de treino e avaliação
e pico de GPU. Arquivos antigos ou incompletos sem `summary.json` são ignorados.
