# Treinar e avaliar o NoMaD original manualmente

Os comandos abaixo treinam a arquitetura original, avaliam o EMA da última época em todo o conjunto de teste e exportam os resultados reais em CSV, relatório e gráfico. A preparação dos scripts não executa treinamento.

## Comandos na máquina já preparada

Abra um terminal e execute, nesta ordem:

```bash
cd /home/maria/Documents/Faculdade/deep_learning

# 1. Validar todos os dados locais
environments/baseline/bin/python scripts/validate_data.py

# 2. Conferir o plano sem criar modelo nem treinar
environments/baseline/bin/python scripts/baseline_manual.py train --name original-seed0 --epochs 30 --batch-size 16 --seed 0 --dry-run

# 3. Treinar de verdade
environments/baseline/bin/python -u scripts/baseline_manual.py train --name original-seed0 --epochs 30 --batch-size 16 --seed 0

# 4. Avaliar o checkpoint final em todos os exemplos de teste
environments/baseline/bin/python -u scripts/baseline_manual.py evaluate --name original-seed0 --batch-size 16 --eval-seed 12345

# 5. Exportar os CSVs, o relatório e as curvas de treinamento
environments/baseline/bin/python scripts/export_baseline.py --name original-seed0 --eval-batch-size 16 --eval-seed 12345
```

Não execute treino e avaliação em paralelo. O treino não consulta o teste para escolher época ou checkpoint; a avaliação é realizada explicitamente no passo 4. O modelo é inicializado do zero, sem pesos pré-treinados dos autores.

O terminal mostra o andamento, e o script grava automaticamente `runs/baseline/original-seed0/console.log`. Para acompanhar o consumo de GPU em outro terminal, use `nvidia-smi -l 2`.

## Configuração e limites da reprodução

Usamos as 19 trajetórias de treino e 5 de teste já fixadas, com 1.615 e 474 exemplos respectivamente. Todos os exemplos de treino são usados a cada época; o último lote não é descartado. Com batch 16, são 101 atualizações por época e 3.030 atualizações em 30 épocas. O número de exemplos válidos para as métricas de ação será contado durante a avaliação.

A arquitetura mantém os dois EfficientNet-B0 com GroupNorm, embeddings de 256 dimensões, Transformer com quatro camadas e quatro cabeças, U-Net com canais 64/128/256, horizonte de oito ações, contexto de três imagens anteriores mais a atual, imagens de 96 × 96 e dez passos de difusão. São 19.049.675 parâmetros. Treinamento com AdamW, taxa base de 0,0001, peso de distância 0,0001 e máscara do objetivo com probabilidade 0,5.

O script chama diretamente `train_nomad` dos autores. A arquitetura, a função de perda e as atualizações do otimizador/EMA não foram reimplementadas. O registro local observa as chamadas de logging já existentes e grava as perdas sem enviar dados ao W&B.

O controle externo mantém warmup de quatro avanços do scheduler e os dois avanços por época presentes no código original. Assim, quatro avanços não equivalem a quatro épocas; a taxa pode voltar a subir depois de atingir o mínimo do cosseno. As taxas efetivas e seguintes estão em `epochs.csv`. O comportamento da perda de distância, que aplica a máscara após uma MSE já reduzida, também permanece como no código dos autores. Essas características devem ser reportadas e mantidas iguais nas futuras variantes, ou corrigidas explicitamente para todas elas em um novo protocolo.

O batch 16 e as 30 épocas são escolhas deste protocolo local. O YAML disponibilizado pelos autores usa batch 256 e 100 épocas; o artigo descreve 30 épocas. Não estamos reproduzindo o treinamento completo em todas as bases nem os testes com robô. A seleção RECON é pequena e feita pela ordem do arquivo, com divisão por trajetória e sem garantia de separação por ambiente físico. Uma única semente não estima variabilidade entre treinamentos.

## Arquivos produzidos

Durante o treino, na pasta `runs/baseline/original-seed0/`:

| Arquivo | Conteúdo |
| --- | --- |
| `config.json` | Configuração efetiva, hardware, versões e hashes de código/dados |
| `console.log` | Saída do treinamento, incluindo tentativas de retomada |
| `train_batches.csv` | Uma linha por atualização, com perdas total, de ruído e de distância |
| `epochs.csv` | Médias das perdas ponderadas pelo tamanho dos lotes, taxas, tempo e memória por época |
| `checkpoint_latest.pt` | Última época concluída: modelo, EMA, otimizador, schedulers e estados aleatórios |
| `ema_final.pth` | Pesos EMA da última época, gerados ao concluir todo o treino |
| `training_summary.json` | Estado de conclusão, tempo acumulado e hash dos pesos finais |

Somente o checkpoint mais recente é mantido para retomada; não se acumulam checkpoints de todas as épocas. O tempo em `epochs.csv` mede o treino, incluindo leitura dos lotes e logging do original, mas exclui a gravação dos checkpoints. Memória é o pico alocado pelo PyTorch, não a memória total do sistema.

Após avaliar, a subpasta `test-seed12345-batch16/` contém:

| Arquivo | Conteúdo |
| --- | --- |
| `examples.csv` | Uma linha por exemplo de teste, incluindo erros e flag de validade |
| `waypoints.csv` | Uma linha por ponto futuro, com coordenadas reais e previstas em metros |
| `metrics.csv` | Médias agregadas, número de observações, unidade e população de cada métrica |
| `summary.json` | Configuração da avaliação, hash do checkpoint, tempo e memória |

Os alvos do teste são fixados por índice com semente 12345, preservando os geradores globais. A avaliação percorre todos os 474 exemplos sem embaralhar. Há uma trajetória amostrada por exemplo em cada modo, sem escolher a melhor de várias amostras. Mudar o batch de avaliação pode mudar a sequência de ruído consumida; mantenha batch e semente iguais nas comparações.

São calculados, com e sem objetivo, MSE das ações normalizadas, ADE e FDE em metros, similaridade de cosseno dos pontos e da trajetória. Há também MSE da distância temporal e MSE de predição de ruído com objetivo, sem objetivo e com máscara aleatória. A escala para metros vem do `metric_waypoint_spacing=0.25` do RECON.

As métricas de ação excluem os exemplos com `action_valid=0`, seguindo a máscara do carregador. Ruído e distância incluem todos os exemplos. As médias são por exemplo, sem dar peso igual a lotes de tamanhos diferentes. Diferentemente do helper de logging original, não se adiciona 0,01 ao denominador da média de ações; os CSVs registram o número exato de exemplos válidos. As unidades e populações são explícitas em `metrics.csv`.

ADE/FDE comparam a previsão a uma única demonstração e podem penalizar outras trajetórias válidas, especialmente no modo exploratório. Esses erros offline não medem sucesso, segurança ou colisões em um robô.

## Planilhas e relatório para compartilhar

O comando de exportação copia apenas resultados leves para:

```text
results/baseline/original-seed0/test-seed12345-batch16/
```

Essa pasta contém os CSVs de treinamento e teste, `parameters.csv` com a configuração em tabela, os JSONs de proveniência, `relatorio.md` com os números reais e `training_curves.png`. Nenhum valor de resultado é criado antes da execução. Os arquivos podem ser versionados no Git, ao contrário dos pesos e ambientes em `runs/`.

Para abrir no Excel ou LibreOffice, importe como UTF-8, com vírgula como separador de campos e ponto como separador decimal. Cada arquivo CSV corresponde a uma tabela plana, sem células mescladas.

## Retomar um treino interrompido

Repita exatamente o comando do treino acrescentando `--resume`:

```bash
environments/baseline/bin/python -u scripts/baseline_manual.py train --name original-seed0 --epochs 30 --batch-size 16 --seed 0 --resume
```

A retomada usa a última época concluída e remove dos CSVs apenas os registros parciais de épocas posteriores ao checkpoint. São restaurados modelo, EMA e seu contador, otimizador, os dois schedulers e os estados aleatórios. O batch, número de épocas, semente, código e dados devem ser os mesmos. Não aumente `--epochs` durante a retomada, pois isso mudaria a programação da taxa de aprendizado. A GPU pode ter operações não determinísticas mesmo com estados aleatórios restaurados.

Se a primeira época não terminou, não existe checkpoint. Para começar outra tentativa, escolha outro `--name`. Se ocorrer falta de VRAM, use batch 4 em uma nova execução e registre essa mudança; não retome com batch diferente.

Se a avaliação for interrompida, repita seu comando com `--retry-incomplete`. O script preserva a pasta parcial com outro nome e recomeça a avaliação com os mesmos parâmetros. Uma avaliação concluída não é sobrescrita.

Para novas sementes de treinamento, mude tanto `--name` quanto `--seed`, preservando o resto do protocolo. Mantenha a semente de avaliação comum a todas as execuções. Não use o teste para ajustar hiperparâmetros ou escolher a melhor época.
