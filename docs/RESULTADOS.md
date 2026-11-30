# Resultados da preparação do NoMaD

Validação realizada em 29/11/2026 na RTX 5050 Laptop GPU. Os dois ambientes executaram a arquitetura original de 19.049.675 parâmetros em CUDA. Os testes usaram dados reais do RECON e passaram; são testes de integração, sem avaliação de desempenho científico da política.

## Dados validados

Foram baixadas e processadas 24 trajetórias, com 2.425 imagens e odometria. A divisão fixa contém 19 trajetórias de treino e 5 de teste. O carregador original produz 1.615 exemplos de treino e 474 de teste, após descontar contexto, horizonte e margem final de cada trajetória.

A validação confirmou hashes SHA256 dos HDF5 selecionados, decodificação de todas as imagens, odometria finita e alinhada, e separação entre os nomes de trajetórias de treino e teste. Consulte [o manifesto](../data/recon_manifest.json) e [o resultado da validação](../logs/data-validation.json).

## Testes executados

| Verificação | Baseline | Experimentos |
| --- | --- | --- |
| Dependências compatíveis, 74 pacotes incluindo os dois locais | Passou | Passou |
| Imports das 19 bibliotecas verificadas | Passou | Passou |
| Pacote local vinculado ao diretório correto | Passou | Passou |
| CLI original `train.py --help` | Passou | Passou |
| Kernel CUDA e carregamento dos dados reais | Passou | Passou |
| Objetivo mascarado não altera o contexto quando sua imagem muda | Passou, diferença máxima 0 | Passou, diferença máxima 0 |
| Geração de ações com dez passos DDPM | Passou | Passou |
| Treinamento original, quatro atualizações em 16 exemplos | Passou | Passou |
| Avaliação original, dois lotes com oito exemplos | Passou | Passou |
| Pesos finitos e parâmetros alterados pelo otimizador | Passou | Passou |
| Recarga do checkpoint EMA numerado e métricas finitas | Passou | Passou |

| Medição do teste | Baseline | Experimentos |
| --- | --- | --- |
| Tempo do loop de treino e avaliação | 1.96 s | 1.72 s |
| Pico de memória alocada pelo PyTorch | 707.1 MiB | 707.1 MiB |

O tempo exclui instalação, imports, montagem dos dados e verificações anteriores ao loop. A memória é a alocação reportada pelo PyTorch, não toda a memória usada pelo sistema e pelo driver. A pequena diferença numérica entre métricas dos ambientes é compatível com execução não determinística na GPU; as arquiteturas e versões instaladas são iguais.

Relatórios: [baseline](../logs/baseline-latest-report.json) e [experimentos](../logs/experiments-latest-report.json). Logs completos: [baseline](../logs/smoke-baseline.log) e [experimentos](../logs/smoke-experiments.log). As métricas de erro nos JSON correspondem somente a um lote após quatro atualizações, sem convergência; não devem entrar como resultados finais do trabalho.

## Ajustes operacionais e falhas resolvidas

1. O primeiro download de CUDA ultrapassou o timeout padrão de 30 segundos. A instalação foi concluída com `UV_HTTP_TIMEOUT=600`.
2. O pacote externo `diffusion_policy` não foi importável no modo editável padrão, pois `find_packages()` não encontra seus diretórios sem `__init__.py`. A instalação usa `editable_mode=compat`, sem modificar o pacote.
3. O loop externo original não encaminha a frequência de imagens à avaliação. Com zero imagens, a visualização falhou por tensor vazio. O inicializador mantém uma visualização local na avaliação e desativa imagens no treino.
4. O loop anuncia `ema_latest.pth`, mas não o grava. O teste usa o arquivo numerado `ema_0.pth`, efetivamente salvo.

Os logs das duas tentativas de integração que falharam foram preservados em `logs/smoke-experiments-first-attempt.log` e `logs/smoke-experiments-second-attempt.log`. Os checkpoints dessas tentativas incompletas foram removidos para economizar espaço. Os códigos dos autores, o clone original e a dependência externa continuam sem alterações.

## Repetição e próximas etapas

Use os comandos de [AMBIENTES.md](AMBIENTES.md). `scripts/setup_environments.sh` foi também executado usando o lock completo, que fixa 72 dependências de terceiros; os dois pacotes locais ficam vinculados aos caminhos e commits documentados. Os dois ambientes usam os mesmos pins, dados e scripts, com pastas de código distintas no mesmo repositório.

A preparação está concluída. As próximas etapas científicas são definir as substituições de módulos na pasta de experimentos, treinar baseline e variantes sob o mesmo orçamento e agregar métricas no conjunto de avaliação. O subconjunto atual é uma seleção pela ordem do arquivo, não uma amostra aleatória de toda a base nem uma divisão por ambiente físico.

A suíte completa foi repetida após a consolidação no repositório único, incluindo a instalação pelos caminhos versionados e os testes dos dois ambientes. Os códigos de baseline e experimentos preservam os 71 arquivos do commit original.

## Variantes e inferência

As variantes devem ser trabalhadas em branches separadas, sem modificar
`workspaces/baseline/`. Consulte [VARIANTES.md](VARIANTES.md) para criar branches,
treinar variantes e definir o protocolo comum.

O checkpoint EMA já treinado pode ser comparado sem novo treinamento em DDPM e
DDIM com 5, 10 ou 20 passos:

```bash
bash scripts/test_inference.sh baseline original-seed0
```

Para agregar todos os testes existentes:

```bash
environments/baseline/bin/python scripts/aggregate_results.py \
  --output-dir results/comparison
```
