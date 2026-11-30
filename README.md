# Trabalho final com NoMaD

Preparação local para executar o NoMaD original e futuras substituições de módulos em ambientes e diretórios separados, usando um subconjunto público do RECON.

Leia [a documentação dos ambientes, dados e testes](docs/AMBIENTES.md) e [os resultados da validação](docs/RESULTADOS.md). O código original está em `workspaces/baseline/`; as alterações devem ficar em `workspaces/experiments/`.

```bash
# Recriar os ambientes com versões fixadas
bash scripts/setup_environments.sh

# Obter e processar o subconjunto público
# Já preparado nesta máquina; repetir apenas se necessário.
environments/experiments/bin/python scripts/prepare_recon.py --trajectories 24

# Validar dados e executar testes nos dois ambientes, sequencialmente
bash scripts/test_all.sh
```

Os resultados de integração ficam em `logs/` e `runs/`. Eles verificam funcionamento; o treinamento e a comparação científica dos módulos são etapas posteriores.

Para o treinamento real do original, siga [os comandos manuais de treino, teste e exportação dos resultados](docs/TREINAR_ORIGINAL.md). Os scripts registram perdas por lote e época, avaliam todo o teste e exportam CSVs, relatório e curvas. A preparação desses comandos não inicia o treinamento.

A primeira variante troca GroupNorm por BatchNorm nos dois encoders EfficientNet. Veja a [justificativa, validação e os comandos da variante](docs/NORMALIZACAO.md).

## Repositório privado

Tudo está em [deep-learning-nomad](https://github.com/MariaRitaPiekas/deep-learning-nomad): preparação, documentação e as duas pastas de código em `workspaces/baseline/` e `workspaces/experiments/`. Os ambientes Python e os resultados continuam separados por pasta.

Consulte [o fluxo de colaboração pelo GitHub](docs/GITHUB.md). O antigo `nomad-experiments` foi substituído por este repositório único.
