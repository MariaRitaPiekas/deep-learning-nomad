# Trabalho final com NoMaD

Preparação local para executar o NoMaD original e futuras substituições de módulos em ambientes e diretórios separados, usando um subconjunto público do RECON.

Leia [a documentação dos ambientes, dados e testes](docs/AMBIENTES.md) e [os resultados da validação](docs/RESULTADOS.md). O clone original está em `visualnav-transformer/`; as alterações devem ficar em `workspaces/experiments/`.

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

## Repositórios privados

- [deep-learning-nomad](https://github.com/MariaRitaPiekas/deep-learning-nomad): preparação, documentação, scripts e registros dos testes.
- [nomad-experiments](https://github.com/MariaRitaPiekas/nomad-experiments): código dos autores na branch `main` e trabalho na branch `final/experiments`.

Consulte [o fluxo de colaboração pelo GitHub](docs/GITHUB.md) para clonar e enviar alterações de cada parte.
