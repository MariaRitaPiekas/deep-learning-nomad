# Colaboração pelo GitHub

O projeto usa dois repositórios privados da conta MariaRitaPiekas. `deep-learning-nomad` contém os scripts de preparação, documentação, versões das dependências, manifesto dos dados, listas de treino e teste e logs. `nomad-experiments` contém o histórico do código do NoMaD, com `main` no commit original e `final/experiments` para as modificações do trabalho. Este segundo repositório é uma cópia privada independente, não um fork público do GitHub.

Os ambientes Python, dados HDF5 e JPEG, caches, checkpoints e clones locais ficam fora do repositório de preparação. Os scripts permitem recriar esses arquivos. O colaborador GiBorelli foi convidado com permissão de escrita nos dois repositórios; precisa aceitar os convites para acessar.

## Preparar outra máquina

```bash
git clone git@github.com:MariaRitaPiekas/deep-learning-nomad.git
cd deep-learning-nomad
bash scripts/setup_environments.sh

# Conectar o clone dos autores à cópia privada do trabalho
git -C visualnav-transformer remote add trabalho git@github.com:MariaRitaPiekas/nomad-experiments.git
git -C visualnav-transformer fetch trabalho
git -C workspaces/experiments merge --ff-only trabalho/final/experiments
git -C workspaces/experiments branch --set-upstream-to=trabalho/final/experiments

# Obter os dados e testar
environments/experiments/bin/python scripts/prepare_recon.py --trajectories 24
bash scripts/test_all.sh
```

A instalação requer `uv`, Git, acesso aos repositórios e uma GPU compatível para os testes locais preparados. O script não instala drivers NVIDIA. O remote `origin` do clone em `visualnav-transformer/` continua apontando para os autores; `trabalho` aponta para a cópia privada da Maria.

## Enviar preparação e documentação

Na pasta principal:

```bash
git status
git add README.md docs scripts environments/requirements.in environments/requirements.lock
git commit -m "Atualiza preparação e documentação"
git push
```

Inclua outros arquivos específicos quando necessário, após conferir `git status`. Não adicione ambientes ou dados pesados à força.

## Enviar mudanças do modelo

As alterações do modelo devem ser feitas em `workspaces/experiments/`:

```bash
git -C workspaces/experiments status
git -C workspaces/experiments add train/
git -C workspaces/experiments commit -m "Descreve a substituição de módulo"
git -C workspaces/experiments push -u trabalho final/experiments
```

O baseline em `workspaces/baseline/` permanece no commit original e não acompanha a branch de experimentos. Os worktrees compartilham a configuração de remotes do clone original, mas têm arquivos de trabalho separados. Preserve os arquivos LICENSE e a atribuição aos autores ao modificar ou redistribuir o código.
