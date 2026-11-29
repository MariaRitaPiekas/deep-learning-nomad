# Colaboração pelo GitHub

Todo o trabalho está no repositório privado [MariaRitaPiekas/deep-learning-nomad](https://github.com/MariaRitaPiekas/deep-learning-nomad). Ele inclui documentação, scripts, versões das dependências, manifesto dos dados, listas de treino e teste, logs e o código completo do NoMaD em duas pastas:

- `workspaces/baseline/`: cópia do código original usado como referência.
- `workspaces/experiments/`: cópia destinada às substituições de módulos.

As pastas são versionadas pelo mesmo Git da raiz. Cada uma possui seu próprio ambiente Python em `environments/`. Dados pesados, caches, ambientes Python, dependências externas e checkpoints continuam ignorados pelo Git e podem ser recriados pelos scripts.

O antigo repositório `nomad-experiments` está arquivado e foi substituído por este repositório único. GiBorelli tem um convite com permissão de escrita no repositório principal; precisa aceitá-lo para acessar.

## Preparar outra máquina

```bash
git clone git@github.com:MariaRitaPiekas/deep-learning-nomad.git
cd deep-learning-nomad
bash scripts/setup_environments.sh
environments/experiments/bin/python scripts/prepare_recon.py --trajectories 24
bash scripts/test_all.sh
```

A instalação requer `uv`, Git, acesso ao repositório e uma GPU compatível para os testes locais preparados. O script não instala drivers NVIDIA. O código do NoMaD já vem no clone, sem configuração de outro remoto ou worktree. A dependência pública `diffusion_policy` é baixada pelo instalador no commit documentado.

## Enviar alterações

Execute na pasta principal:

```bash
git status
git add workspaces/experiments/train/ scripts/ docs/ README.md
git commit -m "Descreve as alterações do trabalho"
git push
```

Selecione os arquivos de acordo com a alteração e confira o diff antes do commit. O mesmo commit pode conter mudanças no modelo, scripts e documentação. Para uma linha de trabalho independente, crie uma branch na raiz com `git switch -c nome-da-branch`.

Preserve o código de `workspaces/baseline/` durante os experimentos e mantenha os arquivos LICENSE e a atribuição aos autores. Os dados e scripts de avaliação devem ser os mesmos ao comparar o baseline às variantes.
