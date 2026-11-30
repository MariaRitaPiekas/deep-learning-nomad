# Ambientes do NoMaD e preparação do RECON

A preparação separa o código e os ambientes Python do baseline e das futuras alterações. Os dados são compartilhados, com divisão fixa por trajetória, para permitir comparações usando as mesmas entradas. Os testes de integração usam dados reais e poucas atualizações; seus resultados não equivalem à reprodução dos resultados do artigo.

## Organização

| Caminho | Conteúdo |
| --- | --- |
| `visualnav-transformer/` | Clone local de referência preservado e ignorado pelo Git; não é necessário em novas instalações |
| `workspaces/baseline/` | Código original versionado no repositório único |
| `workspaces/experiments/` | Código para alterações, versionado no mesmo repositório |
| `environments/baseline/` | Ambiente Python exclusivo do baseline |
| `environments/experiments/` | Ambiente Python exclusivo das alterações |
| `vendor/diffusion_policy/` | Dependência externa compartilhada, sem alterações |
| `data/raw/recon_release/` | Trajetórias HDF5 baixadas |
| `data/processed/recon/` | Imagens JPEG e odometria convertidas |
| `data/splits/recon/` | Listas fixas de treino e teste, além de caches gerados pelo carregador |
| `data/recon_manifest.json` | URL, arquivos, hashes SHA256, seleção e divisão dos dados |
| `scripts/` | Instalação, download, validação e execução |
| `logs/` | Logs de instalação, dados e testes |
| `runs/baseline/`, `runs/experiments/` | Configurações, checkpoints e relatórios de cada execução |

As pastas `workspaces/baseline/` e `workspaces/experiments/` são diretórios comuns versionados em `deep-learning-nomad`, sem repositórios Git aninhados. Edite apenas a pasta de experimentos para preservar o baseline. O commit dos autores usado como referência está em `environments/source-commit.txt`, e as licenças originais foram mantidas nas duas cópias. O clone local `visualnav-transformer/` é uma referência opcional e não é necessário para recriar os ambientes.

Não modifique `vendor/diffusion_policy/`, pois a dependência é comum aos dois ambientes; se ela precisar de alterações experimentais, crie uma cópia exclusiva e reinstale-a apenas no ambiente de experimentos.

## Hardware e versões

A máquina tem uma NVIDIA GeForce RTX 5050 Laptop GPU com cerca de 8 GB de VRAM, 16 GB de RAM e aproximadamente 50 GB de disco livres antes da instalação. A preparação usa Python 3.10.20 e PyTorch 2.9.1 com CUDA 12.8. As bibliotecas CUDA vêm nas dependências do PyTorch; não é necessário instalar o toolkit CUDA do sistema para esses testes.

O `diffusers` permanece em 0.11.1 para manter a API de `EMAModel(model=...)` utilizada pelo código original. O `huggingface-hub` fica em 0.25.2 para manter a compatibilidade com essa versão. NumPy permanece em 1.26.4. As versões diretas estão em `environments/requirements.in`; o estado completo instalado fica em `environments/requirements.lock`, e os commits estão nos arquivos `*-commit.txt`.

ROS, rosbag, roslz4, simulador, Jupyter e o stack de deployment não são necessários para o caminho HDF5 do RECON usado aqui. O W&B é instalado porque há imports e chamadas obrigatórias no original, mas é inicializado com `mode='disabled'`, sem login nem envio de logs. OpenCV usa o pacote headless, sem interface gráfica.

## Instalação reproduzível

Execute a partir desta pasta, onde estão `scripts/` e `visualnav-transformer/`:

```bash
bash scripts/setup_environments.sh
```

O script usa `uv`, instala o Python isolado, verifica as duas pastas de código versionadas, instala o mesmo conjunto de versões nos dois ambientes e vincula cada ambiente ao seu próprio `vint_train`. O pacote externo `diffusion_policy` é instalado sem dependências adicionais do stack de robótica. Seu `setup.py` usa `find_packages()` mas o pacote não contém `__init__.py`; a instalação editável moderna padrão produz um pacote vazio. Usamos `--config-settings editable_mode=compat`, que adiciona o caminho do repositório e permite importar seus namespace packages sem modificar a dependência. O timeout HTTP de 600 segundos evita a falha observada no primeiro download das bibliotecas CUDA com o limite padrão de 30 segundos.

Para ativar um ambiente:

```bash
source environments/baseline/bin/activate
# ou, depois de sair do anterior com deactivate:
source environments/experiments/bin/activate
```

Os comandos abaixo usam caminhos explícitos de Python para evitar confundir os ambientes.

## Dados RECON

Fonte: <https://sites.google.com/view/recon-robot/dataset>. Arquivo oficial: <https://rail.eecs.berkeley.edu/datasets/recon-navigation/recon_dataset.tar.gz>. A página informa licença MIT; atribua o conjunto de dados e os trabalhos correspondentes no relatório final.

O arquivo completo tem 53.235.196.027 bytes. Para caber no disco, `prepare_recon.py` lê o arquivo remoto como fluxo e interrompe a conexão após selecionar 24 trajetórias com pelo menos 40 quadros. Não salva o arquivo completo. O subconjunto contém 2.425 quadros, separado em 19 trajetórias de treino e 5 de teste com semente 42.

A seleção usa as primeiras trajetórias elegíveis na ordem do arquivo, não uma amostra aleatória da base completa. Há viés de seleção e o subconjunto é pequeno. O manifesto lista também sequências curtas ignoradas. Os HDF5 das sequências ignoradas permanecem na pasta raw para rastreabilidade; somente as 24 elegíveis são convertidas e usadas no treino e teste.

O processamento segue os campos usados pelo conversor original: `images/rgb_left`, `jackal/position[:, :2]` e `jackal/yaw`. As imagens são regravadas como JPEG, e cada `traj_data.pkl` contém `position` e `yaw`. O carregador original cria os alvos de deslocamento, normalização e amostragem de objetivos. As imagens permanecem na resolução original em disco e são redimensionadas para 96 × 96 pelo carregador.

Para repetir o download e o processamento:

```bash
environments/experiments/bin/python scripts/prepare_recon.py --trajectories 24
environments/experiments/bin/python scripts/validate_data.py
```

Repita com o mesmo número de trajetórias para preservar a seleção. Se alterar o subconjunto, use uma nova pasta de splits ou remova explicitamente os caches e índices antigos antes de carregar os novos dados. Não altere as listas depois de começar a comparar variantes. O script original `data_split.py` embaralha sem uma semente explícita; por isso, esta preparação salva as listas diretamente com semente fixa.

Foram ignoradas 52 sequências curtas até obter as 24 elegíveis. O download e a conversão levaram cerca de 119 segundos nesta execução.

A validação verifica os hashes dos HDF5 selecionados, todas as imagens, formatos e finitude da odometria, e ausência de trajetórias compartilhadas entre treino e teste.

## Testes de integração

Execute sequencialmente, pois os dois processos usariam a mesma GPU:

```bash
environments/baseline/bin/python scripts/run_nomad.py --workspace baseline --smoke
environments/experiments/bin/python scripts/run_nomad.py --workspace experiments --smoke
```

O teste mantém o encoder EfficientNet com GroupNorm, Transformer com quatro camadas e quatro cabeças, embeddings de 256 dimensões, U-Net com canais 64/128/256, horizonte de oito ações e dez passos de difusão. Usa batch 4, 16 exemplos de treino e 8 de teste distribuídos pelos índices do subconjunto. A arquitetura não é reduzida; apenas a quantidade de exemplos e passos é limitada.

Cada execução verifica um kernel CUDA real, carregamento de dados reais, formato e finitude das saídas, invariância ao trocar a imagem do objetivo quando ela está mascarada, geração em dez passos DDPM, uma época do loop original com quatro atualizações, avaliação original, pesos finitos, mudança de parâmetros e recarga do checkpoint EMA. Os relatórios registram os tamanhos, tempo, memória e métricas de um lote de teste.

Os scripts não alteram o código dos autores. O inicializador externo instancia o mesmo NoMaD e chama `train_eval_loop_nomad`. Ele usa `num_workers=0` sem `persistent_workers` para manter o teste simples e evitar a incompatibilidade presente na montagem do DataLoader em `train.py`. Inicializa o W&B desabilitado e desativa imagens de logging durante o treino. O loop externo original não encaminha `image_log_freq` à avaliação; por isso, a avaliação mantém uma imagem local por execução. Usar `num_images_log=0` causou erro de tensor vazio nessa visualização e foi ajustado para 1 no inicializador, sem alterar os autores. Esses ajustes operacionais valem igualmente para os dois ambientes.

Cada execução cria uma pasta nova em `runs/<ambiente>/`. Consulte `report.json` e o log completo. Os resumos da última execução ficam em `logs/baseline-latest-report.json` e `logs/experiments-latest-report.json`.

## Treinamento posterior

Para treinar o modelo original, avaliar o checkpoint final em todo o conjunto de teste e exportar os resultados em CSV, relatório e gráfico, siga [TREINAR_ORIGINAL.md](TREINAR_ORIGINAL.md). O comando principal é:

```bash
environments/baseline/bin/python -u scripts/baseline_manual.py train --name original-seed0 --epochs 30 --batch-size 16 --seed 0
```

O treinamento só começa quando esse comando é executado. O script `run_nomad.py` permanece como teste de integração e não deve ser usado para produzir a tabela científica final, pois seu resumo registra métricas de apenas um lote.

O baseline mantém a arquitetura original. A pasta de experimentos permite a variante BatchNorm nos encoders visuais; veja [NORMALIZACAO.md](NORMALIZACAO.md). Preserve o protocolo comum, quantidade de treinamento e avaliação. A semente fixa ajuda a comparação, mas não garante determinismo numérico completo na GPU.

## Pontos do código original que afetam a interpretação

O loop original chama o scheduler de taxa de aprendizado duas vezes por época. A perda de distância no treino aplica o mascaramento depois de uma MSE já reduzida. Esta preparação preserva esses comportamentos para não mudar silenciosamente o baseline; qualquer correção metodológica deve ser explícita e aplicada igualmente às variantes. O loop também anuncia `ema_latest.pth` sem efetivamente gravá-lo; o teste recarrega o checkpoint numerado `ema_0.pth` (ou o da última época) que realmente existe. São limitações a considerar antes do treinamento final. A divisão por trajetória também não garante separação por ambiente físico, portanto não demonstra generalização para locais inéditos.

Os testes de integração comprovam execução e compatibilidade. Quatro atualizações não treinam uma política útil. Erro offline de trajetórias não mede taxa de sucesso ou colisões de um robô. O trabalho final ainda requer treinamento comparável do baseline e das trocas de módulos, análise e relatório de até duas páginas.
