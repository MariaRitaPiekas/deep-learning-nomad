"""Copy completed real results into shareable CSVs and a generated report."""
import argparse
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="original-seed0")
    p.add_argument("--eval-seed", type=int, default=12345)
    p.add_argument("--eval-batch-size", type=int, default=16)
    args = p.parse_args()
    if Path(args.name).name != args.name or args.name in {".", "..", ""}:
        p.error("--name must be a folder name")
    run = ROOT / "runs/baseline" / args.name
    test = run / f"test-seed{args.eval_seed}-batch{args.eval_batch_size}"
    config = json.loads((run / "config.json").read_text())
    train = json.loads((run / "training_summary.json").read_text())
    summary = json.loads((test / "summary.json").read_text())
    if train["status"] != "completed" or summary["checkpoint_sha256"] != train["checkpoint_sha256"]:
        raise RuntimeError("Training/evaluation is incomplete or checkpoint hashes differ")
    with (run / "epochs.csv").open(newline="") as stream:
        epochs = list(csv.DictReader(stream))
    if len(epochs) != config["epochs"]:
        raise RuntimeError("Missing epoch records")
    out = ROOT / "results/baseline" / args.name / test.name
    if out.exists():
        raise FileExistsError(f"{out} already exists; preserve this export")
    out.mkdir(parents=True)
    for name in ("epochs.csv", "train_batches.csv", "config.json", "training_summary.json"):
        shutil.copy2(run / name, out / name)
    for name in ("metrics.csv", "examples.csv", "waypoints.csv", "summary.json"):
        shutil.copy2(test / name, out / name)
    with (out / "parameters.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["parameter", "value"])
        for key, value in config.items():
            writer.writerow([key, json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value])
    lines = ["# NoMaD original no subconjunto RECON", "",
             f"Execução `{args.name}`, semente de treino {config['seed']}, {config['epochs']} épocas, "
             f"batch {config['batch_size']}, {config['train_examples']} exemplos de treino.", "",
             "Reprodução parcial, treinada do zero com as 24 trajetórias selecionadas do RECON. "
             "A arquitetura e a função de treino dos autores foram preservadas. "
             "O checkpoint é o EMA da última época, sem seleção usando o teste.", "",
             f"Teste: {summary['test_examples']} exemplos; {summary['valid_action_examples']} válidos "
             f"para métricas de ação. Semente de avaliação: {summary['eval_seed']}.", "",
             "| Métrica | Média | N | Unidade |", "| --- | ---: | ---: | --- |"]
    for row in summary["metrics"]:
        lines.append(f"| {row['metric']} | {row['mean']:.6f} | {row['n']} | {row['unit']} |")
    lines += ["", f"Tempo de treinamento acumulado: {train['total_training_seconds']:.2f} s. "
              f"Tempo de avaliação, incluindo dados e gravação dos CSVs: {summary['evaluation_seconds']:.2f} s.", "",
              f"SHA256 do checkpoint: `{summary['checkpoint_sha256']}`.", "",
              "Os CSVs usam ponto decimal e vírgula como separador. As métricas de ação excluem "
              "`action_valid=0`; MSE de ruído e de distância incluem todos os exemplos. "
              "ADE/FDE usam a escala de 0,25 m por unidade normalizada do RECON.", "",
              "Uma trajetória é amostrada por modo e exemplo. Não há seleção da melhor amostra. "
              "MSE/ADE/FDE contra uma única trajetória demonstrada podem penalizar outras ações válidas, "
              "especialmente no modo exploratório. Estes resultados offline não medem sucesso ou colisões "
              "em um robô, e uma única semente de treino não estima variabilidade entre treinamentos.", "",
              "O scheduler foi avançado duas vezes por época, como no loop original; o mascaramento "
              "da perda de distância também mantém o comportamento dos autores. "
              "Detalhes do protocolo: `docs/TREINAR_ORIGINAL.md`."]
    (out / "relatorio.md").write_text("\n".join(lines) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = [int(r["epoch"]) for r in epochs]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for key, label in [("total_loss", "Total"), ("diffusion_loss", "Difusão")]:
        axes[0].plot(x, [float(r[key]) for r in epochs], label=label)
    axes[1].plot(x, [float(r["dist_loss"]) for r in epochs], color="#b45f06")
    for ax, title in zip(axes, ["Perda total e difusão", "Perda de distância"]):
        ax.set(title=title, xlabel="Época", ylabel="Perda média por exemplo")
        ax.grid(alpha=0.25)
    axes[0].legend()
    fig.savefig(out / "training_curves.png", dpi=180)
    plt.close(fig)
    print(f"CSVs, report and plot: {out}")


if __name__ == "__main__":
    main()
