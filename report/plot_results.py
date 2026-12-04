"""Turn results/experiments.json and results/scaling.csv into report figures.

What:  One PNG per experiment plus strong and weak scaling plots, saved to
       results/figures/. Plain black and grey style for the written report.
How:   pandas + matplotlib on the small JSON/CSV result files (no Spark).
When:  After 05_experiments.py and scripts/run_scaling.sh.
       docker compose run --rm dashboard python report/plot_results.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.environ.get("RESULTS_DIR_HOST", os.path.join(ROOT, "results"))
FIGS = os.path.join(RESULTS, "figures")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "figure.dpi": 150,
})
GREYS = ["#000000", "#555555", "#888888", "#bbbbbb"]


def short(name):
    return name.split("_", 1)[1] if "_" in name else name


def bar(ax, labels, values, ylabel, title, annotate=None):
    colors = [GREYS[i % len(GREYS)] for i in range(len(values))]
    bars = ax.bar(labels, values, color=colors, edgecolor="black")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=20)
    if annotate:
        for b, text in zip(bars, annotate):
            ax.annotate(text, (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=8)


def save(fig, name):
    fig.tight_layout()
    path = os.path.join(FIGS, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def mb(x):
    return (x or 0) / 1e6


def plot_experiments(exp):
    e = exp.get("experiments", {})

    if "E1" in e:
        v = e["E1"]["variants"]
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
        labels = ["partitioned", "flat"]
        bar(axes[0], labels, [x["seconds_median"] for x in v], "seconds", "E1 query time")
        bar(axes[1], labels, [mb(x["input_bytes"]) for x in v], "MB read", "E1 bytes scanned")
        save(fig, "e1_partition_pruning.png")

    if "E2" in e:
        v = e["E2"]["variants"]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        bar(ax, [x["strategy_in_plan"] for x in v], [x["seconds_median"] for x in v], "seconds",
            "E2 join strategy", [f"shuffle {mb(x['shuffle_write_bytes']):.1f} MB" for x in v])
        save(fig, "e2_join_strategies.png")

    if "E3" in e:
        v = e["E3"]["variants"]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.plot([x["shuffle_partitions"] for x in v], [x["seconds_median"] for x in v],
                marker="o", color="black")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("spark.sql.shuffle.partitions")
        ax.set_ylabel("seconds")
        ax.set_title("E3 shuffle partition count")
        save(fig, "e3_shuffle_partitions.png")

    if "E4" in e:
        v = e["E4"]["variants"]
        labels = ["plain SMJ", "salted", "AQE skew join"]
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
        bar(axes[0], labels, [x["seconds_median"] for x in v], "seconds", "E4 skewed join time")
        imb = [x.get("partition_imbalance", {}).get("max_over_mean") for x in v[:2]]
        bar(axes[1], labels[:2], [i or 0 for i in imb], "max rows / mean rows",
            "E4 partition imbalance")
        save(fig, "e4_skew.png")

    if "E5" in e:
        v = e["E5"]["variants"]
        labels = [short(x["name"]).replace("rdd_", "") for x in v]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        bar(axes[0], labels, [mb(x["shuffle_write_bytes"]) for x in v], "MB shuffled",
            "E5 shuffle volume")
        bar(axes[1], labels, [x["seconds_median"] for x in v], "seconds", "E5 time")
        save(fig, "e5_combiners.png")

    if "E6" in e:
        v = e["E6"]["variants"]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        bar(ax, ["no cache", "materialize cache", "cached"], [x["seconds_median"] for x in v],
            "seconds", "E6 caching (3 queries)")
        save(fig, "e6_caching.png")

    if "E7" in e:
        v = e["E7"]["variants"]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        bar(ax, ["not bucketed", "bucketed"], [x["seconds_median"] for x in v], "seconds",
            "E7 bucketing", [f"{x['exchanges']} shuffles" for x in v])
        save(fig, "e7_bucketing.png")


def plot_scaling(path):
    df = pd.read_csv(path)
    df["cores"] = pd.to_numeric(df["cores"], errors="coerce")
    # Keep the latest run for every (scale, cores) pair.
    df = df.sort_values("timestamp").groupby(["scale", "cores"], as_index=False).last()

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for i, (scale, g) in enumerate(df.groupby("scale")):
        g = g.sort_values("cores")
        base = g["seconds_median"].iloc[0] * g["cores"].iloc[0]
        axes[0].plot(g["cores"], g["seconds_median"], marker="o", color=GREYS[i % 4],
                     label=f"x{scale} ({int(g['rows'].iloc[0]):,} rows)")
        axes[1].plot(g["cores"], base / g["seconds_median"], marker="o", color=GREYS[i % 4],
                     label=f"x{scale}")
    cores = sorted(df["cores"].dropna().unique())
    axes[1].plot(cores, cores, linestyle="--", color="black", label="ideal")
    axes[0].set_xlabel("executor cores")
    axes[0].set_ylabel("seconds")
    axes[0].set_title("Strong scaling: time")
    axes[1].set_xlabel("executor cores")
    axes[1].set_ylabel("speedup")
    axes[1].set_title("Strong scaling: speedup")
    for ax in axes:
        ax.legend(fontsize=7)
    save(fig, "scaling_strong.png")

    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i, (c, g) in enumerate(df.groupby("cores")):
        g = g.sort_values("rows")
        ax.plot(g["rows"] / 1e6, g["seconds_median"], marker="o", color=GREYS[i % 4],
                label=f"{int(c)} cores")
    ax.set_xlabel("rows (millions)")
    ax.set_ylabel("seconds")
    ax.set_title("Data size scaling")
    ax.legend(fontsize=7)
    save(fig, "scaling_data_size.png")


def main():
    os.makedirs(FIGS, exist_ok=True)
    exp_path = os.path.join(RESULTS, "experiments.json")
    if os.path.exists(exp_path):
        with open(exp_path) as fh:
            plot_experiments(json.load(fh))
    else:
        print("no experiments.json yet")
    scale_path = os.path.join(RESULTS, "scaling.csv")
    if os.path.exists(scale_path):
        plot_scaling(scale_path)
    else:
        print("no scaling.csv yet")


if __name__ == "__main__":
    main()
