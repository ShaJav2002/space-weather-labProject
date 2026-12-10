"""Lab 4 Task 2: change one component per experiment."""
from src.train_proposed import (
    PREPROCESSORS, PROPOSED, RESULTS, SAVED, load_model, np, pd, score, train_variant,
)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(PREPROCESSORS / "dst_windows.npz") as stored:
        data = dict(stored)
    full = load_model(PROPOSED, compile=False)
    _, full_scores = score(full, data)
    rows = [dict(variant="Full proposed", **full_scores)]
    variants = {
        "Without temporal CNN": dict(temporal=False),
        "Without recent-hour path": dict(recent=False),
        "Without storm weighting": dict(weighted=False),
    }
    for name, options in variants.items():
        path = SAVED / "ablations" / (name.lower().replace(" ", "_") + ".keras")
        model, _ = train_variant(data, path, **options)
        _, metrics = score(model, data)
        rows.append(dict(variant=name, **metrics))
    table = pd.DataFrame(rows)
    table["delta_mae_nt"] = table.mae_nt - full_scores["mae_nt"]
    table.to_csv(RESULTS / "lab4_ablation_table.csv", index=False)
    ax = table.plot.barh(x="variant", y="delta_mae_nt", legend=False, color="#24608b")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(xlabel="MAE change vs full proposed (nT)", ylabel="")
    ax.figure.tight_layout()
    ax.figure.savefig(RESULTS / "ablation.png", dpi=160)
    plt.close(ax.figure)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
