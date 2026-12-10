"""Plot RMSE results from bob_enkf_era5.py's correct() summary."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

SUMMARY_JSON = "data/bob_cyclone_enkf_era5/bob_enkf_summary.json"
OUT_DIR = "plots/bob_cyclones"

METHODS = ["global", "bob", "sameday"]
METHOD_COLORS = {"global": "#4C72B0", "bob": "#DD8452", "sameday": "#55A868"}
METHOD_LABELS = {"global": "global", "bob": "bob", "sameday": "sameday"}

VAR_LABELS = {
    "2m_temperature": "2m temperature",
    "mean_sea_level_pressure": "MSLP",
    "10m_u_component_of_wind": "10m u-wind",
    "10m_v_component_of_wind": "10m v-wind",
    "total_precipitation_6hr": "precip (6hr)",
    "temperature": "temperature",
    "geopotential": "geopotential",
    "u_component_of_wind": "u-wind",
    "v_component_of_wind": "v-wind",
    "vertical_velocity": "vertical velocity",
    "specific_humidity": "specific humidity",
}

VAR_UNITS = {
    "2m_temperature": "K",
    "mean_sea_level_pressure": "Pa",
    "10m_u_component_of_wind": "m/s",
    "10m_v_component_of_wind": "m/s",
    "total_precipitation_6hr": "m",
    "temperature": "K",
    "geopotential": "m$^2$/s$^2$",
    "u_component_of_wind": "m/s",
    "v_component_of_wind": "m/s",
    "vertical_velocity": "Pa/s",
    "specific_humidity": "kg/kg",
}


def load_summary():
    with open(SUMMARY_JSON) as f:
        return json.load(f)


def plot_pct_change(summary, out_path):
    variables = list(VAR_LABELS.keys())
    n_vars = len(variables)
    n_methods = len(METHODS)

    fig, ax = plt.subplots(figsize=(10, 7))
    bar_h = 0.8 / n_methods
    y = np.arange(n_vars)

    for i, method in enumerate(METHODS):
        means, stds = [], []
        for v in variables:
            pv = summary[method]["per_variable"][v]
            means.append(pv["pct_change_mean"])
            stds.append(pv["pct_change_std"])
        offset = (i - (n_methods - 1) / 2) * bar_h
        ax.barh(
            y + offset, means, height=bar_h * 0.9, xerr=stds,
            color=METHOD_COLORS[method], label=METHOD_LABELS[method],
            error_kw={"elinewidth": 1, "ecolor": "#555555", "capsize": 2},
        )

    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{VAR_LABELS[v]} ({VAR_UNITS[v]})" for v in variables])
    ax.invert_yaxis()
    ax.set_xlabel("EnKF RMSE change vs. raw rollout (%)")
    ax.set_title("Analogue-conditioned EnKF correction: RMSE change by variable and method\n(negative = correction improves RMSE)")
    ax.legend(title="analogue pool", loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_raw_vs_enkf(summary, out_path):
    variables = list(VAR_LABELS.keys())
    n_vars = len(variables)
    n_cols = 3
    n_rows = int(np.ceil(n_vars / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 3.2 * n_rows))
    axes = axes.flatten()

    bar_w = 0.35
    x = np.arange(len(METHODS))

    for ax, v in zip(axes, variables):
        raw_means = [summary[m]["per_variable"][v]["rmse_raw_mean"] for m in METHODS]
        raw_stds = [summary[m]["per_variable"][v]["rmse_raw_std"] for m in METHODS]
        enkf_means = [summary[m]["per_variable"][v]["rmse_enkf_mean"] for m in METHODS]
        enkf_stds = [summary[m]["per_variable"][v]["rmse_enkf_std"] for m in METHODS]

        ax.bar(x - bar_w / 2, raw_means, bar_w, yerr=raw_stds, label="raw",
               color="#B0B0B0", error_kw={"elinewidth": 1, "capsize": 2})
        ax.bar(x + bar_w / 2, enkf_means, bar_w, yerr=enkf_stds, label="EnKF",
               color="#4C72B0", error_kw={"elinewidth": 1, "capsize": 2})

        ax.set_xticks(x)
        ax.set_xticklabels(METHODS)
        ax.set_title(VAR_LABELS[v], fontsize=10)
        ax.set_ylabel(f"RMSE ({VAR_UNITS[v]})", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    for ax in axes[n_vars:]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2)
    fig.suptitle("Raw rollout vs. EnKF-corrected RMSE, by variable and analogue method", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_alpha_lambda(summary, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    means_a = [summary[m]["alpha_lambda"]["alpha_star_mean"] for m in METHODS]
    stds_a = [summary[m]["alpha_lambda"]["alpha_star_std"] for m in METHODS]
    means_l = [summary[m]["alpha_lambda"]["lambda_star_mean"] for m in METHODS]
    stds_l = [summary[m]["alpha_lambda"]["lambda_star_std"] for m in METHODS]
    colors = [METHOD_COLORS[m] for m in METHODS]

    axes[0].bar(METHODS, means_a, yerr=stds_a, color=colors,
                error_kw={"elinewidth": 1, "capsize": 4})
    axes[0].set_title("alpha* (fitted)")
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].bar(METHODS, means_l, yerr=stds_l, color=colors,
                error_kw={"elinewidth": 1, "capsize": 4})
    axes[1].set_title("lambda* (fitted)")
    axes[1].set_yscale("log")
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.suptitle("Fitted EnKF hyperparameters by analogue method (mean +- std over 20 cyclones)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = load_summary()
    plot_pct_change(summary, os.path.join(OUT_DIR, "rmse_pct_change.png"))
    plot_raw_vs_enkf(summary, os.path.join(OUT_DIR, "rmse_raw_vs_enkf.png"))
    plot_alpha_lambda(summary, os.path.join(OUT_DIR, "alpha_lambda_by_method.png"))
    print(f"Saved plots -> {OUT_DIR}")


if __name__ == "__main__":
    main()
