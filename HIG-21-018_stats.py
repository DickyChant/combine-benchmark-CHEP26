# To produce the plot in the slides: 
# python HIG-21-018_stats.py --step initialfit --dataset prefit_asimov postfit_asimov observed --models STXStoSMEFTRotatedExpanded STXSStage1p2RatioZZ K1 A1_5PD --metrics Elapsed --labels 'SMEFT (STXS interpretation)' 'STXS' 'Coupling modifiers ($\kappa$-framework)' 'Signal strengths (production and decay)'

import argparse
import colorsys
import json
import logging

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from matplotlib.patches import Patch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("HIG-21-018_stats")
hep.style.use("CMS")
STATS_PATH = "HIG-21-018_stats.json"
CMAP = ["#3f90da", "#ffa90e", "#832db6", "#a96b59", "#92dadd", "#b9ac70", "#bd1f01"]
HATCHES = ["", "/", "x"]
MAX_METRICS = 2
MEMORY_UNIT = "KB"
MEMORY_TARGET_UNIT = "GB"
TIME_UNIT = "s"
TIME_TARGET_UNIT = "hr"

def convert_memory(value: float) -> float:
    if MEMORY_UNIT == MEMORY_TARGET_UNIT:
        return value

    if MEMORY_UNIT == "KB" and MEMORY_TARGET_UNIT == "GB":
        return value / (1024 * 1024)
    elif MEMORY_UNIT == "MB" and MEMORY_TARGET_UNIT == "GB":
        return value / 1024
    else:
        raise ValueError(f"Unsupported memory unit conversion from {MEMORY_UNIT} to {MEMORY_TARGET_UNIT}")

def convert_time(value: float) -> float:
    if TIME_UNIT == TIME_TARGET_UNIT:
        return value

    if TIME_UNIT == "s" and TIME_TARGET_UNIT == "min":
        return value / 60
    elif TIME_UNIT == "s" and TIME_TARGET_UNIT == "hr":
        return value / 3600
    else:
        raise ValueError(f"Unsupported time unit conversion from {TIME_UNIT} to {TIME_TARGET_UNIT}")

def load_stats(path: str = STATS_PATH) -> dict:
    with open(path) as f:
        stats = json.load(f)
    return stats

def get_metric(stats: dict, model: str, metric: str) -> float:
    return stats[model][metric]

def gather_stats(stats: dict, step: str, metrics: list, datasets: list, models: list) -> dict:
    # Structure of stats is {step: {metric: {model__dataset: value}}}
    # We want to gather stats keyed by model, then dataset, then metric
    gathered = {}
    for metric in metrics:
        for model in models:
            for dataset in datasets:
                key = f"{model}__{dataset}"
                value = stats[step][metric][key]
                if model not in gathered:
                    gathered[model] = {}
                if dataset not in gathered[model]:
                    gathered[model][dataset] = {}
                gathered[model][dataset][metric] = value
    return gathered

def _shade_colour(hex_color: str, factor: float) -> tuple:
    """
    Shade a hex color by a factor. Factor < 1.0 will darken the color, while factor > 1.0 will lighten the color.

    Args:
        hex_color (str): The hex color to shade, in the format "#RRGGBB".
        factor (float): The factor by which to shade the color. Factor < 1.0 will darken the color, while factor > 1.0 will lighten the color.

    Returns:
        tuple: The shaded color as an RGB tuple with values in the range [0, 1].
    """
    rgb = tuple(int(hex_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    h, l, s = colorsys.rgb_to_hls(*rgb)  # noqa: E741
    l = max(0.0, min(1.0, l * factor))  # noqa: E741
    return colorsys.hls_to_rgb(h, l, s)

def plot_stats(stats: dict, step: str, metrics: list, datasets: list, models: list, output_dir: str = "results"):
    """
    Plot the stats for the given step, metrics, datasets, and models. Each group of bars corresponds to a model, and within each group we have bars for each dataset, colored by metric. Each dataset has a different *shade* of the same color, and each metric has a different *color*. We support a maximum of 2 metrics, so we can use different y-axes for each metric if needed.

    Args:
        stats (dict): The stats to plot, keyed by model, then dataset, then metric.
        step (str): The step to plot.
        metrics (list): The list of metrics to plot.
        datasets (list): The list of datasets to plot.
        models (list): The list of models to plot.
        output_dir (str): The directory to save the plots.
    """
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(5 * len(models), 12))
    ax2 = ax.twinx() if len(metrics) == 2 else None

    # Loop over metrics, then datasets, then models to plot the bars
    x = np.arange(len(models))
    total_bars = len(metrics) * len(datasets)
    bar_width = 0.8 / total_bars
    shade_factors = np.linspace(0.8, 1.2, len(datasets))
    base_colors = [CMAP[i % len(CMAP)] for i in range(len(metrics))]
    for metric_index, metric in enumerate(metrics):
        metric_axis = ax2 if metric_index == 1 and ax2 is not None else ax
        for dataset_index, dataset in enumerate(datasets):
            values = [stats[model][dataset][metric] for model in models]
            converted_values = []
            for value in values:
                if metric.lower() == "mem":
                    converted_values.append(convert_memory(value))
                elif metric.lower() == "elapsed":
                    converted_values.append(convert_time(value))
                else:
                    converted_values.append(value)
            color = _shade_colour(base_colors[metric_index], shade_factors[dataset_index])
            offset = (metric_index * len(datasets) + dataset_index) * bar_width
            inner_space = ((2*metric_index) - 1) * bar_width * (len(metrics) -1) / 10
            metric_axis.bar(
                x + offset + inner_space,
                converted_values,
                width=bar_width,
                label=f"{dataset} {metric}",
                color=color,
                alpha=0.9,
                hatch=HATCHES[dataset_index % len(HATCHES)]
            )

    # Handle up to two legends and different y-axes if we have two metrics
    ax.set_xticks(x + (total_bars - 1) * bar_width / 2, models)
    ax.set_xticklabels([stats[model]["label"] for model in models], rotation=12, ha="center")
    
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    if ax2 is not None:
        ax2.set_ylim(0, ax2.get_ylim()[1] * 1.1)
    
    # Map "Mem" to "Memory (GB)" and "Time" to "Time (s)" for better y-axis labels
    y_label_map = {"Mem": f"Memory ({MEMORY_TARGET_UNIT})", "Elapsed": f"Time ({TIME_TARGET_UNIT})"}
    legend_handles = []
    for metric_index, metric in enumerate(metrics):
        handles = [
            Patch(
                facecolor=_shade_colour(base_colors[metric_index], shade_factors[dataset_index]),
                edgecolor="black",
                hatch=HATCHES[dataset_index % len(HATCHES)],
                label=' '.join(x.capitalize() if i == 0 else x for i, x in enumerate(dataset.split('_'))),
            )
            for dataset_index, dataset in enumerate(datasets)
        ]
        legend_handles.append((metric, handles))
    if len(metrics) == 1:
        ax.set_ylabel(y_label_map.get(metrics[0], metrics[0]))
        ax.legend(
            handles=legend_handles[0][1],
            loc="upper right",
            fontsize=24,
            ncol=3,
        )
    else:
        ax.set_ylabel(y_label_map.get(metrics[0], metrics[0]))
        ax2.set_ylabel(y_label_map.get(metrics[1], metrics[1]))
        legend_1 = ax.legend(
            handles=legend_handles[0][1],
            title=y_label_map.get(legend_handles[0][0], legend_handles[0][0]).split()[0],
            loc="upper left",
            fontsize=24,
            title_fontsize=24,
            ncol=3,
        )
        ax.add_artist(legend_1)
        ax.legend(
            handles=legend_handles[1][1],
            title=y_label_map.get(legend_handles[1][0], legend_handles[1][0]).split()[0],
            loc="upper right",
            fontsize=24,
            title_fontsize=24,
            ncol=3,
        )

    hep.cms.label(
        "Preliminary",
        data=True,
        com=13,
        lumi=138,
    )
    # Add a label for the step being plotted in the top left corner
    ax.text(
        0.02, 0.97, 
        f"HIG-21-018 - {step.capitalize()}",
        transform=ax.transAxes,
        fontsize=24,
        verticalalignment='top'
    )

    plt.tight_layout()
    plt.savefig(f"{output_dir}/stats_{step}.png")
    plt.savefig(f"{output_dir}/stats_{step}.pdf")
    logger.info(f"Plot saved to {output_dir}/stats_{step}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default=STATS_PATH, help="Path to stats file")
    parser.add_argument("--step", type=str, required=True, help="Step to analyze")
    parser.add_argument("--dataset", nargs="+", help="List of datasets to analyze")
    parser.add_argument("--models", nargs="+", required=True, help="List of models to analyze")
    parser.add_argument("--metrics", nargs="+", required=True, help="List of metrics to analyze")
    parser.add_argument("--labels", nargs="+", required=True, help="List of names for the models to display in the plot")
    parser.add_argument("--output", default="results", help="Output directory for plots")
    args = parser.parse_args()

    if len(args.metrics) > MAX_METRICS:
        logger.error(f"Too many metrics specified. Maximum is {MAX_METRICS}.")
        exit(1)
    stats = load_stats(args.path)
    stats = gather_stats(stats, args.step, args.metrics, args.dataset, args.models)
    # Attach labels to the stats for easier plotting
    for model, label in zip(args.models, args.labels):
        if model in stats:
            stats[model]["label"] = label

    logger.info(stats)
    plot_stats(stats, args.step, args.metrics, args.dataset, args.models, args.output)
