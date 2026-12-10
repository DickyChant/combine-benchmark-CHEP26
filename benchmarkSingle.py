import argparse
import json
import logging
import os
import re
import subprocess

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import ROOT
from scipy.interpolate import interp1d

import combine_jax_backend as cj

hep.style.use("CMS")

cmap = ["#3f90da", "#ffa90e", "#832db6", "#a96b59", "#92dadd", "#b9ac70", "#bd1f01"]
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=cmap)
plt.rcParams["axes.labelsize"] = 30
plt.rcParams["xtick.labelsize"] = 26
plt.rcParams["ytick.labelsize"] = 26

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Steps in reverse order
TIMING_STRINGS = {
    "Minimisation": {
        "pattern": r"Info in <Minuit2>: VariableMetricBuilder Stop iterating after ((?:\d+ min )?\d+\.\d+)\s(\w+)", # Minuit2
        "can_amortise": False
    },
    "NegativeG2LineSearch": {
        "pattern": r"Info in <Minuit2>: NegativeG2LineSearch Done after ((?:\d+ min )?\d+\.\d+)\s(\w+)", # Minuit2
        "can_amortise": False
    },
    "Seeding step": {
        "pattern": r"Info in <Minuit2>: MnSeedGenerator Evaluated function and gradient in ((?:\d+ min )?\d+\.\d+)\s(\w+)", # Minuit2
        "can_amortise": False
    },
    "Gradient to machine code": {
        "pattern": r"\[#1\] INFO:Fitting -- Gradient IR to machine code time: (\d+\.\d+)\s(\w+)", # Clad
        "can_amortise": True
    },
    "Gradient generation": {
        "pattern": r"\[#1\] INFO:Fitting -- Gradient generation time: (\d+\.\d+)\s(\w+)", # Clad 
        "can_amortise": True
    },
    "Function JIT": {
        "pattern": r"\[#1\] INFO:Fitting -- Function JIT time: (\d+\.\d+)\s(\w+)", # RooFit
        "can_amortise": True
    },
    "NLL creation": {
        "pattern":r"\[#1\] INFO:Fitting -- Creation of NLL object took (\d+\.\d+)\s(\w+)", # RooFit
        "can_amortise": True
    },
}


NATIVE_BACKENDS = ("combine", "codegen")

# Every step that can be plotted, bottom of the stack first, and whether it can be amortised
ALL_STEPS = {step: info["can_amortise"] for step, info in TIMING_STRINGS.items()}
ALL_STEPS.update({step: amortise for step, amortise in cj.STEPS.items() if step not in ALL_STEPS})


def parse_timing_info(log: list[str], sum_all: bool = True) -> dict[str, float]:
    """Extract timing info from a fit log

    Args:
        log (list[str]): The log to extract from

    Returns:
        dict[str, float]: The time taken for each step in ``TIMING_STRINGS``
    """
    timings = {}
    for step, info in TIMING_STRINGS.items():
        pattern = info["pattern"]
        total_time = 0.0
        for line in log:
            match = re.search(pattern, line)
            if match:
                # Minuit2 writes a time of a minute or more as e.g. "1 min 49.7013 s"
                minutes, _, seconds = match.group(1).rpartition(" min ")
                time = 60 * int(minutes or 0) + float(seconds)
                unit = match.group(2)
                if unit == "ms":
                    time /= 1000
                total_time += time
                if not sum_all:
                    break
        timings[step] = total_time
    return timings


def plot_timings(
    timings: dict[str, dict[str, float]],
    model: str,
    num_points: int,
    title: str = "AD Benchmark",
    outdir: str = ".",
) -> None:
    """Plot the timings for each step in the fit for various backends

    Args:
        timings (dict[str, dict[str, float]]): The timings to plot, keyed by backend and step
        model (str): The model name
        num_points (int): The number of points to plot
        title (str): The title for the plot
    """
    backends = list(timings.keys())
    # Tom's steps always; combine-jax's own steps only when a backend has them
    steps = list(TIMING_STRINGS.keys()) + [
        step for step in ALL_STEPS if step not in TIMING_STRINGS and any(t.get(step) for t in timings.values())
    ]
    data = {step: [timings[backend].get(step, 0.0) for backend in backends] for step in steps}
    
    fig, ax = plt.subplots(figsize=(12, 12))

    # Stacked bar plot for each backend, stacked by step
    bottom = [0] * len(backends)
    for step in steps:
        if ALL_STEPS[step]:
            alpha = 0.25
        else:
            alpha = 1.0
        ax.bar(backends, data[step], bottom=bottom, label=step, alpha=alpha)
        bottom = [bottom[i] + data[step][i] for i in range(len(backends))]
    ax.set_xticks(range(len(backends)))
    ax.set_xticklabels(backends)
    ax.set_xlabel("Evaluation backend")
    ax.set_ylabel("Time (s)")
    ax.set_ylim(0, max(sum(data[step][i] for step in steps) for i in range(len(backends))) * 1.4)
    title_suffix = f": {num_points} point{'s' if num_points != 1 else ''}" if num_points is not None else ""
    ax.legend(
        ncol=2,
        title=f"{model}{title_suffix}",
        loc="upper left",
        # bbox_to_anchor=(0.0, 0.975),
        fontsize=24,
        title_fontsize=24,
        alignment="left",
    )
    # ax.text(
    #     0.025,
    #     0.975,
    #     f"{title}{title_suffix}",
    #     transform=ax.transAxes,
    #     ha="left",
    #     va="top",
    #     fontsize=16,
    # )
    hep.cms.label(
        "Preliminary",
        data=True,
        com=13,
        lumi=138,
    )
    plt.tight_layout()
    filename_suffix = "_sum-all" if num_points != 1 else ""
    plt.savefig(os.path.join(outdir, f"{title}{filename_suffix}.png"))
    plt.savefig(os.path.join(outdir, f"{title}{filename_suffix}.pdf"))
    logger.info(f"Written to {os.path.join(outdir, f'{title}{filename_suffix}.png')}")
    plt.close()


def _plot_scans_absolute(
    scans: dict[str, list[tuple[float, float]]],
    model: str,
    title: str = "Scan Benchmark",
    outdir: str = ".",
) -> None:
    """Plot the likelihood scans for each backend on an absolute scale

    Args:
        scans (dict[str, list[tuple[float, float]]]): The scans to plot, keyed by backend
        model (str): The model name
        title (str): The title for the plot
        outdir (str): The directory to save the plot
    """
    fig, ax = plt.subplots(figsize=(12, 12))
    linestyles = {
        "combine": "solid",
        "codegen": "dashed",
        "combine-jax-cpu": "dashdot",
        "combine-jax-gpu": "dotted",
    }
    for backend, points in scans.items():
        points.sort()
        x, y = zip(*points)
        f = interp1d(x, y, kind="cubic")
        xnew = np.linspace(min(x), max(x), 100)
        ynew = f(xnew)
        ax.plot(xnew, ynew, alpha=1, label=f"Backend: {backend}", linestyle=linestyles.get(backend, "solid"), lw=5)
        # ax.scatter(x, y, label=f"Backend: {backend}", zorder=10)

    ax.set_xlabel("r")
    ax.set_ylabel(r"$\Delta q$")
    ax.legend(
        fontsize=24,
        title=model,
        title_fontsize=24,
    )
    hep.cms.label(
        "Preliminary",
        data=True,
        com=13,
        lumi=138,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title}.png"))
    plt.savefig(os.path.join(outdir, f"{title}.pdf"))
    logger.info(f"Written to {os.path.join(outdir, f'{title}.png')}")
    plt.close()


def _plot_scans_relative(
    scans: dict[str, list[tuple[float, float]]],
    model: str,
    title: str = "Scan Benchmark",
    outdir: str = ".",
) -> None:
    """Plot scans in `scans` relative to the first backend in the dictionary

    Args:
        scans (dict[str, list[tuple[float, float]]]): The scans to plot, keyed by backend
        model (str): The model name
        title (str): The title for the plot
        outdir (str): The directory to save the plot
    """
    fig, ax = plt.subplots(figsize=(12, 12))
    reference_backend = next(iter(scans.keys()))
    # Match grid points by r rounded to 1e-6, so a float32 round trip in one backend's output does not unmatch them
    reference_points = {round(x, 6): y for x, y in scans[reference_backend]}
    for i, (backend, points) in enumerate(scans.items()):
        color = cmap[i % len(cmap)]
        if backend == reference_backend:
            continue
        points.sort()
        x, y = zip(*points)
        y_ref = [reference_points.get(round(xi, 6), np.nan) for xi in x]
        y_rel = [yi - y_ref[i] for i, yi in enumerate(y)]
        ax.scatter(x, y_rel, label=f"Backend: {backend}", color=color)
        f = interp1d(x, y_rel, kind="linear", bounds_error=False, fill_value=np.nan)
        xnew = np.linspace(min(x), max(x), 100)
        ynew = f(xnew)
        ax.plot(xnew, ynew, alpha=0.5, color=color)
        ax.axhline(0, color="gray", linestyle="--", alpha=0.5)

    ax.set_xlabel("r")
    ax.set_ylabel(rf"$\Delta q_{{backend}} - \Delta q_{{{reference_backend}}}$")
    ax.legend(
        title=model,
        title_fontsize=24,
        loc="upper right",
        fontsize=24
    )
    hep.cms.label(
        "Preliminary",
        data=True,
        com=13,
        lumi=138,
    )
    ax.set_ylim(top=1.65*ax.get_ylim()[1])
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title}_relative.png"))
    plt.savefig(os.path.join(outdir, f"{title}_relative.pdf"))
    logger.info(f"Written to {os.path.join(outdir, f'{title}_relative.png')}")
    plt.close()


def plot_scans(
    scans: dict[str, list[tuple[float, float]]],
    model: str,
    title: str = "Scan Benchmark",
    outdir: str = ".",
) -> None:
    """Plot the likelihood scans for each backend

    Args:
        scans (dict[str, list[tuple[float, float]]]): The scans to plot, keyed by backend
        model (str): The model name
        title (str): The title for the plot
        outdir (str): The directory to save the plot
    """
    _plot_scans_absolute(scans, model, title, outdir)
    _plot_scans_relative(scans, model, title, outdir)


def ensure_output_dir(output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)


def ensure_input(path):
    # Check if we have .root files in the current directory
    if not any(fname.endswith('.root') for fname in os.listdir(path)):
        return
    # Make an input directory and copy the .root files there
    os.makedirs(os.path.join(path, 'input'), exist_ok=True)
    subprocess.run(f"cp {os.path.join(path, '*.root')} {os.path.join(path, 'input')}", shell=True, check=True)


def run_t2w(model, model_config, force=False):
    if not force and os.path.exists(os.path.join('cards', model, model_config['card'].replace('.txt', '.root'))):
        logger.info(f"t2w output already exists for model '{model}'. Skipping t2w step.")
        return

    cwd = os.getcwd()
    base_cmd = f"cd {os.path.join('cards', model)} && "
    combine_cmd = f"text2workspace.py {model_config['t2w_opts']} {model_config['card']}"
    reset_cmd = f"cd {cwd}"
    cmd = base_cmd + combine_cmd + " && " + reset_cmd
    logger.info(f"Running t2w with command: {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def write_debug_macro(model, model_config, force=False):
    if not force and os.path.exists(os.path.join('cards', model, f"{model}.C")):
        logger.info(f"Debug macro already exists for model '{model}'. Skipping debug macro generation.")
        return

    # Get workspace from the t2w step
    ws_dir = os.path.join('cards', model)
    ws_file = os.path.join(ws_dir, model_config['card'].replace('.txt', '.root'))
    if not os.path.exists(ws_file):
        logger.error(f"Workspace file '{ws_file}' not found.")
        return
    with ROOT.TFile.Open(ws_file) as f:
        ws = f.Get("w")

    # Setup Combine and create the NLL
    ROOT.gInterpreter.Declare("#include <HiggsAnalysis/CombinedLimit/interface/Combine.h>")
    ROOT.Combine.setNllBackend("codegen")
    ROOT.RooMsgService.instance().getStream(1).removeTopic(ROOT.RooFit.Minimization)
    ROOT.RooMsgService.instance().getStream(1).removeTopic(ROOT.RooFit.NumericIntegration)
    pdf = ws["model_s"]
    data = ws["data_obs"]
    constrain = ws.set("nuisances")
    offset = False
    logger.info(f"Writing generated code for {model}...")
    nll = ROOT.CombineUtils.combineCreateNLL(pdf, data, constrain, offset)

    # Write the debug macro
    ROOT.RooFit.Experimental.writeCodegenDebugMacro(nll, model)
    os.rename(f"{model}.C", os.path.join(ws_dir, f"{model}.C"))
    logger.info(f"Debug macro written to {os.path.join(ws_dir, f'{model}.C')}")


def run_initialfit(model, model_config, outdir, backend="combine", force=False):
    if not force and os.path.exists(os.path.join('cards', model, f"{model}_{backend}_initialfit.log")):
        logger.info(f"Initial fit output already exists for model '{model}'. Skipping initial fit step.")
        return

    cwd = os.getcwd()
    base_cmd = f"cd {os.path.join('cards', model)} && "
    combine_cmd = f"combine -M MultiDimFit {model_config['card'].replace('.txt', '.root')} {model_config['fit_opts']} --nllbackend {backend} -v 3 &> {model}_{backend}_initialfit.log"
    reset_cmd = f"cd {cwd}"
    cmd = base_cmd + combine_cmd + " && " + reset_cmd
    logger.info(f"Running initial fit with command: {cmd}")
    subprocess.run(cmd, shell=True, check=True)

    # Extract number of iterations from the log and write to json
    iterations = None
    pattern = r"Number of iterations (\d+)"
    with open(os.path.join('cards', model, f"{model}_{backend}_initialfit.log")) as f:
        log = f.readlines()
    for line in log:
        match = re.search(pattern, line)
        if match:
            iterations = int(match.group(1))
            break
    if iterations is not None:
        with open(os.path.join(outdir, f"{model}_{backend}_iterations.json"), "w") as f:
            json.dump({"iterations": iterations}, f)
    else:
        logger.warning(f"Could not find number of iterations in log for model '{model}' and backend '{backend}'.")


def run_scan(model, model_config, outdir, backend="combine", force=False):
    if not force and os.path.exists(os.path.join('cards', model, f"{model}_{backend}_scan.log")):
        logger.info(f"Scan output already exists for model '{model}'. Skipping scan step.")
        return

    cwd = os.getcwd()
    base_cmd = f"cd {os.path.join('cards', model)} && "
    combine_cmd = f"combine -M MultiDimFit {model_config['card'].replace('.txt', '.root')} {model_config['fit_opts']} {model_config['scan_opts']} --nllbackend {backend} -v 3 &> {model}_{backend}_scan.log"
    reset_cmd = f"cd {cwd}"
    cmd = base_cmd + combine_cmd + " && " + reset_cmd
    logger.info(f"Running scan with command: {cmd}")
    subprocess.run(cmd, shell=True, check=True)

    # Extract the scan points from the root file and write to json
    scan_points = []
    with ROOT.TFile.Open(os.path.join('cards', model, "higgsCombineTest.MultiDimFit.mH120.root")) as f:
        tree = f.Get("limit")
        for entry in tree:
            r = entry.r
            nll = entry.deltaNLL * 2
            scan_points.append((r, nll))
    with open(os.path.join(outdir, f"{model}_{backend}_scan_points.json"), "w") as f:
        json.dump(scan_points, f)


def load_scan_points(path: str) -> list[tuple[float, float]]:
    """(r, 2*deltaNLL) for every entry of a MultiDimFit output's limit tree"""
    scan_points = []
    with ROOT.TFile.Open(path) as f:
        tree = f.Get("limit")
        for entry in tree:
            scan_points.append((entry.r, entry.deltaNLL * 2))
    return scan_points


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run benchmarks for different models.")
    parser.add_argument("--model", type=str, required=True, help="The model to benchmark.")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory to store the benchmark results.")
    parser.add_argument("--config", type=str, default="models.json", help="Path to the models configuration file.")
    parser.add_argument(
        "--backends",
        nargs="+",
        default=list(NATIVE_BACKENDS),
        choices=[*NATIVE_BACKENDS, *cj.BACKENDS],
        help="Backends to run and plot, in plotting order; the first is the reference of the relative scan plot.",
    )
    parser.add_argument(
        "--combine-jax-setup",
        default=os.environ.get("COMBINE_JAX_SETUP"),
        help="setup.sh of a combine-jax runtime (default: $COMBINE_JAX_SETUP); needed for the combine-jax backends.",
    )
    parser.add_argument(
        "--combine-jax-strategy",
        type=int,
        choices=(0, 1, 2),
        help="--cminDefaultMinimizerStrategy for combine-jax (default: combine-jax's own; 1, as Combine, since "
        "combine-jax 2a1ea03, 0 before). 1 follows Minuit2's strategy 1 with the exact Hessian in place of the "
        "numerical one: a converged fit is checked while Migrad's covariance estimate is uncertain (Dcovar > 0.05). "
        "2 checks every fit.",
    )
    parser.add_argument(
        "--fits-only", action="store_true", help="Run the fits but make no plots (e.g. for a GPU-only job)."
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Make the plots from the logs, receipts and results of earlier runs, without running anything.",
    )
    parser.add_argument(
        "--steps", nargs="+", default=["initialfit", "scan"], choices=["initialfit", "scan"], help="Steps to run."
    )
    parser.add_argument(
        "--extra-fit-opts",
        default="",
        help="Options appended to the model's fit_opts for every backend, e.g. '-t -1' to fit the Asimov dataset.",
    )
    parser.add_argument(
        "--scan-opts",
        help="Replace the model's scan_opts, e.g. to scan only where every backend's fits converge.",
    )
    parser.add_argument(
        "--combine-jax-opts",
        default="",
        help="Options for the combine-jax backends only, e.g. '--jax-analysis hig21012' to fit observed data.",
    )
    args = parser.parse_args()
    if args.fits_only and args.plots_only:
        parser.error("--fits-only and --plots-only exclude each other")

    # Setup
    ensure_output_dir(args.output_dir)
    with open(args.config) as f:
        models = json.load(f)
    if args.model not in models:
        raise KeyError(f"Model '{args.model}' not found in configuration. Available models: {list(models.keys())}")
    model_config = dict(models[args.model])
    if args.extra_fit_opts:
        model_config["fit_opts"] = f"{model_config['fit_opts']} {args.extra_fit_opts}"
    if args.scan_opts:
        model_config["scan_opts"] = args.scan_opts
    native = [backend for backend in args.backends if backend in NATIVE_BACKENDS]

    # t2w (combine-jax converts the text datacard with its own text2workspace.py)
    if not args.plots_only:
        ensure_input(os.path.join('cards', args.model))
        if native:
            run_t2w(args.model, model_config, force=False)

    # get generated code
    if "codegen" in args.backends and not args.plots_only:
        write_debug_macro(args.model, model_config, force=False)

    def run_cj(backend, step, extra_opts=""):
        cj.run(args.model, model_config, backend, step, args.combine_jax_setup,
               strategy=args.combine_jax_strategy, extra_opts=f"{extra_opts} {args.combine_jax_opts}")  # fmt: skip

    # initial fit
    for backend in args.backends if "initialfit" in args.steps and not args.plots_only else ():
        if cj.is_combine_jax(backend):
            run_cj(backend, "initialfit")
            iterations = cj.iterations(args.model, backend, "initialfit")
            if iterations is not None:
                with open(os.path.join(args.output_dir, f"{args.model}_{backend}_iterations.json"), "w") as f:
                    json.dump({"iterations": iterations}, f)
        else:
            run_initialfit(args.model, model_config, args.output_dir, force=False, backend=backend)
    timings = {}
    for backend in args.backends if "initialfit" in args.steps else ():
        if cj.is_combine_jax(backend):
            timings[backend] = cj.parse_timing_info(args.model, backend, "initialfit")
            continue
        with open(os.path.join('cards', args.model, f"{args.model}_{backend}_initialfit.log")) as f:
            log = f.readlines()
        timings[backend] = parse_timing_info(log, sum_all=False)
    if not args.fits_only and "initialfit" in args.steps:
        plot_timings(timings, args.model, num_points=1, title=args.model, outdir=args.output_dir)

    # scan
    if "scan" not in args.steps:
        raise SystemExit(0)
    for backend in () if args.plots_only else args.backends:
        if cj.is_combine_jax(backend):
            run_cj(backend, "scan", model_config["scan_opts"])
            with open(os.path.join(args.output_dir, f"{args.model}_{backend}_scan_points.json"), "w") as f:
                json.dump(load_scan_points(cj.output_file(args.model, backend, "scan")), f)
        else:
            run_scan(args.model, model_config, args.output_dir, force=False, backend=backend)
    if args.fits_only:
        raise SystemExit(0)
    timings = {}
    for backend in args.backends:
        if cj.is_combine_jax(backend):
            timings[backend] = cj.parse_timing_info(args.model, backend, "scan")
            continue
        with open(os.path.join('cards', args.model, f"{args.model}_{backend}_scan.log")) as f:
            log = f.readlines()
        timings[backend] = parse_timing_info(log, sum_all=True)
    num_points = int(re.search(r"--points\s+(\d+)", model_config["scan_opts"]).group(1))
    plot_timings(timings, args.model, num_points=num_points, title=f"{args.model}_scan", outdir=args.output_dir)
    scans = {}
    for backend in args.backends:
        with open(os.path.join(args.output_dir, f"{args.model}_{backend}_scan_points.json")) as f:
            scans[backend] = json.load(f)
    plot_scans(scans, args.model, title=f"{args.model}_scan", outdir=args.output_dir)
