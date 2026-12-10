"""combine-jax as a further backend for benchmarkSingle.py.

combine-jax (https://github.com/DickyChant/combine-jax) takes Combine's command line and runs the fits
in JAX on a CPU or a GPU. It brings its own runtime: JAX, plus a native Combine v10.3.3 that converts
the text datacard (text2workspace.py with the model's ``t2w_opts``, as Combine does for a text input)
and reads the workspace. Each run is therefore a subprocess in a clean environment that sources the
runtime's ``setup.sh``; its timings come from the receipt the run writes next to its output
(``higgsCombine_<tag>.MultiDimFit.json``), not from the log.
"""

import json
import logging
import os
import shlex
import subprocess
import time

logger = logging.getLogger(__name__)

BACKENDS = ("combine-jax-cpu", "combine-jax-gpu")

# combine-jax's steps, keyed like TIMING_STRINGS: True where the cost is paid once per model and can be
# amortised over fits (drawn faded, as for RooFit's JIT and Clad steps).
STEPS = {
    "Minimisation": False,  # the fits themselves, on the device
    "Seeding step": False,  # Migrad's seed (diagonal second derivatives), once per global point
    "XLA compilation": True,  # lowering and compiling the fit loops
    "Workspace import": True,  # native workspace read and conversion to arrays
}

# Receipt stages that are not part of the workspace import
_NOT_IMPORT = ("device_check", "text2workspace", "fit")

# Environment passed through to the clean subprocess. COMBINE_JAX_CPU_THREADS sets the CPU thread count
# (combine-jax otherwise uses every CPU the process may run on); XLA_FLAGS e.g. points XLA at a CUDA toolkit.
_KEEP = ("HOME", "USER", "LANG", "TMPDIR", "_CONDOR_SCRATCH_DIR", "CUDA_VISIBLE_DEVICES", "KRB5CCNAME",
         "COMBINE_JAX_CPU_THREADS", "XLA_FLAGS")  # fmt: skip


def is_combine_jax(backend: str) -> bool:
    return backend in BACKENDS


def _tag(model: str, backend: str, step: str) -> str:
    return f"{model}_{backend}_{step}"


def _directory(model: str) -> str:
    return os.path.join("cards", model)


def output_file(model: str, backend: str, step: str) -> str:
    return os.path.join(_directory(model), f"higgsCombine_{_tag(model, backend, step)}.MultiDimFit.root")


def receipt_file(model: str, backend: str, step: str) -> str:
    """The receipt combine-jax writes next to its output: stages, timings and the fit report"""
    return output_file(model, backend, step).removesuffix(".root") + ".json"


def run(model, model_config, backend, step, setup, strategy=None, extra_opts="", force=False):
    """Run ``combine-jax -M MultiDimFit`` on the model's text datacard.

    Args:
        model (str): The model name
        model_config (dict): The model's entry in models.json
        backend (str): One of ``BACKENDS``
        step (str): ``initialfit`` or ``scan``
        setup (str): The combine-jax runtime's setup.sh
        strategy (int): --cminDefaultMinimizerStrategy, or None for combine-jax's default (since combine-jax
            2a1ea03, 1 with Migrad's steps, as Combine; before, 0 with BFGS's). 0 stops on the estimated EDM,
            as Minuit2 strategy 0. 1 follows Minuit2's strategy 1: the EDM is checked with the exact Hessian
            (one Hessian-vector product per parameter) while Migrad's covariance estimate is uncertain
            (Dcovar > 0.05). 2 checks it after every fit
        extra_opts (str): Further options, e.g. the scan options
        force (bool): Rerun even if a receipt exists
    """
    tag = _tag(model, backend, step)
    if not force and os.path.exists(receipt_file(model, backend, step)):
        logger.info(f"{step} receipt already exists for model '{model}' and backend '{backend}'. Skipping.")
        return
    if not setup or not os.path.exists(setup):
        raise FileNotFoundError(f"combine-jax runtime setup '{setup}' not found; pass --combine-jax-setup")
    device = backend.rsplit("-", 1)[1]
    command = [
        "combine-jax", "-M", "MultiDimFit", model_config["card"],
        f"--text2workspace={model_config['t2w_opts']}",  # one token: argparse takes "-P ..." for an option
        *shlex.split(model_config["fit_opts"]), *shlex.split(extra_opts),
        *(["--cminDefaultMinimizerStrategy", str(strategy)] if strategy is not None else []), "--backend", device,
        "--output", os.path.basename(output_file(model, backend, step)), "--workdir", f"{tag}_workdir",
    ]  # fmt: skip
    script = f"source {shlex.quote(os.path.abspath(setup))} && {shlex.join(command)} &> {shlex.quote(tag + '.log')}"
    env = {key: os.environ[key] for key in _KEEP if key in os.environ}
    env["PATH"] = "/usr/bin:/bin"
    logger.info(f"Running combine-jax {step} with command: {shlex.join(command)}")
    started = time.perf_counter()
    subprocess.run(["bash", "-c", script], cwd=_directory(model), env=env, check=True)
    wall = time.perf_counter() - started
    with open(os.path.join(_directory(model), f"{tag}_wall.json"), "w") as f:
        json.dump({"wall_seconds": wall, "command": shlex.join(command)}, f, indent=1)


def parse_timing_info(model: str, backend: str, step: str) -> dict[str, float]:
    """The time in each of ``STEPS`` from a run's receipt.

    text2workspace is left out, as it is for the native backends.
    """
    with open(receipt_file(model, backend, step)) as f:
        receipt = json.load(f)
    stages, timings = receipt["stages"], receipt["fit"]["timings"]
    imported = sum(s["wall_seconds"] for name, s in stages.items() if name not in _NOT_IMPORT)
    return {
        "Minimisation": timings["execution_seconds"],
        "Seeding step": timings.get("seed_seconds", 0.0),
        "XLA compilation": timings.get("lower_seconds", 0.0) + timings.get("compile_seconds", 0.0),
        "Workspace import": imported + timings.get("prepare_seconds", 0.0),
    }


def iterations(model: str, backend: str, step: str) -> int | None:
    """Optimizer iterations of the global fit(s), as the native initial fit reports for its Migrad"""
    with open(receipt_file(model, backend, step)) as f:
        profiles = json.load(f)["fit"].get("profiles", [])
    counts = [p["iteration"] for p in profiles if p.get("kind") == "global" and "iteration" in p]
    return sum(counts) if counts else None
