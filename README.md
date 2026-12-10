# Benchmarks for the “Developments in Combine” talk at CHEP 2026

Code to reproduce the results shown at [CHEP 26](https://indico.cern.ch/event/1471803/contributions/6968206/)

## Setup

We use Combine version `v10.6.0` paired with ROOT from the LCG `dev3` release. The benchmarks were run on a machine with two Intel Xeon Gold 6240 CPUs and 187 GB of RAM running Rocky Linux 9.7. First, setup LCG:

```bash
$ LCG_RELEASE=dev3/latest
$ LCG_PATH=/cvmfs/sft.cern.ch/lcg/views/$LCG_RELEASE/x86_64-el9-gcc13-opt
$ source $LCG_PATH/setup.sh
$ source $LCG_PATH/bin/thisroot.sh
$ echo "Using ROOT: $(root-config --git-revision)"
Using ROOT: dfeb8f8e
```

then Combine:

```bash
$ git -c advice.detachedHead=false clone --depth 1 --branch v10.6.0 https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit.git HiggsAnalysis/CombinedLimit
$ cd HiggsAnalysis/CombinedLimit
$ git grep -l '\.removeRange(' -- '*.py' | xargs sed -i 's/\(\S\+\)\.removeRange(\([^)]*\))/\1.removeMin(\2); \1.removeMax(\2)/g'
$ git grep -l -e '->removeRange()' -- '*.cc' | xargs sed -i 's/\([[:alnum:]_>]\+\)->removeRange();/\1->removeMin(); \1->removeMax();/g' # Hack to fix removeRange() deprecation
$ mkdir build
$ cd build
$ cmake ..
$ cmake --build . -j8
$ cd ..
$ export PATH=$PWD/build/bin:$PATH
$ export LD_LIBRARY_PATH=$PWD/build/lib:$LD_LIBRARY_PATH
$ export PYTHONPATH=$PWD/build/python:$PYTHONPATH
$ ulimit -s unlimited
$ ctest --test-dir build/test --output-on-failure
Internal ctest changing into directory: /home/hep/tr1123/CHEP26/HiggsAnalysis/CombinedLimit/build/test
Test project /home/hep/tr1123/CHEP26/HiggsAnalysis/CombinedLimit/build/test
...
100% tests passed, 0 tests failed out of 38
```

Once everything is built, use `source setup.sh` in future for a faster setup.

## Benchmarks

We consider two backends for the benchmarks: the default `combine` backend and the RooFit automatic differentiation backend `codegen`. These can be set using the `--nllbackend` flag at fit time. At present we include the `RooParametricHist` benchmark, which uses the statistical model from [CMS-HIG-21-012](repository.cern/communities/cms-statistical-models/requests/6d16241a-a3f7-438b-b11a-d1202c620ee2). The benchmark can be run with

```bash
python benchmarkSingle.py --model RooParametricHist
```

### combine-jax backend

[combine-jax](https://github.com/DickyChant/combine-jax) takes Combine's command line and runs the fits in JAX on a CPU or a GPU. `benchmarkSingle.py` can add it as a further backend, `combine-jax-cpu` or `combine-jax-gpu`:

```bash
$ python benchmarkSingle.py --model RooParametricHist --backends combine codegen combine-jax-cpu \
    --combine-jax-setup /path/to/combine-jax/runtime/setup.sh
```

combine-jax runs from its own runtime, built with its `scripts/setup_runtime.py` (JAX, plus a CMSSW area with Combine v10.3.3 that converts the datacard and reads the workspace). Each combine-jax run is a subprocess in a clean environment that sources the runtime's `setup.sh`, on the text datacard with the model's `t2w_opts` passed as `--text2workspace`, and with `fit_opts` (and `scan_opts`) unchanged. Some settings:

- since combine-jax 2a1ea03, its MultiDimFit defaults are Combine's: Migrad's steps (`--jax-minimizer migrad`: Minuit2's parabolic line search, Davidon update, EDM and Dcovar) and `--cminDefaultMinimizerStrategy 1`. Strategy 1 follows Minuit2's rule, checking a converged fit with the exact AD Hessian (one Hessian-vector product per parameter) where Minuit2 uses its numerical Hessian, i.e. only while Migrad's covariance estimate is uncertain (Dcovar > 0.05); 2 checks every fit. Earlier combine-jax versions default to BFGS steps and strategy 0, so pass `--combine-jax-strategy 1` and `'--combine-jax-opts=--jax-minimizer migrad'` to compare them with Combine's defaults. `'--extra-fit-opts=--cminDefaultMinimizerStrategy 0'` puts every backend at 0;
- `COMBINE_JAX_CPU_THREADS`, if set, fixes the CPU thread count (combine-jax otherwise uses every CPU it may run on);
- `--extra-fit-opts` adds options to `fit_opts` for every backend (e.g. `'--extra-fit-opts=-t -1'` for the Asimov dataset), `--scan-opts` replaces `scan_opts`, and `--combine-jax-opts` adds options for combine-jax only. combine-jax needs `-t -1` or `-D <dataset>` and, for observed data, an explicit `--jax-analysis`.

combine-jax's times come from the receipt each run writes next to its output (`cards/<model>/higgsCombine_<model>_<backend>_<step>.MultiDimFit.json`): *Minimisation* is the fits on the device, *XLA compilation* and *Workspace import* are paid once per model (drawn faded, like RooFit's JIT steps). text2workspace is left out, as for the native backends; the native bars do not include reading the workspace either, while combine-jax's *Workspace import* does.

The fits and the plots can be run apart. `--fits-only` runs the fits and makes no plots, e.g. `--backends combine-jax-gpu --fits-only` on a GPU machine. `--plots-only` makes the plots from the logs, receipts and `results/` of earlier runs (copied into `cards/<model>` and `results/`), without running or converting anything; pass the same `--backends`, `--steps`, `--extra-fit-opts` and `--scan-opts` as the runs. This is also a way round plotting environments where `mplhep.cms.label` fails: with matplotlib 3.11 and mplhep 1.1.0 (LCG_110a), `plt.tight_layout()` raises `TypeError: only 0-dimensional arrays can be converted to Python scalars`; LCG_109 (matplotlib 3.10.8, mplhep 0.4.1) plots fine.

Plots for the timing/memory information for HIG-21-018 can be produced with

```bash
python HIG-21-018_stats.py --step initialfit --dataset prefit_asimov postfit_asimov observed --models STXStoSMEFTRotatedExpanded STXSStage1p2RatioZZ K1 A1_5PD --metrics Elapsed --labels 'SMEFT (STXS interpretation)' 'STXS' 'Coupling modifiers ($\kappa$-framework)' 'Signal strengths (production and decay)'
```
