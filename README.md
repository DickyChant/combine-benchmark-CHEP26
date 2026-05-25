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

Plots for the timing/memory information for HIG-21-018 can be produced with

```bash
python HIG-21-018_stats.py --step initialfit --dataset prefit_asimov postfit_asimov observed --models STXStoSMEFTRotatedExpanded STXSStage1p2RatioZZ K1 A1_5PD --metrics Elapsed --labels 'SMEFT (STXS interpretation)' 'STXS' 'Coupling modifiers ($\kappa$-framework)' 'Signal strengths (production and decay)'
```
