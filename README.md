# Benchmarks for the “Developments in Combine” talk at CHEP 2026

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

We consider two backends for the benchmarks: the default `combine` backend and the RooFit automatic differentiation backend `codegen`. These can be set using the `--nllbackend` flag at fit time. We run with each backend on two different models. The first demonstrating AD on the custom `RooParametricHist` Combine class and the other demonstrating AD on a model based on the native `RooHistPdf` which relies on the custom `VerticalInterpPdf` Combine class for interpolation.

The benchmarks are run with the `benchmarkSingle.py` script, driven by the `doBenchmarks.py` script.

```bash
$ python doBenchmarks.py
TODO output
```
