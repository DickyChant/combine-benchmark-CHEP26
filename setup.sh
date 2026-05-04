#!/usr/bin/env bash
LCG_RELEASE=dev3/latest
LCG_PATH=/cvmfs/sft.cern.ch/lcg/views/$LCG_RELEASE/x86_64-el9-gcc13-opt
source $LCG_PATH/setup.sh
source $LCG_PATH/bin/thisroot.sh
echo "Using ROOT: $(root-config --git-revision)"
cd HiggsAnalysis/CombinedLimit
export PATH=$PWD/build/bin:$PATH
export LD_LIBRARY_PATH=$PWD/build/lib:$LD_LIBRARY_PATH
export PYTHONPATH=$PWD/build/python:$PYTHONPATH
ulimit -s unlimited
cd ../../
