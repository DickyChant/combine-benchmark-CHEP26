import os
import subprocess
import argparse
import json
import ROOT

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
        print(f"t2w output already exists for model '{model}'. Skipping t2w step.")
        return

    cwd = os.getcwd()
    base_cmd = f"cd {os.path.join('cards', model)} && "
    combine_cmd = f"text2workspace.py {model_config['t2w_opts']} {model_config['card']}"
    reset_cmd = f"cd {cwd}"
    cmd = base_cmd + combine_cmd + " && " + reset_cmd
    print(f"Running t2w with command: {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def write_debug_macro(model, model_config):
    # Get workspace from the t2w step
    ws_dir = os.path.join('cards', model)
    ws_file = os.path.join(ws_dir, model_config['card'].replace('.txt', '.root'))
    if not os.path.exists(ws_file):
        print(f"Workspace file '{ws_file}' not found.")
        return
    with ROOT.TFile.Open(ws_file) as f:
        ws = f.Get("w")

    # Setup Combine and create the NLL
    ROOT.gInterpreter.Declare("#include <HiggsAnalysis/CombinedLimit/interface/Combine.h>")
    ROOT.Combine.setNllBackend("codegen")
    ROOT.RooMsgService.instance().getStream(1).removeTopic(ROOT.RooFit.Minimization)
    pdf = ws["model_s"]
    data = ws["data_obs"]
    constrain = ws.set("nuisances")
    offset = False
    nll = ROOT.CombineUtils.combineCreateNLL(pdf, data, constrain, offset)

    # Write the debug macro
    ROOT.RooFit.Experimental.writeCodegenDebugMacro(nll, model)
    os.rename(f"{model}.C", os.path.join(ws_dir, f"{model}.C"))
    print(f"Debug macro written to {os.path.join(ws_dir, f'{model}.C')}")


def run_initialfit(model, model_config, backend="combine", force=False):
    if not force and os.path.exists(os.path.join('cards', model, "higgsCombineTest.MultiDimFit.mH120.root")):
        print(f"Initial fit output already exists for model '{model}'. Skipping initial fit step.")
        return

    cwd = os.getcwd()
    base_cmd = f"cd {os.path.join('cards', model)} && "
    combine_cmd = f"combine -M MultiDimFit {model_config['card'].replace('.txt', '.root')} {model_config['fit_opts']} --nllbackend {backend}"
    reset_cmd = f"cd {cwd}"
    cmd = base_cmd + combine_cmd + " && " + reset_cmd
    print(f"Running initial fit with command: {cmd}")
    subprocess.run(cmd, shell=True, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run benchmarks for different models.")
    parser.add_argument("--model", type=str, required=True, help="The model to benchmark.")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory to store the benchmark results.")
    parser.add_argument("--config", type=str, default="models.json", help="Path to the models configuration file.")
    args = parser.parse_args()

    # Setup
    ensure_output_dir(args.output_dir)
    with open(args.config, 'r') as f:
        models = json.load(f)
    if args.model not in models:
        raise KeyError(f"Model '{args.model}' not found in configuration. Available models: {list(models.keys())}")

    # t2w
    ensure_input(os.path.join('cards', args.model))
    run_t2w(args.model, models[args.model], force=False)

    # get generated code
    write_debug_macro(args.model, models[args.model])

    # initial fit
    run_initialfit(args.model, models[args.model], force=True, backend="combine")
    run_initialfit(args.model, models[args.model], force=True, backend="codegen")
