# idea: on a json file collect all parameters for a specific run:
#   - mesh
#   - output settings
#   - sequence of orders
#   - sequence of mesh refinements
#   - sequence of cfl / time_step
#   - other simulation parameters 

import json
import itertools
import copy
import sys
import subprocess
import csv
import re
from datetime import datetime
from pathlib import Path

class Run:
    def __init__(self, mesh, order, n_lvls, time_step, test_case):
        self.mesh = mesh
        self.order = order
        self.n_lvls = n_lvls
        self.time_step = time_step
        self.test_case = test_case

        #self.other_params = other_params
        # self.output_settings = output_settings

    def __repr__(self):
        return f"run_case_{self.test_case}_mesh_{self.mesh}_order_{self.order}_n_lvls_{self.n_lvls}_time_step_{self.time_step}"

    
def open_json_file(file_path):
    with open(file_path) as f:
        data = json.load(f)
    return data

def build_json_file(config, run, timestamp):

    # create directories if they don't exist
    output_dir = Path(config["output_path"]) / timestamp
    config_dir = output_dir / "_config"
    config_dir.mkdir(parents=True, exist_ok=True)

    # build new file from base one
    file_path = config_dir / f"{repr(run)}.json"
    base_file = open_json_file(config["base_json"])
    new_file = copy.deepcopy(base_file)

    # overvrite the parameters in the new file
    new_file['mesh_kind'] = run.mesh
    new_file['order'] = run.order
    new_file['n_lvls'] = run.n_lvls
    new_file['time_step'] = run.time_step
    new_file['test_number'] = run.test_case
    new_file['only_final'] = True
    new_file["output_path"] = str(output_dir)

    # build the new json file
    with open(file_path, 'w') as f:
        json.dump(new_file, f, indent=4)

def organize_runs(config):
    runs = [Run(mesh, order, n_lvls, time_step, test_case) for mesh, order, n_lvls, time_step, test_case in itertools.product(config['meshes'], config['orders'], config['n_lvls'], config['time_steps'], config['test_numbers'])]
    return runs

def execute_run(config, run, timestamp):
    
    # path to the executable
    exe_path = Path(config["exe_path"])

    #path to the json file for this run - note that both the executable and the run folder are in the same directory
    json_path = Path(config["output_path"]) / timestamp / "_config" / f"{repr(run)}.json"
    
    # execute the command
    command = [str(exe_path), str(json_path)]
    print(f"Executing command: {' '.join(command)}")
    output = subprocess.run(command, capture_output=True, text=True)

    # print the output and errors
    # print(f"Command output: {output.stdout}")

    if output.stderr:
        print(f"Command errors: {output.stderr}", file=sys.stderr)
    if output.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {output.returncode}")

    return [output.stdout, output.stderr, output.returncode]

def save_results(csv_file, run, output, returncode):
    mesh_pattern = re.compile(
        r"Mesh\s+(?P<mesh>\d+):\s+h=(?P<h>\S+)\s+"
        r"L2=(?P<L2>\S+)\s+L2_int=(?P<L2_int>\S+)\s+"
        r"Energy=(?P<Energy>\S+)"
    )

    cfl_pattern = re.compile(r"CFL number:\s*(?P<CFL>\S+)")
    rows = []
    pending_mesh = None

    for line in output.splitlines():
        mesh_match = mesh_pattern.search(line)
        if mesh_match:
            pending_mesh = mesh_match.groupdict()
            continue

        cfl_match = cfl_pattern.search(line)
        if cfl_match and pending_mesh is not None:
            rows.append({
                **pending_mesh,
                "CFL": cfl_match.group("CFL"),
                "time_step": run.time_step,
                "run": repr(run),
                "returncode": returncode,
            })
            pending_mesh = None

    fieldnames = [
        "run",
        "time_step",
        "mesh",
        "h",
        "L2",
        "L2_int",
        "Energy",
        "CFL",
        "returncode",
    ]
    is_new = not csv_file.exists()
    with csv_file.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def main():

    script_dir = Path(__file__).resolve().parent

    # load the config file
    config = open_json_file(script_dir / "benchmark_wave_parameters.json")
    config["output_path"] = str(
        (script_dir / config["output_path"]).resolve()
    )
    config["base_json"] = str((script_dir / config["base_json"]).resolve())
    config["exe_path"] = str((script_dir / config["exe_path"]).resolve())

    # create a timestamp for the run and a directory to store all output
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_UTC")
    run_dir = Path(config["output_path"]) / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    # organize the runs
    runs = organize_runs(config)

    # build the json files for each run
    for run in runs:
        print(f"Created run: {repr(run)}")
        build_json_file(config, run, timestamp)
        output, stderr, returncode = execute_run(config, run, timestamp)
        save_results(run_dir / "results.csv", run, output, returncode)


if __name__ == "__main__":
    sys.exit(main())

