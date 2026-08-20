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
import numpy as np

postprocessing_enabled = True
NON_VALID_NUMBER = -1.0  # a number that is not valid for time_step or cfl_number

try:
    import pandas as pd
    import matplotlib.pyplot as plt
except ImportError as e:
    print("Required libraries for postprocessing are not installed. Please install pandas and matplotlib.")
    postprocessing_enabled = False

from datetime import datetime
from pathlib import Path

class Run:
    def __init__(self, mesh, order, n_lvls, time_step, cfl_number, test_case):
        self.mesh = mesh
        self.order = order
        self.n_lvls = n_lvls
        self.time_step = NON_VALID_NUMBER if time_step is None else float(time_step)
        self.cfl_number = NON_VALID_NUMBER if cfl_number is None else float(cfl_number)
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
    new_file["cfl_number"] = run.cfl_number
    new_file["use_cfl"] = run.cfl_number != NON_VALID_NUMBER

    # build the new json file
    with open(file_path, 'w') as f:
        json.dump(new_file, f, indent=4)

def organize_runs(config):
    # runs with time variation
    time_runs = [Run(mesh, order, n_lvls, time_step, None, test_case) for mesh, order, n_lvls, time_step, test_case in itertools.product(config['meshes'], config['orders'], config['n_lvls'], config['time_steps'], config['test_numbers'])]

    # runs with CFL variation
    cfl_runs = [Run(mesh, order, n_lvls, None, cfl_number, test_case) for mesh, order, n_lvls, cfl_number, test_case in itertools.product(config['meshes'], config['orders'], config['n_lvls'], config['cfl_numbers'], config['test_numbers'])]

    # total runs
    runs = time_runs + cfl_runs

    if len(runs) == 0:
        raise ValueError("No runs were generated. Please check the configuration parameters.")

    return time_runs + cfl_runs

def execute_run(config, run, timestamp):
    
    # path to the executable
    exe_path = Path(config["exe_path"])

    #path to the json file for this run - note that both the executable and the run folder are in the same directory
    json_path = Path(config["output_path"]) / timestamp / "_config" / f"{repr(run)}.json"
    
    # execute the command
    command = [str(exe_path), str(json_path)]
    print(f"Executing run: {repr(run)}")
    output = subprocess.run(command, capture_output=True, text=True)

    # print the output and errors
    if not config["hide_output"]:
        print(f"Command output: {output.stdout}")

    if output.stderr:
        print(f"Command errors: {output.stderr}", file=sys.stderr)
    if output.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {output.returncode}")

    return [output.stdout, output.stderr, output.returncode]

def save_results(csv_file, run, output, returncode):

    # regex patterns to extract data from the output
    mesh_pattern = re.compile(
        r"Mesh\s+(?P<mesh>\d+):\s+h=(?P<h>\S+)\s+"
        r"L2=(?P<L2>\S+)\s+L2_int=(?P<L2_int>\S+)\s+"
        r"Energy=(?P<Energy>\S+)"
    )

    # regex patterns to extract time step and CFL number from the output
    time_step_pattern = re.compile(r"Time step:\s*(?P<time_step>\S+)")
    cfl_pattern = re.compile(r"CFL number:\s*(?P<CFL>\S+)")
    
    # extract data from the output and store it in a list of dictionaries
    rows = []
    pending_mesh = None
    pending_time_step = None

    for line in output.splitlines():
        mesh_match = mesh_pattern.search(line)
        if mesh_match:
            pending_mesh = mesh_match.groupdict()
            pending_time_step = None
            continue

        time_step_match = time_step_pattern.search(line)
        if time_step_match and pending_mesh is not None:
            pending_time_step = time_step_match.group("time_step")
            continue

        cfl_match = cfl_pattern.search(line)
        if cfl_match and pending_mesh is not None:
            rows.append({
                **pending_mesh,
                "CFL": cfl_match.group("CFL"),
                "time_step": pending_time_step if pending_time_step is not None else NON_VALID_NUMBER,
                "order": run.order,
                "test_number": run.test_case,
                "mesh": run.mesh,
                "mesh_level": pending_mesh["mesh"],
                "run": repr(run),
                "returncode": returncode,
            })
            pending_mesh = None
            pending_time_step = None

    # csv file fieldnames
    fieldnames = [
        "run",
        "test_number",
        "order",
        "time_step",
        "mesh",
        "mesh_level",
        "h",
        "L2",
        "L2_int",
        "Energy",
        "CFL",
        "returncode",
    ]

    # add data to the csv file
    is_new = not csv_file.exists()
    with csv_file.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def perform_computation(config, runs, timestamp):

    run_dir = Path(config["output_path"]) / timestamp

    for run in runs:
        output, stderr, returncode = execute_run(config, run, timestamp)
        save_results(run_dir / "results.csv", run, output, returncode)

def analyze_results(csv_file):

    # build dataframe from csv file
    df = pd.read_csv(csv_file)
    postprocessing_dir = csv_file.parent / "postprocessing"
    postprocessing_dir.mkdir(parents=True, exist_ok=True)

    # show content
    print(df)

    # group by test case
    test_case_groups = df.groupby("test_number")

    for test_case, group in test_case_groups:
        print(f"Analyzing test case: {test_case}")
        # print(group)

        # --- space convergence analysis ---
        space_convergence_analysis(test_case, group, postprocessing_dir)

        # --- time convergence analysis ---
        time_convergence_analysis(test_case, group, postprocessing_dir)


def format_value_for_filename(value):
    return str(value).replace(".", "p").replace("-", "m")

def apply_unique_legend():
    handles, labels = plt.gca().get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    plt.legend(unique.values(), unique.keys())

def space_convergence_analysis(test_case, df, postprocessing_dir):
    # sort the orders and setup plots
    orders = sorted(df["order"].unique())
    reference_linestyles = ["--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2)), (0, (1, 2)), "solid"]
    saved_any = False

    for order in orders:
        # gather data for this order and timestep
        order_df = df[df["order"] == order]
        order_time_step_groups = order_df.groupby("time_step")

        # prepare plotting
        valid_plot = False
        initial_x_values = []
        initial_error_values = []
        plt.figure()

        for time_step, group in order_time_step_groups:

            #group by h and sort by h
            ordered_group = group.sort_values("h")

            # only plot if there are more than one data points
            if len(ordered_group) > 1:
                valid_plot = True
                
                initial_x_values.append(ordered_group["h"].iloc[0])
                initial_error_values.append(ordered_group["L2"].iloc[0])

                # L2 norm error
                plt.plot(
                    ordered_group["h"],
                    ordered_group["L2"],
                    marker="o",
                    label="L2 Error",
                )

                # Energy norm error
                plt.plot(
                    ordered_group["h"],
                    ordered_group["Energy"],
                    marker="s",
                    label="Energy Error",
                )

                # reference slopes for convergence rates
                reference_x0 = np.mean(initial_x_values)
                reference_y0 = np.mean(initial_error_values)
                reference_x = np.geomspace(ordered_group["h"].min(), ordered_group["h"].max(), 100)
                order_int = int(order)
                reference_slopes = list(range(order_int - 1, order_int + 2))
                if order_int == 1:
                    reference_slopes = [s for s in reference_slopes if s != 0]

                for slope_idx, slope in enumerate(reference_slopes):
                    offset_scale = 1.0 + 0.35 * (slope_idx + 1)
                    shifted_x0 = reference_x0 * offset_scale
                    shifted_y0 = reference_y0 * offset_scale
                    linestyle = reference_linestyles[slope_idx % len(reference_linestyles)]
                    plt.plot(
                        reference_x,
                        shifted_y0 * (reference_x / shifted_x0) ** slope,
                        linestyle=linestyle,
                        color="black",
                        label=fr"$h^{{{slope}}}$",
                    )

                # plot settings
                plt.xscale("log")
                plt.yscale("log")
                plt.xlabel("h")
                plt.ylabel("Error")
                plt.title(
                    f"Space Convergence - Test Case {test_case}, Order {order}, time_step={time_step}"
                )
                apply_unique_legend()
                plt.grid(True, which="both", linestyle="--", alpha=0.5)

                safe_time_step = format_value_for_filename(time_step)
                plot_path = postprocessing_dir / (
                    f"space_convergence_test_{test_case}_order_{order}_time_step_{safe_time_step}.png"
                )
                plt.savefig(plot_path, dpi=150, bbox_inches="tight")
                plt.close()
                plt.figure()
                saved_any = True

                # save picture
                print(f"Saved plot: {plot_path}")

        if not valid_plot:
            plt.close()
            print(
                f"Not enough data points to plot space convergence for test case {test_case}, order {order}."
            )
            continue

        plt.close()

    if not saved_any:
        print(f"Not enough data points to plot space convergence for test case {test_case}.")
        
def time_convergence_analysis(test_case, df, postprocessing_dir):
    orders = sorted(df["order"].unique())
    reference_linestyles = ["--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]
    saved_any = False

    for order in orders:
        order_df = df[df["order"] == order]
        order_h_groups = order_df.groupby("h")

        valid_plot = False
        initial_x_values = []
        initial_error_values = []
        plt.figure()

        for h_value, group in order_h_groups:
            ordered_group = group.sort_values("time_step")

            if len(ordered_group) > 1:
                valid_plot = True
                initial_x_values.append(ordered_group["time_step"].iloc[0])
                initial_error_values.append(ordered_group["L2"].iloc[0])
                plt.plot(
                    ordered_group["time_step"],
                    ordered_group["L2"],
                    marker="o",
                    label="L2 Error",
                )
                plt.plot(
                    ordered_group["time_step"],
                    ordered_group["Energy"],
                    marker="s",
                    label="Energy Error",
                )

                reference_x0 = np.mean(initial_x_values)
                reference_y0 = np.mean(initial_error_values)
                reference_x = np.geomspace(
                    ordered_group["time_step"].min(), ordered_group["time_step"].max(), 100
                )
                reference_slopes = [1, 2, 3]

                for slope_idx, slope in enumerate(reference_slopes):
                    offset_scale = 1.0 + 0.35 * (slope_idx + 1)
                    shifted_x0 = reference_x0 * offset_scale
                    shifted_y0 = reference_y0 * offset_scale
                    plt.plot(
                        reference_x,
                        shifted_y0 * (reference_x / shifted_x0) ** slope,
                        linestyle=reference_linestyles[slope_idx % len(reference_linestyles)],
                        color="black",
                        label=f"Reference slope {slope}",
                    )

                plt.xscale("log")
                plt.yscale("log")
                plt.xlabel("Time Step")
                plt.ylabel("Error")
                plt.title(
                    f"Time Convergence - Test Case {test_case}, Order {order}, h={h_value}"
                )
                apply_unique_legend()
                plt.grid(True, which="both", linestyle="--", alpha=0.5)

                safe_h = format_value_for_filename(h_value)
                plot_path = postprocessing_dir / (
                    f"time_convergence_test_{test_case}_order_{order}_h_{safe_h}.png"
                )
                plt.savefig(plot_path, dpi=150, bbox_inches="tight")
                plt.close()
                plt.figure()
                saved_any = True
                print(f"Saved plot: {plot_path}")

        if not valid_plot:
            plt.close()
            print(
                f"Not enough data points to plot time convergence for test case {test_case}, order {order}."
            )
            continue

        plt.close()

    if not saved_any:
        print(f"Not enough data points to plot time convergence for test case {test_case}.")

    return
    
def main():

    # find current script directory
    script_dir = Path(__file__).resolve().parent

    # load the config file
    config = open_json_file(script_dir / "benchmark_wave_parameters.json")
    config["output_path"] = str(
        (script_dir / config["output_path"]).resolve()
    )

    # extend the paths in the config to be absolute paths
    config["base_json"] = str((script_dir / config["base_json"]).resolve())
    config["exe_path"] = str((script_dir / config["exe_path"]).resolve())

    # create a timestamp for the run and a directory to store all output
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_UTC")
    run_dir = Path(config["output_path"]) / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    # organize the runs
    print("Organizing runs...")
    runs = organize_runs(config)

    # build the json files for each run
    for run in runs:
        build_json_file(config, run, timestamp)    

    # perform the computations
    print("Performing computations...")
    perform_computation(config, runs, timestamp)

    # postprocessing
    if postprocessing_enabled:
        print("Starting postprocessing...")
        analyze_results(run_dir / "results.csv")


if __name__ == "__main__":
    sys.exit(main())

