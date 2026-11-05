#!/usr/bin/env python3
## ----------------------------------------------------------------------
##
## Copyright (C) 2024 - 2026 by the Vulpes authors.
## This file is part of Vulpes.
##
## Vulpes is free software; you can redistribute it and/or modify
## it under the terms of the GNU General Public License as published by
## the Free Software Foundation, either version 3 of the License, or
## (at your option) any later version.
##
## Vulpes is distributed in the hope that it will be useful,
## but WITHOUT ANY WARRANTY; without even the implied warranty of
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
## General Public License for more details.
##
## You should have received a copy of the GNU General Public License
## along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
##
## ----------------------------------------------------------------------

## Author: Andrea Cassara <andrea.cassara@mail.polimi.it>
## Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
## Author: Pedro Peixoto <ppeixoto@usp.br>
## Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

"""Wave equation benchmark: runs wave_2d_main on the cartesian product of the
meshes, orders, refinement levels and test cases, each with every time step and
every CFL number, and analyses the convergence in space, in space and time and
in the polynomial order.

All settings live in a config JSON (default: benchmark_wave_parameters.json next
to this script), and its paths are relative to this script. See wave_readme.md.

Usage:
    python3 benchmark_wave.py [config.json]

The tables and the plots need pandas and matplotlib: without them the runs are
still done and their results saved to results.csv.
"""

import json
import itertools
import copy
import sys
import subprocess
import csv
import re
import threading

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

postprocessing_enabled = True
NON_VALID_NUMBER = -1.0  # a number that is not valid for time_step or cfl_number

try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
except ImportError:
    print("Required libraries for postprocessing are not installed. Please install numpy, pandas and matplotlib.")
    postprocessing_enabled = False

# Parallelism
csv_lock = threading.Lock()

def save_results_thread_safe(csv_file, run, output, returncode):
    """Call save_results under a lock: the runs finish on different threads."""
    with csv_lock:
        save_results(csv_file, run, output, returncode)


class Run:
    def __init__(self, mesh, order, n_lvls, time_step, cfl_number, test_case):
        self.mesh = mesh
        self.order = order
        self.n_lvls = n_lvls
        self.time_step = NON_VALID_NUMBER if time_step is None else float(time_step)
        self.cfl_number = NON_VALID_NUMBER if cfl_number is None else float(cfl_number)
        self.test_case = test_case


    def __repr__(self):

        if self.time_step != NON_VALID_NUMBER:
            id = f"run_case_{self.test_case}_mesh_{self.mesh}_order_{self.order}_n_lvls_{self.n_lvls}_time_step_{self.time_step}"
        else:
            id = f"run_case_{self.test_case}_mesh_{self.mesh}_order_{self.order}_n_lvls_{self.n_lvls}_CFL_{self.cfl_number}"

        return id

    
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

    # overwrite the parameters in the new file
    new_file['mesh_kind'] = run.mesh
    new_file['order'] = run.order
    new_file['n_lvls'] = run.n_lvls
    new_file['time_step'] = run.time_step
    new_file['test_number'] = run.test_case
    new_file['only_final'] = True
    # one folder per run: runs differing only in the time step share the name of
    # the mesh file
    new_file["output_path"] = str(output_dir / repr(run))
    new_file["cfl_number"] = run.cfl_number
    new_file["use_cfl"] = run.cfl_number != NON_VALID_NUMBER
    if "final_time" in config:
        new_file["final_time"] = config["final_time"]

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
    else:
        print(f"{len(runs)} scheduled runs, with {config['max_parallel_jobs']} parallel jobs.")


    return runs

def execute_run(config, run, timestamp):
    
    # path to the executable
    exe_path = Path(config["exe_path"])

    #path to the json file for this run - note that both the executable and the run folder are in the same directory
    json_path = Path(config["output_path"]) / timestamp / "_config" / f"{repr(run)}.json"
    
    # execute the command
    command = [str(exe_path), str(json_path)]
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
        r"(?:h_min\(CFL\)=\S+\s+)?"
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


def perform_single_run(config, run, timestamp, total_runs, run_index):
    print(f"Executing run {run_index:02d} / {total_runs:02d}: {repr(run)}")
    
    output, stderr, returncode = execute_run(config, run, timestamp)
    
    run_dir = Path(config["output_path"]) / timestamp
    save_results_thread_safe(run_dir / "results.csv", run, output, returncode)
    
    return run


def perform_computation(config, runs, timestamp):

    max_workers = config.get("max_parallel_jobs", None)
    total_runs = len(runs)


    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(perform_single_run, config, run, timestamp, total_runs, i + 1)
            for i, run in enumerate(runs)
        ]

        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"Error during execution: {e}", file=sys.stderr)

def analyze_results(csv_file):

    # build dataframe from csv file
    df = pd.read_csv(csv_file)
    postprocessing_dir = csv_file.parent / "postprocessing"
    postprocessing_dir.mkdir(parents=True, exist_ok=True)

    # show content
    print(df)

    # group by test case and mesh kind: rates only make sense on one kind of mesh
    test_case_groups = df.groupby(["test_number", "mesh"])

    for (test_number, mesh), group in test_case_groups:
        test_case = f"{test_number}_mesh_{mesh}"
        print(f"Analyzing test case: {test_case}")

        # --- space convergence analysis ---
        space_convergence_analysis(test_case, group, postprocessing_dir)

        # --- time convergence analysis ---
        time_convergence_analysis(test_case, group, postprocessing_dir)

        # --- space-time convergence analysis ---
        space_time_convergence_analysis(test_case, group, postprocessing_dir)

        # --- order convergence analysis ---
        order_convergence_analysis(test_case, group, postprocessing_dir)


def format_value_for_filename(value):
    return str(value).replace(".", "p").replace("-", "m")

def apply_unique_legend():
    handles, labels = plt.gca().get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    plt.legend(unique.values(), unique.keys())

def compute_convergence_rates(x_values, y_values):
   
    x_values = list(x_values)
    y_values = list(y_values)

    rates = ["n.a."]
    for i in range(1, len(x_values)):
        rate = np.log(y_values[i] / y_values[i - 1]) / np.log(x_values[i] / x_values[i - 1])
        rates.append(rate)

    return rates

def compute_order_convergence_rates(orders, errors):
    orders = list(orders)
    errors = list(errors)

    rates = ["n.a."]
    for i in range(1, len(orders)):
        rate = np.log(errors[i] / errors[i - 1]) / (orders[i] - orders[i - 1])
        rates.append(rate)

    return rates

def space_convergence_analysis(test_case, df, postprocessing_dir):
    # sort the orders and setup plots
    orders = sorted(df["order"].unique())
    reference_linestyles = ["--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2)), (0, (1, 2)), "solid"]
    saved_any = False

    for order in orders:
        # gather data for this order and timestep
        order_df = df[(df["order"] == order) & (~df["run"].str.contains("CFL"))] 
        order_time_step_groups = order_df.groupby("time_step")

        # prepare plotting
        valid_plot = False
        plt.figure()

        for time_step, group in order_time_step_groups:

            #group by h and sort by h
            ordered_group = group.sort_values("h")

            # only plot if there are more than one data points
            if len(ordered_group) > 1:
                valid_plot = True
                
                normalized_h = ordered_group["h"] / ordered_group["h"].iloc[0]
                normalized_l2 = ordered_group["L2"] / ordered_group["L2"].iloc[0]
                normalized_energy = ordered_group["Energy"] / ordered_group["Energy"].iloc[0]

                # L2 norm error
                plt.plot(
                    normalized_h,
                    normalized_l2,
                    marker="o",
                    label="L2 Error",
                )

                # Energy norm error
                plt.plot(
                    normalized_h,
                    normalized_energy,
                    marker="s",
                    label="Energy Error",
                )

                # reference slopes for convergence rates
                reference_x = np.geomspace(normalized_h.min(), normalized_h.max(), 100)
                order_int = int(order)
                reference_slopes = list(range(order_int - 1, order_int + 2))
                if order_int == 1:
                    reference_slopes = [s for s in reference_slopes if s != 0]

                for slope_idx, slope in enumerate(reference_slopes):
                    offset_scale = 1.0 + 0.35 * (slope_idx + 1)
                    linestyle = reference_linestyles[slope_idx % len(reference_linestyles)]
                    plt.plot(
                        reference_x,
                        offset_scale * reference_x ** slope,
                        linestyle=linestyle,
                        color="black",
                        label=fr"$h^{{{slope}}}$",
                    )

                # plot settings
                plt.xscale("log")
                plt.yscale("log")
                plt.xlabel("h / h0")
                plt.ylabel("Error / Error0")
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

                # print convergence table with per-row convergence rates
                # (computed in the order rows are printed, i.e. the first
                # printed row is "n.a." and each other row's rate is
                # relative to the row printed just above it)
                display_group = ordered_group.iloc[::-1].copy()
                display_group["L2_rate"] = compute_convergence_rates(display_group["h"], display_group["L2"])
                display_group["Energy_rate"] = compute_convergence_rates(display_group["h"], display_group["Energy"])

                print(f"\nSpace convergence table for test case {test_case}, order {order}, time_step {time_step}:")
                print(display_group[["run", "h", "L2", "L2_rate", "Energy", "Energy_rate"]])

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
        order_df = df[(df["order"] == order) & (~df["run"].str.contains("CFL"))]  # Exclude CFL runs for time convergence analysis
        order_h_groups = order_df.groupby("h")

        valid_plot = False
        plt.figure()

        for h_value, group in order_h_groups:
            ordered_group = group.sort_values("time_step")

            if len(ordered_group) > 1:
                valid_plot = True
                normalized_time_step = ordered_group["time_step"] / ordered_group["time_step"].iloc[0]
                normalized_l2 = ordered_group["L2"] / ordered_group["L2"].iloc[0]
                normalized_energy = ordered_group["Energy"] / ordered_group["Energy"].iloc[0]
                plt.plot(
                    normalized_time_step,
                    normalized_l2,
                    marker="o",
                    label="L2 Error",
                )
                plt.plot(
                    normalized_time_step,
                    normalized_energy,
                    marker="s",
                    label="Energy Error",
                )

                reference_x = np.geomspace(
                    normalized_time_step.min(), normalized_time_step.max(), 100
                )
                reference_slopes = [1, 2, 3]

                for slope_idx, slope in enumerate(reference_slopes):
                    offset_scale = 1.0 + 0.35 * (slope_idx + 1)
                    plt.plot(
                        reference_x,
                        offset_scale * reference_x ** slope,
                        linestyle=reference_linestyles[slope_idx % len(reference_linestyles)],
                        color="black",
                        label=f"Reference slope {slope}",
                    )

                plt.xscale("log")
                plt.yscale("log")
                plt.xlabel("Time Step / Time Step0")
                plt.ylabel("Error / Error0")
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

                # print convergence table with per-row convergence rates
                # (computed in the order rows are printed, i.e. the first
                # printed row is "n.a." and each other row's rate is
                # relative to the row printed just above it)
                display_group = ordered_group.iloc[::-1].copy()
                display_group["L2_rate"] = compute_convergence_rates(display_group["time_step"], display_group["L2"])
                display_group["Energy_rate"] = compute_convergence_rates(display_group["time_step"], display_group["Energy"])

                print(f"\nTime convergence table for test case {test_case}, order {order}, h {h_value}:")
                print(display_group[["run", "time_step", "L2", "L2_rate", "Energy", "Energy_rate"]])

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

def space_time_convergence_analysis(test_case, df, postprocessing_dir):
    orders = sorted(df["order"].unique())

    reference_linestyles = [
        "--",
        "-.",
        ":",
        (0, (3, 1, 1, 1)),
        (0, (5, 2)),
        (0, (1, 2)),
        "solid",
    ]

    saved_any = False

    for order in orders:
        order_df = df[(df["order"] == order)& (~df["run"].str.contains("time_step"))]  # Exclude time_step runs for CFL convergence analysis
        order_CFL_groups = order_df.groupby("CFL")

        valid_plot = False

        for CFL, group in order_CFL_groups:
            ordered_group = group.sort_values("h")

            if len(ordered_group) < 2:
                continue

            valid_plot = True
            saved_any = True

            plt.figure()

            plt.plot(
                ordered_group["h"] / ordered_group["h"].iloc[0],
                ordered_group["L2"] / ordered_group["L2"].iloc[0],
                marker="o",
                label="L2 Error",
            )

            plt.plot(
                ordered_group["h"] / ordered_group["h"].iloc[0],
                ordered_group["Energy"] / ordered_group["Energy"].iloc[0],
                marker="s",
                label="Energy Error",
            )

            reference_slopes = [1, 2, 3]

            reference_x = np.geomspace(
                (ordered_group["h"] / ordered_group["h"].iloc[0]).min(),
                (ordered_group["h"] / ordered_group["h"].iloc[0]).max(),
                100,
            )

            for slope_idx, slope in enumerate(reference_slopes):
                offset_scale = 1.0 + 0.35 * (slope_idx + 1)

                linestyle = reference_linestyles[
                    slope_idx % len(reference_linestyles)
                ]

                plt.plot(
                    reference_x,
                    offset_scale * reference_x ** slope,
                    linestyle=linestyle,
                    color="black",
                    label=fr"$h^{{{slope}}}$",
                )

            plt.xscale("log")
            plt.yscale("log")

            plt.xlabel("h / h0")
            plt.ylabel("Error / Error0")

            plt.title(
                f"Space-Time Convergence - "
                f"Test Case {test_case}, "
                f"Order {order}, "
                f"CFL={CFL}"
            )

            apply_unique_legend()

            plt.grid(
                True,
                which="both",
                linestyle="--",
                alpha=0.5,
            )

            safe_CFL = format_value_for_filename(CFL)

            plot_path = postprocessing_dir / (
                f"space_time_convergence_"
                f"test_{test_case}_"
                f"order_{order}_"
                f"CFL_{safe_CFL}.png"
            )

            plt.savefig(
                plot_path,
                dpi=150,
                bbox_inches="tight",
            )

            plt.close()

            print(f"Saved plot: {plot_path}")
            # print convergence table with per-row convergence rates
            # (computed in the order rows are printed, i.e. the first
            # printed row is "n.a." and each other row's rate is
            # relative to the row printed just above it)
            display_group = ordered_group.iloc[::-1].copy()
            display_group["L2_rate"] = compute_convergence_rates(display_group["h"], display_group["L2"])
            display_group["Energy_rate"] = compute_convergence_rates(display_group["h"], display_group["Energy"])

            print(f"\nSpace - time convergence table for test case {test_case}, order {order}, CFL {CFL}:")
            print(display_group[["run", "h", "L2", "L2_rate", "Energy", "Energy_rate"]])


        if not valid_plot:
            print(
                f"Not enough data points to plot "
                f"space-time convergence for test case "
                f"{test_case}, order {order}."
            )

    if not saved_any:
        print(
            f"Not enough data points to plot "
            f"space-time convergence for test case {test_case}."
        )
    
def order_convergence_analysis(test_case, df, postprocessing_dir):
    # group by refinement in space and time
    refinement_groups = df.groupby(["h", "time_step"])

    saved_any = False

    for (h, time_step), group in refinement_groups:
        # sort by order
        ordered_group = group.sort_values("order")

        if len(ordered_group) < 2:
            continue

        saved_any = True
        plt.figure()

        plt.plot(
            ordered_group["order"],
            ordered_group["L2"] / ordered_group["L2"].iloc[0],
            marker="o",
            label="L2 Error",
        )

        plt.plot(
            ordered_group["order"],
            ordered_group["Energy"] / ordered_group["Energy"].iloc[0],
            marker="s",
            label="Energy Error",
        )

        # Unit-slope reference on a semilogarithmic plot.
        reference_order = ordered_group["order"].to_numpy()
        reference_error_base10 = 10.0 ** (reference_order[0] - reference_order)
        plt.plot(
            reference_order,
            reference_error_base10,
            linestyle="--",
            color="black",
            label="10^-p",
        )

        reference_error_base_e = np.exp(reference_order[0] - reference_order)
        plt.plot(
            reference_order,
            reference_error_base_e,
            linestyle="-.",
            color="black",
            label="e^-p",
        )

        plt.yscale("log")
        plt.xlabel("Order")
        plt.ylabel("Error / Error0")
        plt.title(
            f"Order Convergence - Test Case {test_case}, h={h}, time_step={time_step}"
        )
        apply_unique_legend()
        plt.grid(True, which="both", linestyle="--", alpha=0.5)

        safe_h = format_value_for_filename(h)
        safe_time_step = format_value_for_filename(time_step)
        plot_path = postprocessing_dir / (
            f"order_convergence_test_{test_case}_h_{safe_h}_time_step_{safe_time_step}.png"
        )
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()

        print(f"Saved plot: {plot_path}")

        # Print the table from the lowest to the highest order.
        display_group = ordered_group.copy()
        display_group["L2_rate"] = compute_order_convergence_rates(
            display_group["order"], display_group["L2"]
        )
        display_group["Energy_rate"] = compute_order_convergence_rates(
            display_group["order"], display_group["Energy"]
        )

        print(
            f"\nOrder convergence table for test case {test_case}, "
            f"h {h}, time_step {time_step}:"
        )
        print(
            display_group[
                ["run", "order", "L2", "L2_rate", "Energy", "Energy_rate"]
            ]
        )

def main():
    # record the start time of the script
    start_time = datetime.now()

    # find current script directory
    script_dir = Path(__file__).resolve().parent

    # load the config file
    config_file = sys.argv[1] if len(sys.argv) > 1 else script_dir / "benchmark_wave_parameters.json"
    config = open_json_file(config_file)
    config["output_path"] = str(
        (script_dir / config["output_path"]).resolve()
    )

    # extend the paths in the config to be absolute paths
    config["base_json"] = str((script_dir / config["base_json"]).resolve())
    config["exe_path"] = str((script_dir / config["exe_path"]).resolve())

    # create a timestamp for the run and a directory to store all output
    
    timestamp = start_time.strftime("%Y%m%d_%H%M%S_UTC")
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

    end_time = datetime.now()
    print(f"\nTotal execution time: {end_time - start_time}")


if __name__ == "__main__":
    sys.exit(main())
