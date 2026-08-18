"""


"""


import os
import json
import csv
from pathlib import Path


def core_count() -> int: # counts the number of logical (or physical if not possible) cores on the system
    
    try:
        physid_cores: dict[str, set[str]] = {}
        cur_phys = None
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("physical id"):
                    cur_phys = line.split(":")[1].strip()
                elif line.startswith("core id") and cur_phys is not None:
                    physid_cores.setdefault(cur_phys, set()).add(line.split(":")[1].strip())
        physical = sum(len(v) for v in physid_cores.values())
        if physical > 0:
            return physical
    except Exception:
        pass

    return  os.cpu_count() or 1

def load_json(path: Path) -> dict: # open a given json file
    with open(path) as f:
        return json.load(f)


def set_by_path(d: dict, section: str, key: str, value) -> None: # useless
    d[section][key] = value

class Run:
    def __init__(self, mesh_type: str, order: int, dt: float)


def build_run_json():




if __name__ == "__main__":
    print(core_count())