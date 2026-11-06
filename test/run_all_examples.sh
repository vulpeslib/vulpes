#!/usr/bin/env bash

#// ----------------------------------------------------------------------
#//
#// Copyright (C) 2024 - 2026 by the Vulpes authors.
#// This file is part of Vulpes.
#//
#// Vulpes is free software; you can redistribute it and/or modify
#// it under the terms of the GNU General Public License as published by
#// the Free Software Foundation, either version 3 of the License, or
#// (at your option) any later version.
#//
#// Vulpes is distributed in the hope that it will be useful,
#// but WITHOUT ANY WARRANTY; without even the implied warranty of
#// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
#// General Public License for more details.
#//
#// You should have received a copy of the GNU General Public License
#// along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
#//
#// ----------------------------------------------------------------------

#// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
#// Author: Pedro Peixoto <ppeixoto@usp.br>

# Usage:
#   ./test/run_all_examples.sh [filter...]
#
# Arguments:
#   filter  One or more case-insensitive substrings to select example groups.
#           If omitted, all groups are run.
#
# Available groups:
#   Assembly:  laplacian  heat  wave  fisher  advection  swe  elasticity
#   Mesh:      mesh  generation  manipulation  periodic  agglomeration
#              (use 'mesh' to run all mesh groups at once)
#
# Examples:
#   ./test/run_all_examples.sh                  # run all
#   ./test/run_all_examples.sh lap              # only Laplacian
#   ./test/run_all_examples.sh lap heat         # Laplacian + Heat
#   ./test/run_all_examples.sh swe              # only SWE
#   ./test/run_all_examples.sh mesh             # all mesh examples
#   ./test/run_all_examples.sh agg              # only agglomeration

set -euo pipefail

FILTERS=("$@")

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
BUILD="$REPO_ROOT/build"
EXAMPLES_DIR="$REPO_ROOT/examples"
ASSEMBLY="$EXAMPLES_DIR/assembly"
MESH="$EXAMPLES_DIR/mesh"

GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

pass=0
fail=0
results=()

declare -A g_pass
declare -A g_fail
group_order=()
current_group=""

# Returns 0 if the group should be run given FILTERS, 1 otherwise.
should_run() {
    local group="${1,,}"
    [ "${#FILTERS[@]}" -eq 0 ] && return 0
    for f in "${FILTERS[@]}"; do
        [[ "$group" == *"${f,,}"* ]] && return 0
    done
    return 1
}

begin_group() {
    current_group="$1"
    group_order+=("$current_group")
    g_pass["$current_group"]=0
    g_fail["$current_group"]=0
}

run_example() {
    local label="$1"
    shift
    printf "  %-50s" "$label ..."
    TMP_DIR=$(mktemp -d -t "$(id -un)_XXXXXX")
    if (cd "$BUILD" && "$@") >"$TMP_DIR/vulpes_example_out.txt" 2>&1; then
        printf "${GREEN}PASS${NC}\n"
        pass=$((pass + 1))
        g_pass["$current_group"]=$((${g_pass["$current_group"]:-0} + 1))
        results+=("PASS  [$current_group]  $label")
    else
        printf "${RED}FAIL${NC}\n"
        fail=$((fail + 1))
        g_fail["$current_group"]=$((${g_fail["$current_group"]:-0} + 1))
        results+=("FAIL  [$current_group]  $label")
        tail -10 "$TMP_DIR/vulpes_example_out.txt" | sed 's/^/        /'
    fi
}

# Same as run_example, but also fails on nan/inf anywhere in the output.
# run_example only checks the exit code, which misses a silently-wrong
# (non-crashing) result -- e.g. a decomposition-dependent MPI bug that
# corrupts a value without crashing the process.
run_example_check_finite() {
    local label="$1"
    shift
    printf "  %-50s" "$label ..."
    local ok=1
    TMP_DIR=$(mktemp -d -t "$(id -un)_XXXXXX")
    if ! (cd "$BUILD" && "$@") >"$TMP_DIR/vulpes_example_out.txt" 2>&1; then
        ok=0
    elif grep -qiE '\bnan\b|\binf\b' "$TMP_DIR/vulpes_example_out.txt"; then
        ok=0
    fi
    if [ "$ok" -eq 1 ]; then
        printf "${GREEN}PASS${NC}\n"
        pass=$((pass + 1))
        g_pass["$current_group"]=$((${g_pass["$current_group"]:-0} + 1))
        results+=("PASS  [$current_group]  $label")
    else
        printf "${RED}FAIL${NC}\n"
        fail=$((fail + 1))
        g_fail["$current_group"]=$((${g_fail["$current_group"]:-0} + 1))
        results+=("FAIL  [$current_group]  $label")
        tail -10 "$TMP_DIR/vulpes_example_out.txt" | sed 's/^/        /'
    fi
}

# Finest-level L2 errors (h,u,v) from a swe_main convergence CSV's last row,
# as "L2_h,L2_u,L2_v" (columns 2,4,6). Empty string if the file is missing.
swe_l2_from_csv() {
    local csv="$1"
    [ -f "$csv" ] || return
    tail -1 "$csv" | awk -F, '{print $2","$4","$6}'
}

# Compares two "L2_h,L2_u,L2_v" triples within a relative tolerance. The CSV
# is written with ~6 significant digits (default ostream precision), so 1e-4
# is well above formatting noise while still catching a real MPI-only bug.
check_l2_match() {
    local label="$1" reference="$2" candidate="$3"
    printf "  %-50s" "$label ..."
    local ok=1
    if [ -z "$reference" ] || [ -z "$candidate" ]; then
        ok=0
    elif ! awk -v a="$reference" -v b="$candidate" -v tol=1e-4 'BEGIN {
            n = split(a, aa, ","); split(b, bb, ",");
            for (i = 1; i <= n; i++) {
                d = aa[i] - bb[i]; if (d < 0) d = -d;
                ref = aa[i] < 0 ? -aa[i] : aa[i];
                if (ref < 1e-300) ref = 1e-300;
                if (d > tol * ref) exit 1;
            }
            exit 0
        }'; then
        ok=0
    fi
    if [ "$ok" -eq 1 ]; then
        printf "${GREEN}PASS${NC}\n"
        pass=$((pass + 1))
        g_pass["$current_group"]=$((${g_pass["$current_group"]:-0} + 1))
        results+=("PASS  [$current_group]  $label")
    else
        printf "${RED}FAIL${NC}\n"
        fail=$((fail + 1))
        g_fail["$current_group"]=$((${g_fail["$current_group"]:-0} + 1))
        results+=("FAIL  [$current_group]  $label")
        echo "        serial: $reference   mpi: $candidate" | sed 's/^/    /'
    fi
}

echo ""
echo "=========================================="
echo "  Vulpes examples"
echo "  Build: $BUILD"
if [ "${#FILTERS[@]}" -gt 0 ]; then
    echo "  Filter: ${FILTERS[*]}"
fi
echo "=========================================="
echo ""
echo -e "  \033[1;33mNOTE:\033[0m Assembly examples are passed their repository JSON parameter files."
echo "  MPI Laplacian configurations are under examples/assembly/laplacian/MPI/."
echo ""

# --- Laplacian ---
if should_run "laplacian"; then
    begin_group "Laplacian"
    echo "[Laplacian]"
    run_example "Laplacian 2D  (JSON)" \
        "$BUILD/lap_dg_2d_main" "$ASSEMBLY/laplacian/lap_2d_parameters.json"
    run_example "Laplacian 3D  (JSON)" \
        "$BUILD/lap_dg_3d_main" "$ASSEMBLY/laplacian/lap_3d_parameters.json"
    run_example "Laplacian 2D MPI  4-rank (JSON)" \
        mpirun --oversubscribe -n 4 "$BUILD/lap_dg_2d_mpi_main" \
        "$ASSEMBLY/laplacian/MPI/lap_2d_mpi_parameters.json"
    run_example "Laplacian 3D MPI  4-rank (JSON)" \
        mpirun --oversubscribe -n 4 "$BUILD/lap_dg_3d_mpi_main" \
        "$ASSEMBLY/laplacian/MPI/lap_3d_mpi_parameters.json"
fi

# --- Heat ---
if should_run "heat"; then
    begin_group "Heat"
    echo ""
    echo "[Heat]"
    run_example "Heat 2D  (JSON)" \
        "$BUILD/heat_2d_main" "$ASSEMBLY/heat/heat_2d_parameters.json"
    run_example "Heat 3D  (JSON)" \
        "$BUILD/heat_3d_main" "$ASSEMBLY/heat/heat_3d_parameters.json"
fi

# --- Wave ---
if should_run "wave"; then
    begin_group "Wave"
    echo ""
    echo "[Wave]"
    run_example "Wave 2D  (JSON)" \
        "$BUILD/wave_2d_main" "$ASSEMBLY/wave/wave_2d_parameters.json"
    run_example "Wave 2D Lake Como, 10 s" \
        "$BUILD/wave_2d_main" "$ASSEMBLY/wave/wave_lake_como_parameters.json" \
        25 2 3 default output/wave 1.0 10.0
fi

# --- Fisher-Kolmogorov ---
if should_run "fisher"; then
    begin_group "Fisher-Kolmogorov"
    echo ""
    echo "[Fisher-Kolmogorov]"
    run_example "FK convergence  (JSON)" \
        mpirun --oversubscribe -n 4 "$BUILD/fk_main_convergence" \
        "$ASSEMBLY/fisher-kolmogorov/fk_main_convergence_parameters.json"
    run_example "FK single run  (JSON)" \
        mpirun --oversubscribe -n 4 "$BUILD/fk_main" \
        "$ASSEMBLY/fisher-kolmogorov/fk_main_parameters.json"
fi

# --- Advection ---
if should_run "advection"; then
    begin_group "Advection"
    echo ""
    echo "[Advection]"
    run_example "Advection scalar  (JSON)" \
        "$BUILD/advection_main" "$ASSEMBLY/advection/scalar/advection_parameters.json"
    run_example "Advection vector  (JSON)" \
        "$BUILD/adv_vec_main" "$ASSEMBLY/advection/vector/adv_vec_parameters.json"
fi

# --- Shallow Water ---
if should_run "swe"; then
    begin_group "Shallow Water"
    echo ""
    echo "[Shallow Water]"
    run_example "SWE  (JSON)" \
        "$BUILD/swe_main" "$ASSEMBLY/shallow_water/swe_parameters.json"
    # Snapshot the serial run's finest-level L2 errors before the MPI run
    # below overwrites the same convergence CSV (same parameter file -> same
    # output filename).
    swe_conv_csv="$(ls -t "$BUILD"/output/swe/*_convergence.csv 2>/dev/null | head -1 || true)"
    swe_serial_l2="$(swe_l2_from_csv "$swe_conv_csv" || true)"
    run_example_check_finite "SWE MPI  4-rank (JSON)" \
        mpirun --oversubscribe -n 4 "$BUILD/swe_main" \
        "$ASSEMBLY/shallow_water/swe_parameters.json"
    check_l2_match "SWE MPI matches serial L2" \
        "$swe_serial_l2" "$(swe_l2_from_csv "$swe_conv_csv")"
fi

# --- Elasticity ---
if should_run "elasticity"; then
    begin_group "Elasticity"
    echo ""
    echo "[Elasticity]"
    run_example "Elasticity 2D  p2 nel=4" \
        "$BUILD/elasticity_2d_main" 2 4
    run_example "Elasticity 3D  p1" \
        "$BUILD/elasticity_3d_main" 1
    run_example "Elasticity tutorial  (JSON)" \
        "$BUILD/elasticity_tutorial_main" "$ASSEMBLY/elasticity/elasticity_tutorial_parameters.json"
fi

# --- Mesh: Generation ---
if should_run "mesh_generation"; then
    begin_group "Mesh: Generation"
    echo ""
    echo "[Mesh: Generation]"
    run_example "Mesher 2D" \
        "$BUILD/01_mesher_2d"
    run_example "Mesher 2D reflect" \
        "$BUILD/01_mesher_2d_reflect"
    run_example "Mesher 2D polygon" \
        "$BUILD/03_mesher_2d_polygon"
    run_example "Mesher 3D" \
        "$BUILD/02_mesher_3d"
fi

# --- Mesh: Manipulation ---
if should_run "mesh_manipulation"; then
    begin_group "Mesh: Manipulation"
    echo ""
    echo "[Mesh: Manipulation]"
    run_example "Intersect cartesian" \
        "$BUILD/01_intersect_cartesian"
    run_example "Intersect cartesian segregated" \
        "$BUILD/02_intersect_cartesian_segregated"
fi

# --- Mesh: Periodic ---
if should_run "mesh_periodic"; then
    begin_group "Mesh: Periodic"
    echo ""
    echo "[Mesh: Periodic]"
    run_example "Periodic read VTU" \
        "$BUILD/mesh_periodic_read_vtu"
    run_example "Periodic rectangle" \
        "$BUILD/mesh_periodic_rectangle"
fi

# --- Mesh: Agglomeration ---
if should_run "mesh_agglomeration"; then
    begin_group "Mesh: Agglomeration"
    echo ""
    echo "[Mesh: Agglomeration]"
    run_example "KMeans agg  100 cells  target=10" \
        "$BUILD/01_agg_kmeans" 100 10
    run_example "Parmetis agg  100 cells  target=10" \
        "$BUILD/02_agg_parmetis" 100 10
    run_example "GNN agg  100 cells  target=10" \
        "$BUILD/03_agg_gnn" 100 10
    run_example "Segregated agg  (BrainPatch)" \
        "$BUILD/04_agg_segregated"
    run_example "Segregated agg multfact  (Emilia7)" \
        "$BUILD/05_agg_segregated_multfact"
    run_example "Agg metrics  (BrainCoronalNoHoles)" \
        "$BUILD/06_agg_metrics"
fi

# --- Summary ---
echo ""
echo "=========================================="
echo "  Results"
echo "=========================================="
echo ""
for g in "${group_order[@]}"; do
    p=${g_pass[$g]:-0}
    f=${g_fail[$g]:-0}
    total=$((p + f))
    if [ "$f" -eq 0 ]; then
        printf "  ${GREEN}%-30s %d/%d passed${NC}\n" "[$g]" "$p" "$total"
    else
        printf "  ${RED}%-30s %d/%d passed${NC}\n" "[$g]" "$p" "$total"
    fi
done
echo ""
if [ "$fail" -gt 0 ]; then
    echo "  Failed:"
    for r in "${results[@]}"; do
        if [[ "$r" == FAIL* ]]; then
            echo -e "  ${RED}  ${r}${NC}"
        fi
    done
    echo ""
fi
echo "  Total: $pass / $((pass + fail)) passed"
echo "Temporary directory: $TMP_DIR"
echo ""

[ "$fail" -eq 0 ]
