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

# Author: Pedro Peixoto <ppeixoto@usp.br>
#// Author: Pedro Peixoto <ppeixoto@usp.br>
# Usage:
#   ./examples/run_all_examples.sh [filter...]
#
# Arguments:
#   filter  One or more case-insensitive substrings to select example groups.
#           If omitted, all groups are run.
#
# Available groups: laplacian  heat  fisher  advection  swe  elasticity
#
# Examples:
#   ./examples/run_all_examples.sh                  # run all
#   ./examples/run_all_examples.sh lap              # only Laplacian
#   ./examples/run_all_examples.sh lap heat         # Laplacian + Heat
#   ./examples/run_all_examples.sh swe              # only SWE
#
# Author: Pedro Peixoto <ppeixoto@usp.br>

set -euo pipefail

BUILD="/workspaces/vulpes/build"
FILTERS=("$@")

EXAMPLES="$(cd "$(dirname "$0")" && pwd)/assembly"

GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

pass=0
fail=0
results=()

# Returns 0 if the group should be run given FILTERS, 1 otherwise.
should_run() {
    local group="${1,,}"
    [ "${#FILTERS[@]}" -eq 0 ] && return 0
    for f in "${FILTERS[@]}"; do
        [[ "$group" == *"${f,,}"* ]] && return 0
    done
    return 1
}

run_example() {
    local label="$1"
    shift
    printf "  %-50s" "$label ..."
    if "$@" >/tmp/vulpes_example_out.txt 2>&1; then
        printf "${GREEN}PASS${NC}\n"
        pass=$((pass + 1))
        results+=("PASS  $label")
    else
        printf "${RED}FAIL${NC}\n"
        fail=$((fail + 1))
        results+=("FAIL  $label")
        tail -10 /tmp/vulpes_example_out.txt | sed 's/^/        /'
    fi
}

echo ""
echo "=========================================="
echo "  Vulpes assembly examples"
echo "  Build: $BUILD"
if [ "${#FILTERS[@]}" -gt 0 ]; then
    echo "  Filter: ${FILTERS[*]}"
fi
echo "=========================================="
echo ""
echo -e "  \033[1;33mNOTE:\033[0m Examples use their default JSON parameter files."
echo "  To change parameters, edit the JSON files in examples/assembly/<name>/."
echo ""

# --- Laplacian ---
if should_run "laplacian"; then
    echo "[Laplacian]"
    run_example "Laplacian 2D  (JSON)" \
        "$BUILD/lap_dg_2d_main" "$EXAMPLES/laplacian/lap_2d_parameters.json"
    run_example "Laplacian 3D  (JSON)" \
        "$BUILD/lap_dg_3d_main" "$EXAMPLES/laplacian/lap_3d_parameters.json"
    run_example "Laplacian 3D MPI  4-rank (JSON)" \
        mpirun -n 4 "$BUILD/lap_dg_3d_mpi_main" "$EXAMPLES/laplacian/lap_3d_mpi_parameters.json"
fi

# --- Heat ---
if should_run "heat"; then
    echo ""
    echo "[Heat]"
    run_example "Heat 2D  (JSON)" \
        "$BUILD/heat_2d_main" "$EXAMPLES/heat/heat_2d_parameters.json"
    run_example "Heat 3D  (JSON)" \
        "$BUILD/heat_3d_main" "$EXAMPLES/heat/heat_3d_parameters.json"
fi

# --- Fisher-Kolmogorov ---
if should_run "fisher"; then
    echo ""
    echo "[Fisher-Kolmogorov]"
    run_example "FK 2D           p2 tria 3lvls" \
        "$BUILD/fisher_kolmogorov_main" 2 3 tria
    run_example "Modified FK 2D  p2 tria 3lvls" \
        "$BUILD/modified_fisher_kolmogorov_main" 2 3 tria
    run_example "Modified FK 3D  p2 tet  2lvls" \
        "$BUILD/modified_fisher_kolmogorov_3d_main" 1 3 tet
fi

# --- Advection ---
if should_run "advection"; then
    echo ""
    echo "[Advection]"
    run_example "Advection scalar  (JSON)" \
        "$BUILD/advection_main" "$EXAMPLES/advection/scalar/advection_parameters.json"
    run_example "Advection vector  (JSON)" \
        "$BUILD/adv_vec_main" "$EXAMPLES/advection/vector/adv_vec_parameters.json"
fi

# --- Shallow Water ---
if should_run "swe"; then
    echo ""
    echo "[Shallow Water]"
    run_example "SWE  (JSON)" \
        "$BUILD/swe_main" "$EXAMPLES/shallow_water/swe_parameters.json"
fi

# --- Elasticity ---
if should_run "elasticity"; then
    echo ""
    echo "[Elasticity]"
    run_example "Elasticity 2D  p2 nel=4" \
        "$BUILD/elasticity_2d_main" 2 4
    run_example "Elasticity 3D  p1" \
        "$BUILD/elasticity_3d_main" 1
    run_example "Elasticity tutorial  (JSON)" \
        "$BUILD/elasticity_tutorial_main" "$EXAMPLES/elasticity/elasticity_tutorial_parameters.json"
fi

# --- Summary ---
echo ""
echo "=========================================="
echo "  Results"
echo "=========================================="
for r in "${results[@]}"; do
    if [[ "$r" == PASS* ]]; then
        echo -e "  ${GREEN}${r}${NC}"
    else
        echo -e "  ${RED}${r}${NC}"
    fi
done
echo ""
echo "  Passed: $pass / $((pass + fail))"
echo ""

[ "$fail" -eq 0 ]
