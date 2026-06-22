
 Author: Pedro Peixoto <ppeixoto@usp.br>

#!/bin/bash
# Run all assembly examples and report pass/fail.
# Usage: ./examples/run_all_examples.sh [build_dir]
# Default build_dir: /workspaces/vulpes/build

set -euo pipefail

BUILD="${1:-/workspaces/vulpes/build}"
EXAMPLES="$(cd "$(dirname "$0")" && pwd)/assembly"

GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

pass=0
fail=0
results=()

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
echo "=========================================="
echo ""

# --- Laplacian ---
echo "[Laplacian]"
run_example "Laplacian 2D  p2 tria 3lvls" \
    "$BUILD/01_assemble_lapl_dg_2d" 2 3 tria
run_example "Laplacian 3D  p2 tet  3lvls" \
    "$BUILD/02_assemble_lapl_dg_3d" 2 3 tet

# --- Heat ---
echo ""
echo "[Heat]"
run_example "Heat 2D  p2 tria 3lvls" \
    "$BUILD/04_heat_dg_2d" 2 3 tria
run_example "Heat 3D  p2 tet  (JSON)" \
    "$BUILD/14_heat_3d" "$EXAMPLES/heat/parameters_heat_3d.json"

# --- Fisher-Kolmogorov ---
echo ""
echo "[Fisher-Kolmogorov]"
run_example "FK 2D           p2 tria 3lvls" \
    "$BUILD/11_fisher_kolmogorov" 2 3 tria
run_example "Modified FK 2D  p2 tria 3lvls" \
    "$BUILD/12_modified_fisher_kolmogorov" 2 3 tria
run_example "Modified FK 3D  p2 tet  2lvls" \
    "$BUILD/13_modified_fisher_kolmogorov_3d" 2 2 tet

# --- Advection ---
echo ""
echo "[Advection]"
run_example "Advection scalar  (JSON)" \
    "$BUILD/advection_main" "$EXAMPLES/advection/scalar/advection_parameters.json"
run_example "Advection vector  (JSON)" \
    "$BUILD/adv_vec_main" "$EXAMPLES/advection/vector/adv_vec_parameters.json"

# --- Shallow Water ---
echo ""
echo "[Shallow Water]"
run_example "SWE  (JSON)" \
    "$BUILD/swe_main" "$EXAMPLES/shallow_water/swe_parameters.json"

# --- Elasticity ---
echo ""
echo "[Elasticity]"
run_example "Elasticity 2D  p2 nel=4" \
    "$BUILD/01_assemble_ela_dg_2d_global" 2 4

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
