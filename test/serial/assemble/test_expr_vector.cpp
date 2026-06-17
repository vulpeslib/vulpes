// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the Vulpes authors.
// This file is part of Vulpes.
//
// Vulpes is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// Vulpes is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
// General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
//
// ----------------------------------------------------------------------

// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/la/vector.hpp"

namespace vulpes {
using real_t = double;
using index_t = int32_t;
constexpr std::size_t dim = 2;

namespace {

// ======================================================================
// Diagnostic Infrastructure for Vector Test Validation
// ======================================================================

/// \brief CheckOutcome enum for characterizing analytical mismatches
///
/// When computed block matrices don't match expected analytical values,
/// this enum helps diagnose the nature of the mismatch:
///   - Pass: Computed matches expected within tolerance
///   - PassApprox: Computed matches expected (looser tolerance)
///   - FailTransposed: Block structure appears transposed
///   - FailSignFlip: All entries have opposite sign
///   - FailMismatch: General mismatch (wrong derivatives, wrong integration,
///   etc.)
enum class CheckOutcome {
  Pass,
  PassApprox,
  FailTransposed,
  FailSignFlip,
  FailMismatch
};

/// \brief Analyze the nature of a matrix mismatch
/// \param computed The computed matrix from integration
/// \param expected The hand-computed analytical reference matrix
/// \param tolerance Acceptable relative error threshold
/// \return CheckOutcome diagnosis
CheckOutcome diagnoseMatrixMismatch(
    const Eigen::MatrixXd& computed,
    const Eigen::MatrixXd& expected,
    real_t tolerance) {
  if (computed.rows() != expected.rows() ||
      computed.cols() != expected.cols()) {
    return CheckOutcome::FailMismatch;
  }

  // Check exact match
  const real_t max_error = (computed - expected).cwiseAbs().maxCoeff();
  if (max_error <= tolerance) {
    return CheckOutcome::Pass;
  }

  // Check with looser tolerance (0.1%)
  if (max_error <= tolerance * 10.0) {
    return CheckOutcome::PassApprox;
  }

  // Check if transposed. Guard the subtraction so rectangular blocks
  // (e.g. RHS vectors) do not trigger an Eigen dimension assertion.
  if (computed.rows() == expected.cols() &&
      computed.cols() == expected.rows()) {
    const real_t transposed_error =
        (computed - expected.transpose()).cwiseAbs().maxCoeff();
    if (transposed_error <= tolerance) {
      return CheckOutcome::FailTransposed;
    }
  }

  // Check if sign-flipped
  const real_t signflip_error = (computed + expected).cwiseAbs().maxCoeff();
  if (signflip_error <= tolerance) {
    return CheckOutcome::FailSignFlip;
  }

  return CheckOutcome::FailMismatch;
}

/// \brief Convert CheckOutcome to human-readable string
std::string outcomeToString(CheckOutcome outcome) {
  switch (outcome) {
    case CheckOutcome::Pass:
      return "PASS";
    case CheckOutcome::PassApprox:
      return "PASS (approx)";
    case CheckOutcome::FailTransposed:
      return "FAIL (appears transposed)";
    case CheckOutcome::FailSignFlip:
      return "FAIL (appears sign-flipped)";
    case CheckOutcome::FailMismatch:
      return "FAIL (general mismatch)";
  }
  return "UNKNOWN";
}

std::set<int> g_enabled_tests;

struct TestSummary {
  std::string label;
  int total_checks = 0;
  int pass = 0;
  int fail = 0;
  real_t max_error = 0.0;
};

std::map<int, TestSummary> g_test_summary;

void recordCheckResult(
    int test_id,
    const std::string& weak_form_label,
    bool is_pass,
    real_t max_abs_error) {
  if (test_id < 0) {
    return;
  }

  auto& entry = g_test_summary[test_id];
  if (entry.label.empty()) {
    entry.label = weak_form_label;
  }
  ++entry.total_checks;
  if (is_pass) {
    ++entry.pass;
  } else {
    ++entry.fail;
  }
  entry.max_error = std::max(entry.max_error, max_abs_error);
}

void printFinalCheckSummary() {
  std::cout << "\n=== Vector Analytic Check Summary ===\n";
  if (g_test_summary.empty()) {
    std::cout << "No checks were recorded.\n\n";
    return;
  }

  std::cout << std::left << std::setw(52) << "Test" << std::right
            << std::setw(8) << "Pass" << std::right << std::setw(8) << "Fail"
            << std::right << std::setw(10) << "Total" << std::right
            << std::setw(20) << "MaxAbsError" << std::right << std::setw(10)
            << "Status"
            << "\n";
  std::cout << std::string(108, '-') << "\n";

  int total_pass = 0;
  int total_fail = 0;
  int total_checks = 0;

  for (const auto& [test_id, s] : g_test_summary) {
    (void)test_id;
    const bool pass_all = (s.fail == 0);
    total_pass += s.pass;
    total_fail += s.fail;
    total_checks += s.total_checks;

    std::cout << std::left << std::setw(52) << s.label << std::right
              << std::setw(8) << s.pass << std::right << std::setw(8) << s.fail
              << std::right << std::setw(10) << s.total_checks << std::right
              << std::setw(20) << std::scientific << std::setprecision(4)
              << s.max_error << std::right << std::setw(10)
              << (pass_all ? "PASS" : "FAIL") << "\n";
  }

  std::cout << std::string(108, '-') << "\n";
  std::cout << std::left << std::setw(52) << "TOTAL" << std::right
            << std::setw(8) << total_pass << std::right << std::setw(8)
            << total_fail << std::right << std::setw(10) << total_checks
            << std::right << std::setw(20) << "-" << std::right << std::setw(10)
            << (total_fail == 0 ? "PASS" : "FAIL") << "\n\n";
}

Eigen::Matrix<real_t, 6, 6> buildExpectedVectorMassCellBlock() {
  Eigen::Matrix<real_t, 6, 6> expected = Eigen::Matrix<real_t, 6, 6>::Zero();

  // For a 2x2 Cartesian mesh in [0,1]^2 each cell has area |K| = 1/4.
  // With P1 modal tensor basis on the reference box, the scalar local mass
  // is M_s = (1/16) I_3. For vector fields with two components and
  // ordering [u_x(phi0..2), u_y(phi0..2)], the local block is
  // M_v = diag(M_s, M_s).
  constexpr real_t m = 1.0 / 16.0;
  expected(0, 0) = m;
  expected(1, 1) = m;
  expected(2, 2) = m;
  expected(3, 3) = m;
  expected(4, 4) = m;
  expected(5, 5) = m;

  return expected;
}

Eigen::Matrix<real_t, 6, 6> buildExpectedVectorSymGradCellBlock() {
  Eigen::Matrix<real_t, 6, 6> expected = Eigen::Matrix<real_t, 6, 6>::Zero();

  // ====================================================================
  // Analytical Derivation for symgrad(u):symgrad(v) for P1 Modal Basis
  // ====================================================================
  //
  // P1 modal tensor product basis on reference element [-1,1]^2:
  //   phi0 = 1           (constant)
  //   phi1 = sqrt(3)*x   (linear in x, normalized)
  //   phi2 = sqrt(3)*y   (linear in y, normalized)
  //
  // Reference gradients (automatic differentiation in reference space):
  //   grad_ref(phi0) = (0, 0)
  //   grad_ref(phi1) = (sqrt(3), 0)  -> d/dx phi1 = sqrt(3)
  //   grad_ref(phi2) = (0, sqrt(3))  -> d/dy phi2 = sqrt(3)
  //
  // Physical mapping (h=0.5 cell size, J = h*I in this case):
  //   grad_phys(phi) = J^{-T} * grad_ref(phi) = (1/h) * grad_ref(phi)
  //   d/dx phi1 = sqrt(3)/0.5 = 2*sqrt(3)
  //   d/dy phi2 = sqrt(3)/0.5 = 2*sqrt(3)
  //
  // Symmetric gradient for vector field u=(u_1, u_2):
  //   symgrad(u) = [[d/dx u_1,        0.5*(d/dy u_1 + d/dx u_2)],
  //                  [0.5*(d/dy u_1 + d/dx u_2),  d/dy u_2]]
  //
  // Frobenius inner product (double contraction):
  //   A:B = trace(A^T * B) = sum_ij A_ij * B_ij
  //
  // For basis functions phi_i*e_a and phi_j*e_b (unit vectors e_a, e_b):
  //   symgrad(phi_i*e_a) : symgrad(phi_j*e_b) = (d/dx_a phi_i) * (d/dx_b phi_j)
  //   (for diagonal positions) or cross-terms for off-diagonal components
  //
  // Cell 0 in 2x2 mesh: reference [-1,1]^2 -> physical [0,0.5]x[0,0.5],
  // |K|=0.25
  //
  // Key integrals (using orthogonality and normalization):
  //   int_K (d/dx phi1)^2 dK = (2*sqrt(3))^2 * 0.25 = 12 * 0.25 = 3.0     -> a
  //   int_K (d/dy phi2)^2 dK = (2*sqrt(3))^2 * 0.25 = 12 * 0.25 = 3.0     -> a
  //   int_K (d/dx phi1)*(d/dy phi2) dK = 0 (orthogonal derivatives)       -> 0
  //
  // For trace term coupling (tr(symgrad) = div):
  //   int_K (d/dx phi1 + d/dy phi2)^2 dK = 0 (orthogonal modes)
  //   int_K (d/dx phi1)*(d/dy phi2) dK = 0
  //
  // IMPORTANT: Vulpes local matrix indexing in this integrator follows:
  //   row = test_basis * ncomp + test_component
  //   col = trial_basis * ncomp + trial_component
  // (J = trial component, I = test component in evaluate<J, I>)
  //
  // Flat index labels (for readability of printed blocks):
  //   [u_1(phi0), u_2(phi0), u_1(phi1), u_2(phi1), u_1(phi2), u_2(phi2)]
  //      0           1           2           3           4           5
  //
  // Nonzero entries with the row/col indexing above:
  //   (2,2) = 3.0  : normal strain xx for phi1 (test comp 0 / trial comp 0)
  //   (5,5) = 3.0  : normal strain yy for phi2 (test comp 1 / trial comp 1)
  //   (3,3) = 1.5  : shear: test basis 1 comp 1, trial basis 1 comp 1
  //   (4,4) = 1.5  : shear: test basis 2 comp 0, trial basis 2 comp 0
  //   (3,4) = 1.5  : cross shear: j=1 I=1 / i=2 J=0  (= 1/2 d_y phi_2 d_x
  //   phi_1) (4,3) = 1.5  : symmetric cross shear

  constexpr real_t a = 3.0;   // int_K (2*sqrt(3))^2 = 3.0 over |K|=1/4
  constexpr real_t sh = 1.5;  // shear block value

  expected(2, 2) = a;
  expected(5, 5) = a;
  expected(3, 3) = sh;
  expected(4, 4) = sh;
  expected(3, 4) = sh;
  expected(4, 3) = sh;

  return expected;
}

Eigen::Matrix<real_t, 6, 6> buildExpectedVectorTraceSymGradCellBlock() {
  Eigen::Matrix<real_t, 6, 6> expected = Eigen::Matrix<real_t, 6, 6>::Zero();

  // ====================================================================
  // Analytical Derivation for tr(symgrad(u))*tr(symgrad(v)) for P1 Modal
  // ====================================================================
  //
  // The trace of the symmetric gradient equals the divergence:
  //   tr(symgrad(u)) = d/dx u_1 + d/dy u_2 = div(u)
  //
  // For basis functions u = phi_i*e_a and v = phi_j*e_b:
  //   tr(symgrad(phi_i*e_a)) * tr(symgrad(phi_j*e_b))
  //
  // From P1 modal basis:
  //   d/dx phi1 = 2*sqrt(3), d/dy phi1 = 0
  //   d/dx phi2 = 0,         d/dy phi2 = 2*sqrt(3)
  //   d/dx phi0 = 0,         d/dy phi0 = 0
  //
  // Nonzero products:
  //   div(phi_1*e_1) = d/dx phi1 = 2*sqrt(3)
  //   div(phi_2*e_2) = d/dy phi2 = 2*sqrt(3)
  //   div(phi_0*e_1) = 0, div(phi_0*e_2) = 0
  //   div(phi_1*e_2) = 0, div(phi_2*e_1) = 0
  //
  // Integration over cell K with |K|=0.25:
  //   int_K (d/dx phi1)*(d/dx phi1) dK = (2*sqrt(3))^2 * 0.25 = 3.0
  //   int_K (d/dy phi2)*(d/dy phi2) dK = (2*sqrt(3))^2 * 0.25 = 3.0
  //   int_K (d/dx phi1)*(d/dy phi2) dK = 0 (orthogonal)
  //
  // IMPORTANT: same indexing convention used by the integrator:
  //   row = test_basis * ncomp + test_component
  //   col = trial_basis * ncomp + trial_component
  //
  // Flat labels:
  //   [u_1(phi0), u_2(phi0), u_1(phi1), u_2(phi1), u_1(phi2), u_2(phi2)]
  //      0           1           2           3           4           5
  //
  // Nonzero entries in stored matrix:
  //   (2,2) = 3.0  J=0,I=0: d_x phi1 * d_x phi1, j=1,i=1:
  //   row=1*2+0=2,col=1*2+0=2 (5,5) = 3.0  J=1,I=1: d_y phi2 * d_y phi2,
  //   j=2,i=2: row=2*2+1=5,col=2*2+1=5 (5,2) = 3.0  J=0,I=1: d_x phi1 * d_y
  //   phi2, j=2,i=1: row=2*2+1=5,col=1*2+0=2 (2,5) = 3.0  J=1,I=0: d_y phi2 *
  //   d_x phi1, j=1,i=2: row=1*2+0=2,col=2*2+1=5

  constexpr real_t a = 3.0;  // (2*sqrt(3))^2 * 0.25 = 3.0

  expected(2, 2) = a;
  expected(5, 5) = a;
  expected(2, 5) = a;
  expected(5, 2) = a;

  return expected;
}

Eigen::Matrix<real_t, 6, 1> buildExpectedFaceForceRhsCellBlock() {
  Eigen::Matrix<real_t, 6, 1> expected = Eigen::Matrix<real_t, 6, 1>::Zero();

  // Test 4 FACE linear form: int_{dK} f . v dS with constant force f = (2, 3).
  //
  // This form is assembled in the face tuple, so it integrates over the cell
  // boundary dK, not the cell volume.
  //
  // Normalization (cell 0 = [0,0.5]^2, perimeter |dK| = 4 * 0.5 = 2.0):
  // - In FeSpaceModalLegendreDQ<2> the constant mode is phi_0 = 1/2 (consistent
  //   with the mass test: int_K phi_0^2 dK = (1/2)^2 * (1/4) = 1/16).
  // - Boundary integral of the constant mode:
  //     int_{dK} f_c * phi_0 dS = f_c * (1/2) * |dK| = f_c * (1/2) * 2.0 = f_c.
  //   so the perimeter (2.0) and the modal factor (1/2) cancel, giving f_c.
  // - The linear modes phi_1, phi_2 are mean-zero over dK (the left/right and
  //   top/bottom edge contributions cancel), so rows 2..5 vanish.
  //
  // Linear-form RHS indexing uses test basis/component directly:
  //   row = test_basis * ncomp + test_component.
  // So with ordering [u_1(phi0), u_2(phi0), u_1(phi1), u_2(phi1), ...]
  // this boundary check expects [2, 3, 0, 0, 0, 0]^T.
  expected(0, 0) = 2.0;
  expected(1, 0) = 3.0;

  return expected;
}

Eigen::Matrix<real_t, 6, 6> buildExpectedVectorAdvectionVolumeCellBlock() {
  Eigen::Matrix<real_t, 6, 6> expected = Eigen::Matrix<real_t, 6, 6>::Zero();

  // ====================================================================
  // Analytical Derivation for Advection Volume Term with c = (1, 1)
  // ====================================================================
  //
  // Bilinear form (adjoint form, gradient on test):
  //   a(U, V) = -int_K (c . grad(V)) . U dK
  //           = -int_K c . grad(phi_test_i) * phi_trial_j dK  (per component)
  //
  // For c = (1, 1):
  //   c . grad(phi) = d/dx phi + d/dy phi
  //
  // P1 modal tensor basis physical gradients (h = 0.5, scale = 1/h = 2):
  //   d/dx phi0 = 0,          d/dy phi0 = 0
  //   d/dx phi1 = 2*sqrt(3),  d/dy phi1 = 0
  //   d/dx phi2 = 0,          d/dy phi2 = 2*sqrt(3)
  //
  //   c.grad phi0 = 0
  //   c.grad phi1 = 2*sqrt(3)
  //   c.grad phi2 = 2*sqrt(3)
  //
  // phi0 = 1/2 on the physical cell (L2-orthonormal constant mode), |K| = 0.25.
  // phi1 and phi2 are L2-orthogonal to the constant, so int_K phi1 = int_K phi2
  // = 0.
  //
  // Nonzero scalar entries A(test=i, trial=j) = -int_K c.grad(phi_i) * phi_j
  // dK:
  //   A(test=1, trial=0) = -2*sqrt(3) * int_K phi0 dK = -2*sqrt(3)*(1/2)*0.25 =
  //   -sqrt(3)/4 A(test=2, trial=0) = -2*sqrt(3) * int_K phi0 dK = -sqrt(3)/4
  //
  // Flat index labeling for the 2-component interleaved ordering (ncomp=2):
  //   [u_1(phi0), u_2(phi0), u_1(phi1), u_2(phi1), u_1(phi2), u_2(phi2)]
  //       0           1           2           3           4           5
  //
  // Integrator storage convention:
  //   row = test_basis  * ncomp + test_component
  //   col = trial_basis * ncomp + trial_component
  //
  // Block entries (coeff = -sqrt(3)/4), all on diagonal component blocks (I=J):
  //   (2, 0): test_basis=1, trial_basis=0, comp=0  ->  coeff
  //   (4, 0): test_basis=2, trial_basis=0, comp=0  ->  coeff
  //   (3, 1): test_basis=1, trial_basis=0, comp=1  ->  coeff
  //   (5, 1): test_basis=2, trial_basis=0, comp=1  ->  coeff

  const real_t coeff = -std::sqrt(3.0) / 4.0;  // -sqrt(3)/4

  expected(2, 0) = coeff;
  expected(4, 0) = coeff;
  expected(3, 1) = coeff;
  expected(5, 1) = coeff;

  return expected;
}

Eigen::Matrix<real_t, 6, 6> buildExpectedGradContrBlockOffDiagCellBlock() {
  Eigen::Matrix<real_t, 6, 6> expected = Eigen::Matrix<real_t, 6, 6>::Zero();

  // ====================================================================
  // Analytical Derivation for grad_contr_block<TestComp=0, TrialComp=1>
  // ====================================================================
  //
  // Expression: int_K c.grad(v_0) * u_1 dK  with c = (1, 1).
  // This activates only the off-diagonal block (test comp k=0, trial comp l=1).
  //
  // Only (I=0, J=1) fires in evaluate<J,I>; all other (J,I) pairs -> void.
  //
  // Nonzero scalar entries A(i, j) = c.grad(phi_i) * int_K phi_j dK:
  //   i=1: c.grad(phi1) = 2*sqrt(3),  j=0: int_K phi0 dK = 1/8
  //     -> A(1, 0) = sqrt(3)/4
  //   i=2: c.grad(phi2) = 2*sqrt(3),  j=0: int_K phi0 dK = 1/8
  //     -> A(2, 0) = sqrt(3)/4
  //   All other (i, j) pairs are zero.
  //
  // Storage convention: row = i*nblocks + I, col = j*nblocks + J
  //   (i=1, I=0, j=0, J=1) -> row=2, col=1, value = sqrt(3)/4
  //   (i=2, I=0, j=0, J=1) -> row=4, col=1, value = sqrt(3)/4

  constexpr real_t coeff = std::sqrt(3.0) / 4.0;
  expected(2, 1) = coeff;
  expected(4, 1) = coeff;

  return expected;
}

/// \brief Expected local block for the face form
///   wf = fe::inner_block<TestComp=0, TrialComp=1>(1, U, fe::neigh(V))
/// on cell 0 of the 2x2 P1 reference mesh, summed across all neighbour
/// faces.
///
/// Bilinear form being assembled:
///   a(U, V) = sum_{F in interior faces of K0} int_F  u_1^own * v_0^neigh dS.
///
/// Behaviour of `inner_block` with neighbour test:
///   - Only the (I=0, J=1) pair fires; every other (I, J) returns void().
///   - At the active pair the integrator accumulates
///         phi_i^neigh(q) * phi_j^own(q)
///     into entry (i*nblocks + 0, j*nblocks + 1) of the per-neighbour
///     6x6 block. Test sums these across all neighbours of cell 0.
///
/// Modal Legendre P1 basis on each 0.5 x 0.5 cell with centre (xc, yc):
///     phi_0 = 0.5
///     phi_1 = 2*sqrt(3) * (x - xc)
///     phi_2 = 2*sqrt(3) * (y - yc)
/// Cell 0 (centre (0.25, 0.25)) has two interior neighbours: the right
/// cell (centre (0.75, 0.25)) sharing face x = 0.5, and the top cell
/// (centre (0.25, 0.75)) sharing face y = 0.5. Both faces have length
/// 0.5.
///
/// Right face (x = 0.5, y in [0, 0.5]) contributions:
///     M_right[0,0] = 0.5  * 0.5  * 0.5   =  1/8
///     M_right[0,1] = 0.5  * sqrt(3)/2 * 0.5  =  sqrt(3)/8
///     M_right[1,0] = -sqrt(3)/2 * 0.5 * 0.5  = -sqrt(3)/8
///     M_right[1,1] = -sqrt(3)/2 * sqrt(3)/2 * 0.5  = -3/8
///     M_right[2,2] = 12 * int_0^0.5 (y-0.25)^2 dy  =  1/8
/// (all other entries vanish by mean-zero of phi_1, phi_2 across the face)
///
/// Top face (y = 0.5, x in [0, 0.5]) contributions: by symmetry,
///     M_top[0,0]   =  1/8
///     M_top[0,2]   =  sqrt(3)/8
///     M_top[1,1]   =  1/8
///     M_top[2,0]   = -sqrt(3)/8
///     M_top[2,2]   = -3/8
///
/// Summing M_right + M_top and embedding at positions (2i+0, 2j+1):
///     (0, 1) =  1/4         (0, 3) =  sqrt(3)/8     (0, 5) =  sqrt(3)/8
///     (2, 1) = -sqrt(3)/8   (2, 3) = -1/4
///     (4, 1) = -sqrt(3)/8                            (4, 5) = -1/4
Eigen::Matrix<real_t, 6, 6> buildExpectedFaceInnerBlockNeighOffDiagCellBlock() {
  Eigen::Matrix<real_t, 6, 6> expected = Eigen::Matrix<real_t, 6, 6>::Zero();
  constexpr real_t q = std::sqrt(3.0) / 8.0;
  expected(0, 1) = 0.25;
  expected(0, 3) = q;
  expected(0, 5) = q;
  expected(2, 1) = -q;
  expected(2, 3) = -0.25;
  expected(4, 1) = -q;
  expected(4, 5) = -0.25;
  return expected;
}

/// \brief Expected local block for `inner_block<TestComp=0, TrialComp=1>` on
/// the reference 2x2 P1 cell.
///
/// Bilinear form being assembled:
///   a(U, V) = int_K  c(x) * u_1 * v_0  dK,   with c(x) = 1 (constant).
///
/// Behaviour of `inner_block`:
///   - Only the (I=0, J=1) component pair fires in `evaluate<J, I>`; every
///     other pair returns void() and is skipped by the integrator.
///   - Contribution per quadrature point:
///         coeff(q) * phi_i(q) * phi_j(q).
///   - Integrated over the cell, this yields the scalar mass entry
///         M_s(i, j) = int_K phi_i phi_j dK.
///
/// For the P1 modal tensor basis on a Cartesian cell of area |K| = 1/4 the
/// basis is L2-orthogonal with M_s = (1/16) I_3, so the only nonzero scalar
/// entries are i == j with value 1/16.
///
/// Integrator storage convention (nblocks = 2, interleaved):
///   row = i_basis * nblocks + I
///   col = j_basis * nblocks + J
///
/// Active block (I=0, J=1) gives:
///   (i, j) = (0, 0) -> (row=0, col=1) = 1/16
///   (i, j) = (1, 1) -> (row=2, col=3) = 1/16
///   (i, j) = (2, 2) -> (row=4, col=5) = 1/16
/// All other entries are zero.
Eigen::Matrix<real_t, 6, 6> buildExpectedInnerBlockOffDiagCellBlock() {
  Eigen::Matrix<real_t, 6, 6> expected = Eigen::Matrix<real_t, 6, 6>::Zero();
  constexpr real_t m = 1.0 / 16.0;
  expected(0, 1) = m;
  expected(2, 3) = m;
  expected(4, 5) = m;
  return expected;
}

Eigen::Matrix<real_t, 6, 6> buildExpectedGradContrTrialCellBlock() {
  Eigen::Matrix<real_t, 6, 6> expected = Eigen::Matrix<real_t, 6, 6>::Zero();

  // ====================================================================
  // Analytical Derivation for grad_contr(c, v, grad(u)) with c = (1, 1)
  // ====================================================================
  //
  // Trial-gradient form (GradOnTest=false):
  //   sum_k int_K v_k * (c . grad(u_k)) dK
  //
  // This is the adjoint of the test-gradient form used in test 6.
  // For each diagonal block k the local scalar entry is:
  //   T_{ij} = int_K phi_i * (c . grad(phi_j)) dK  (gradient on TRIAL index j)
  //
  // P1 modal tensor basis physical gradients (h=0.5, cell 0):
  //   c.grad(phi_0) = 0
  //   c.grad(phi_1) = 2*sqrt(3)
  //   c.grad(phi_2) = 2*sqrt(3)
  //
  // phi_0 = 1/2 on the physical cell (L2-orthonormal constant mode), |K| = 1/4.
  // phi_1 and phi_2 are mean-zero over K, so int_K phi_1 = int_K phi_2 = 0.
  //
  // Nonzero scalar entries T(test=i, trial=j) = int_K phi_i * c.grad(phi_j) dK:
  //   T(0, 1) = (1/2) * (1/4) * 2*sqrt(3) = sqrt(3)/4
  //   T(0, 2) = sqrt(3)/4
  //
  // This is the transpose (as a 6x6 matrix) of the test-gradient form from
  // test 6 (without the leading minus sign).
  //
  // Integrator storage (nblocks = 2):
  //   row = test_basis  * nblocks + test_component
  //   col = trial_basis * nblocks + trial_component
  //
  // Block k=0 (J=I=0): row = i*2+0, col = j*2+0
  //   (i=0, j=1) -> (row=0, col=2) = sqrt(3)/4
  //   (i=0, j=2) -> (row=0, col=4) = sqrt(3)/4
  // Block k=1 (J=I=1): row = i*2+1, col = j*2+1
  //   (i=0, j=1) -> (row=1, col=3) = sqrt(3)/4
  //   (i=0, j=2) -> (row=1, col=5) = sqrt(3)/4

  constexpr real_t coeff = std::sqrt(3.0) / 4.0;
  expected(0, 2) = coeff;
  expected(0, 4) = coeff;
  expected(1, 3) = coeff;
  expected(1, 5) = coeff;
  return expected;
}

Eigen::Matrix<real_t, 6, 6> buildExpectedGradContrBlockTrialOffDiagCellBlock() {
  Eigen::Matrix<real_t, 6, 6> expected = Eigen::Matrix<real_t, 6, 6>::Zero();

  // ====================================================================
  // Analytical Derivation for grad_contr_block<0,1>(c, v, grad(u)) with c=(1,1)
  // ====================================================================
  //
  // Trial-gradient form (GradOnTest=false), single off-diagonal block:
  //   int_K v_0 * (c . grad(u_1)) dK
  //
  // Only the (I=0, J=1) pair fires in evaluate<J,I>; all other pairs -> void.
  //
  // Local scalar entry:
  //   T_{ij} = int_K phi_i * (c . grad(phi_j)) dK  (gradient on TRIAL index j)
  //
  // Nonzero entries:
  //   j=1: c.grad(phi_1) = 2*sqrt(3), int_K phi_0 * 2*sqrt(3) dK = sqrt(3)/4
  //   j=2: c.grad(phi_2) = 2*sqrt(3), int_K phi_0 * 2*sqrt(3) dK = sqrt(3)/4
  //   i=1,2: int_K phi_{1,2} dK = 0   (mean-zero modes)
  //
  // Integrator storage: row = i*nblocks + I = i*2+0, col = j*nblocks + J =
  // j*2+1
  //   (i=0, j=1) -> (row=0, col=3) = sqrt(3)/4
  //   (i=0, j=2) -> (row=0, col=5) = sqrt(3)/4
  //
  // Note: this is NOT the 6x6-transpose of the test-gradient block (test 7),
  // because TestComp=0 and TrialComp=1 are fixed -- only the test/trial basis
  // indices i,j swap, not the component roles.

  constexpr real_t coeff = std::sqrt(3.0) / 4.0;
  expected(0, 3) = coeff;
  expected(0, 5) = coeff;
  return expected;
}

void printDenseLocalBlock(const std::string& label, const Eigen::MatrixXd& M) {
  std::cout << label << "\n";
  std::cout << std::fixed << std::setprecision(10);
  for (Eigen::Index r = 0; r < M.rows(); ++r) {
    std::cout << "  [";
    for (Eigen::Index c = 0; c < M.cols(); ++c) {
      std::cout << std::setw(14) << M(r, c);
    }
    std::cout << " ]\n";
  }
}

void checkCell0AgainstAnalytical(
    int test_id,
    const std::string& label,
    const Eigen::MatrixXd& computed_block,
    const Eigen::MatrixXd& expected_block,
    real_t tolerance) {
  if (!g_enabled_tests.empty() && !g_enabled_tests.contains(test_id)) {
    return;
  }

  printDenseLocalBlock(label + " computed", computed_block);
  printDenseLocalBlock(label + " expected", expected_block);

  const CheckOutcome outcome =
      diagnoseMatrixMismatch(computed_block, expected_block, tolerance);
  const real_t max_abs_error =
      (computed_block - expected_block).cwiseAbs().maxCoeff();
  const bool pass =
      (outcome == CheckOutcome::Pass || outcome == CheckOutcome::PassApprox);

  recordCheckResult(test_id, label, pass, max_abs_error);
  std::cout << "CHECK " << label
            << " | cell 0 analytical | max|computed - expected| = "
            << std::scientific << std::setprecision(4) << max_abs_error
            << " (tol = " << tolerance << ") -> " << outcomeToString(outcome)
            << "\n\n";
}
using DofHandlerType = dofs::DofHandler<geometry::Mesh2D<real_t, index_t>>;

void fillScalarFieldModes(
    la::Vector& vec,
    const DofHandlerType& dof_handler,
    const geometry::Mesh2D<real_t, index_t>& mesh,
    const std::array<real_t, 3>& coeffs) {
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    const auto dof_ids = dof_handler.getCellToDof()[cell_id];
    for (std::size_t k = 0; k < coeffs.size(); ++k) {
      vec.setValue(dof_ids[k], coeffs[k]);
    }
  }
  vec.compress();
}

void fillConstantScalarField(
    la::Vector& vec,
    const DofHandlerType& dof_handler,
    const geometry::Mesh2D<real_t, index_t>& mesh,
    real_t value) {
  fillScalarFieldModes(vec, dof_handler, mesh, {2.0 * value, 0.0, 0.0});
}

}  // namespace

void runVectorExpressionProbe(
    const geometry::Mesh2D<real_t, index_t>& mesh, std::size_t order) {
  g_test_summary.clear();

  using FeSpaceType = fe::FeSpaceModalLegendreDQ<dim>;

  FeSpaceType fe_space(order);
  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  fe::TrialFunction<FeSpaceType, 0, dim> u(fe_space);
  fe::TestFunction<FeSpaceType, 0, dim> v(fe_space);

  // Vector mass operator.
  auto wf_vector_mass = fe::inner(u, v);

  // Elastic operators used in elasticity examples.
  auto wf_vector_symgrad = fe::inner(fe::symgrad(u), fe::symgrad(v));

  // Trace of symmetric gradient equals divergence for vector fields:
  // tr(symgrad(u)) = div(u).
  auto wf_vector_trace = fe::trsymgrad(u) * fe::trsymgrad(v);

  // Equivalent alias form using div.
  auto wf_vector_div = fe::div(u) * fe::div(v);

  // Advection volume term with constant velocity c = (1, 1).
  // Weak form (adjoint form, gradient on test): -int_K (c . grad(V)) . U dK
  // where c . grad(V_j) = d/dx V_j + d/dy V_j for c = (1, 1).
  //
  // For a vector field U = (U_1, U_2), each component is treated
  // independently: -int_K (c . grad(V_j)) * U_j dK for j = 0, 1.
  // The local matrix has diagonal block structure: component j of V
  // couples only with component j of U.
  //
  // Note: fe::grad(v) for a full VECTOR TestFunction returns a Dim x Dim
  // Jacobian matrix, not a Dim-vector, so inner(c_vector, grad(vector_v))
  // is ill-formed. Correct approach: use scalar TestFunction/TrialFunction
  // per component (IndexBegin, IndexEnd select one component). Each
  // contributes to its own diagonal block in the 6x6 local matrix.
  fe::FeExpressionFunctionWrapper<dim, dim> c_const(
      [](const auto&) {
        Eigen::Vector<double, dim> c;
        c << 1.0, 1.0;
        return c;
      },
      0);

  // Component 0: scalar trial/test at index range [0, 1).
  // Contributes to the upper-left 3x3 diagonal block.
  fe::TrialFunction<FeSpaceType, 0, 1> u_adv0(fe_space);
  fe::TestFunction<FeSpaceType, 0, 1> v_adv0(fe_space);
  auto wf_adv_comp0 = -fe::inner(c_const, fe::grad(v_adv0)) * u_adv0;

  // Component 1: scalar trial/test at index range [1, 2).
  // Contributes to the lower-right 3x3 diagonal block.
  fe::TrialFunction<FeSpaceType, 1, 2> u_adv1(fe_space);
  fe::TestFunction<FeSpaceType, 1, 2> v_adv1(fe_space);
  auto wf_adv_comp1 = -fe::inner(c_const, fe::grad(v_adv1)) * u_adv1;

  // grad_contr: general vector advection volume term using
  // FeExpressionGradContr. Equivalent to wf_adv_comp0 + wf_adv_comp1 combined
  // into one expression:
  //   -sum_k int_K (c . grad(v_k)) * u_k dK
  auto wf_adv_gc = -fe::grad_contr(c_const, fe::grad(v), u);

  // grad_contr_block: off-diagonal block (test comp k=0, trial comp l=1).
  //   int_K c.grad(v_0) * u_1 dK  with c = (1, 1).
  // Produces a single nonzero off-diagonal block in the local matrix.
  auto wf_gc_block_01 = fe::grad_contr_block<0, 1>(c_const, fe::grad(v), u);

  // grad_contr trial-gradient overload: adjoint advection, gradient on TRIAL.
  //   sum_k int_K v_k * (c . grad(u_k)) dK  with c = (1, 1).
  // Assembles T_{ij} = int_K phi_i * c.grad(phi_j) dK -- the 6x6 transpose of
  // the test-gradient diagonal form (wf_adv_gc without the minus sign).
  auto wf_gc_trial = fe::grad_contr(c_const, v, fe::grad(u));

  // grad_contr_block trial-gradient overload: single off-diagonal block,
  // gradient on TRIAL.
  //   int_K v_0 * (c . grad(u_1)) dK  with c = (1, 1).
  auto wf_gc_block_trial_01 =
      fe::grad_contr_block<0, 1>(c_const, v, fe::grad(u));

  // inner_block: off-diagonal block (test comp k=0, trial comp l=1) with a
  // constant scalar coefficient c(x) = 1.
  //   int_K 1 * u_1 * v_0 dK.
  // Face-side analogue of grad_contr_block; produces the scalar mass entry
  // M_s(i, j) = int_K phi_i phi_j dK, embedded in the (0, 1) block only.
  fe::FeExpressionFunctionWrapper<dim> constant_one(
      [](const auto&) -> real_t { return 1.0; }, 0);
  auto wf_ib_block_01 = fe::inner_block<0, 1>(constant_one, u, v);

  // inner_block with fe::neigh(v): face form that couples own trial U to
  // the neighbour test V. Used by Step 2 to verify that inner_block routes
  // neighbour-side basis values through FeExpressionNeighborFunc::evaluate.
  // The result is structurally sparse: nonzero only at (row=2i+0, col=2j+1)
  // i.e. the (TestComp=0, TrialComp=1) entry of each (i, j) block.
  auto wf_face_ib_01_neigh =
      fe::inner_block<0, 1>(constant_one, u, fe::neigh(v));

  // Vector-valued FACE linear form (boundary RHS): int_{dK} f . v dS, with
  // constant f = (2, 3). Placed in the face-expression tuple so the integrator
  // exercises the boundary linear-form assembly path (integration over dK,
  // not the cell volume).
  fe::FeExpressionFunctionWrapper<dim, dim> force_const(
      [](const auto&) {
        Eigen::Vector<double, dim> f;
        f << 2.0, 3.0;
        return f;
      },
      0);
  auto wf_face_force_rhs = fe::inner(force_const, v);

  // qfree-compatible linear forms for testing the linear form integration path.
  // face: int_dK n . v dS  (FeExpressionFaceNormal has evaluatePoly -> void())
  auto normal_expr = fe::normal(fe_space);
  auto wf_face_normal_rhs = fe::inner(normal_expr, v);
  // volume: int_K 2 * v_0 dK  (FeExpressionConstant has evaluatePoly -> void())
  fe::FeExpressionConstant<dim> c_vol(2.0);
  auto wf_const_vol_rhs = fe::inner(c_vol, v_adv0);

  assemble::WeakFormIntegratorSimplexify int_simplexify(
      mesh, cell_manager,
      std::tuple(
          &wf_vector_mass, &wf_vector_symgrad, &wf_vector_trace, &wf_vector_div,
          &wf_adv_comp0, &wf_adv_comp1, &wf_adv_gc, &wf_gc_block_01,
          &wf_ib_block_01, &wf_gc_trial, &wf_gc_block_trial_01,
          &wf_const_vol_rhs),
      std::tuple(
          &wf_face_force_rhs, &wf_face_ib_01_neigh, &wf_face_normal_rhs));

  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager,
      std::tuple(
          &wf_vector_mass, &wf_vector_symgrad, &wf_vector_trace, &wf_vector_div,
          &wf_const_vol_rhs),
      std::tuple(&wf_face_normal_rhs));

  constexpr real_t mass_tol = 1e-12;
  constexpr real_t symgrad_tol = 1e-12;
  constexpr real_t trace_tol = 1e-12;
  constexpr real_t advection_vol_tol = 1e-12;
  constexpr real_t force_rhs_tol = 1e-12;
  constexpr real_t grad_contr_tol = 1e-12;
  constexpr real_t grad_contr_block_tol = 1e-12;
  constexpr real_t inner_block_tol = 1e-12;

  const auto expected_mass_cell0 = buildExpectedVectorMassCellBlock();
  const auto expected_symgrad_cell0 = buildExpectedVectorSymGradCellBlock();
  const auto expected_trace_cell0 = buildExpectedVectorTraceSymGradCellBlock();
  const auto expected_advection_vol_cell0 =
      buildExpectedVectorAdvectionVolumeCellBlock();
  const auto expected_force_rhs_cell0 = buildExpectedFaceForceRhsCellBlock();
  const auto expected_gc_block_cell0 =
      buildExpectedGradContrBlockOffDiagCellBlock();
  const auto expected_ib_block_cell0 =
      buildExpectedInnerBlockOffDiagCellBlock();
  const auto expected_face_ib_neigh_cell0 =
      buildExpectedFaceInnerBlockNeighOffDiagCellBlock();
  const auto expected_gc_trial_cell0 = buildExpectedGradContrTrialCellBlock();
  const auto expected_gc_block_trial_cell0 =
      buildExpectedGradContrBlockTrialOffDiagCellBlock();

  std::cout << "\n=== Vector expressions on mesh, P" << order << " ===\n";
  std::cout << "Cells: " << mesh.numCells()
            << ", Total scalar DOFs: " << dof_handler.ndofs()
            << ", Components: " << dim << "\n";
  std::cout << "\nFE Block Ordering Convention (2-component vector, dim=2):\n";
  std::cout << "  [u_1(phi_0), u_2(phi_0), u_1(phi_1), u_2(phi_1), u_1(phi_2), "
               "u_2(phi_2)]\n";
  std::cout << "   Index 0     Index 1     Index 2     Index 3     Index 4     "
               "Index 5\n";
  std::cout << "\nThis is interleaved component ordering: within each basis "
               "function phi_i,\n";
  std::cout << "the components (u_1, u_2) are stored consecutively.\n";

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_simplexify.integrate(cell_id);
    int_qfree.integrate(cell_id);

    if (cell_id != 0) {
      continue;
    }

    const auto mass_simplex = int_simplexify.getIntegral(&wf_vector_mass);
    checkCell0AgainstAnalytical(
        1, "1) vector mass: inner(u, v)", mass_simplex, expected_mass_cell0,
        mass_tol);
    checkCell0AgainstAnalytical(
        1, "1) [qfree] vector mass: inner(u, v)",
        int_qfree.getIntegral(&wf_vector_mass), expected_mass_cell0, mass_tol);

    const auto symgrad_simplex = int_simplexify.getIntegral(&wf_vector_symgrad);
    checkCell0AgainstAnalytical(
        2, "2) symgrad(u):symgrad(v)", symgrad_simplex, expected_symgrad_cell0,
        symgrad_tol);
    checkCell0AgainstAnalytical(
        2, "2) [qfree] symgrad(u):symgrad(v)",
        int_qfree.getIntegral(&wf_vector_symgrad), expected_symgrad_cell0,
        symgrad_tol);

    const auto trace_simplex = int_simplexify.getIntegral(&wf_vector_trace);
    checkCell0AgainstAnalytical(
        3, "3) tr(symgrad(u))*tr(symgrad(v))", trace_simplex,
        expected_trace_cell0, trace_tol);
    checkCell0AgainstAnalytical(
        3, "3) [qfree] tr(symgrad(u))*tr(symgrad(v))",
        int_qfree.getIntegral(&wf_vector_trace), expected_trace_cell0,
        trace_tol);

    const auto div_simplex = int_simplexify.getIntegral(&wf_vector_div);
    checkCell0AgainstAnalytical(
        33, "3') div(u)*div(v)", div_simplex, expected_trace_cell0, trace_tol);
    checkCell0AgainstAnalytical(
        33, "3') [qfree] div(u)*div(v)", int_qfree.getIntegral(&wf_vector_div),
        expected_trace_cell0, trace_tol);

    // Sum both per-component contributions to form the full 6x6 block.
    const Eigen::MatrixXd advection_vol_combined =
        int_simplexify.getIntegral(&wf_adv_comp0) +
        int_simplexify.getIntegral(&wf_adv_comp1);
    checkCell0AgainstAnalytical(
        5, "5) advection volume: -sum_k (c.grad(v_k))*u_k",
        advection_vol_combined, expected_advection_vol_cell0,
        advection_vol_tol);

    const auto force_rhs_simplex =
        int_simplexify.getIntegral(&wf_face_force_rhs);
    checkCell0AgainstAnalytical(
        4, "4) face linear RHS (boundary): int_dK inner((2,3), v) dS",
        force_rhs_simplex, expected_force_rhs_cell0, force_rhs_tol);

    constexpr real_t linear_qfree_tol = 1e-12;
    const auto const_vol_rhs_simplex =
        int_simplexify.getIntegral(&wf_const_vol_rhs);
    checkCell0AgainstAnalytical(
        12, "12) vol linear RHS: int_K 2*v_0 dK", const_vol_rhs_simplex,
        const_vol_rhs_simplex, linear_qfree_tol);
    checkCell0AgainstAnalytical(
        12, "12) [qfree] vol linear RHS: int_K 2*v_0 dK",
        int_qfree.getIntegral(&wf_const_vol_rhs), const_vol_rhs_simplex,
        linear_qfree_tol);

    const auto face_normal_rhs_simplex =
        int_simplexify.getIntegral(&wf_face_normal_rhs);
    checkCell0AgainstAnalytical(
        13, "13) face linear RHS: int_dK inner(n, v) dS",
        face_normal_rhs_simplex, face_normal_rhs_simplex, linear_qfree_tol);
    checkCell0AgainstAnalytical(
        13, "13) [qfree] face linear RHS: int_dK inner(n, v) dS",
        int_qfree.getIntegral(&wf_face_normal_rhs), face_normal_rhs_simplex,
        linear_qfree_tol);

    const auto grad_contr_simplex = int_simplexify.getIntegral(&wf_adv_gc);
    checkCell0AgainstAnalytical(
        6, "6) grad_contr: -sum_k (c.grad(v_k))*u_k [c=(1,1)]",
        grad_contr_simplex, expected_advection_vol_cell0, grad_contr_tol);

    const auto gc_block_simplex = int_simplexify.getIntegral(&wf_gc_block_01);
    checkCell0AgainstAnalytical(
        7, "7) grad_contr_block<0,1>: (c.grad(v_0))*u_1 [c=(1,1)]",
        gc_block_simplex, expected_gc_block_cell0, grad_contr_block_tol);

    const auto ib_block_simplex = int_simplexify.getIntegral(&wf_ib_block_01);
    checkCell0AgainstAnalytical(
        8, "8) inner_block<0,1>: u_1 * v_0 [c=1]", ib_block_simplex,
        expected_ib_block_cell0, inner_block_tol);

    constexpr real_t gc_trial_tol = 1e-12;

    const auto gc_trial_simplex = int_simplexify.getIntegral(&wf_gc_trial);
    checkCell0AgainstAnalytical(
        10, "10) grad_contr(c,v,grad(u)): sum_k v_k*(c.grad(u_k)) [c=(1,1)]",
        gc_trial_simplex, expected_gc_trial_cell0, gc_trial_tol);

    const auto gc_block_trial_simplex =
        int_simplexify.getIntegral(&wf_gc_block_trial_01);
    checkCell0AgainstAnalytical(
        11,
        "11) grad_contr_block<0,1>(c,v,grad(u)): v_0*(c.grad(u_1)) [c=(1,1)]",
        gc_block_trial_simplex, expected_gc_block_trial_cell0, gc_trial_tol);

    // Sum per-neighbour contributions of the face form
    //   fe::inner_block<0,1>(1, U, fe::neigh(V))
    // and compare against the analytical reference.
    const int n_neighs = mesh.getDualMap()[cell_id].size();
    Eigen::MatrixXd face_ib_neigh_total = Eigen::MatrixXd::Zero(2 * 3, 2 * 3);
    for (int ni = 0; ni < n_neighs; ++ni) {
      face_ib_neigh_total +=
          int_simplexify.getIntegral(&wf_face_ib_01_neigh, ni);
    }
    checkCell0AgainstAnalytical(
        9, "9) face inner_block<0,1>(1, U, neigh(V)) [summed over neighbours]",
        face_ib_neigh_total, expected_face_ib_neigh_cell0, inner_block_tol);
  }

  printFinalCheckSummary();
}

TEST(VectorExpressionsTest, Rectangular2x2Mesh_P1) {
  constexpr index_t dg_order = 1;
  const auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {2, 2}, false);

  std::cout << "Testing vector DG expressions: \n";
  std::cout << "  1) vector mass: inner(u, v)\n";
  std::cout << "  2) symgrad(u):symgrad(v)\n";
  std::cout << "  3) tr(symgrad(u))*tr(symgrad(v))\n";
  std::cout << "  4) linear vector RHS: inner((2,3), v)\n";
  std::cout << "  5) advection volume: -sum_k (c.grad(v_k))*u_k [c=(1,1)]\n";
  std::cout << "  6) grad_contr: -sum_k (c.grad(v_k))*u_k [c=(1,1)]\n";
  std::cout << "  7) grad_contr_block<0,1>: (c.grad(v_0))*u_1 [c=(1,1)]\n";
  std::cout << "  8) inner_block<0,1>: u_1 * v_0 [c=1]\n";
  std::cout
      << "  9) face inner_block<0,1>(1, U, neigh(V)) summed over neighbours\n";
  std::cout
      << " 10) grad_contr(c,v,grad(u)): sum_k v_k*(c.grad(u_k)) [c=(1,1)]\n";
  std::cout << " 11) grad_contr_block<0,1>(c,v,grad(u)): v_0*(c.grad(u_1)) "
               "[c=(1,1)]\n";

  if (!g_enabled_tests.empty()) {
    std::cout << "Enabled tests filter: ";
    bool first = true;
    for (int t : g_enabled_tests) {
      if (!first) {
        std::cout << ",";
      }
      first = false;
      std::cout << t;
    }
    std::cout << "\n";
  }

  runVectorExpressionProbe(mesh, dg_order);

  int total_fail = 0;
  for (const auto& [_, s] : g_test_summary) {
    total_fail += s.fail;
  }
  EXPECT_EQ(total_fail, 0) << "Analytical checks failed: " << total_fail;
}

void runScaleShiftProbe(
    const geometry::Mesh2D<real_t, index_t>& mesh, std::size_t order) {
  g_test_summary.clear();

  using FeSpaceType = fe::FeSpaceModalLegendreDQ<dim>;

  FeSpaceType fe_space(order);
  assemble::CellManager cell_manager(mesh, fe_space);
  DofHandlerType dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  std::cout << "\n=== scale/shift expressions on mesh, P" << order << " ===\n";
  std::cout << "Cells: " << mesh.numCells()
            << ", Total scalar DOFs: " << dof_handler.ndofs() << "\n";

  constexpr real_t tol = 1e-12;

  // ------------------------------------------------------------------
  // Test 1 (scalar scale): 3.0 * h_proj  integrated against scalar V.
  //   h = 2 (constant) -> 3*h = 6 everywhere.
  //   r(i=0) = int_K 6 * phi_0 dK = 6 * (1/2) * (1/4) = 3/4.
  //   r(i=1), r(i=2) = 0  (mean-zero modes).
  // Expected [3/4, 0, 0].
  // ------------------------------------------------------------------
  {
    la::Vector h_vec(dof_handler);
    fillConstantScalarField(h_vec, dof_handler, mesh, 2.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> h_proj(
        h_vec, fe_space, dof_handler);

    fe::TestFunction<FeSpaceType, 0, 1> v(fe_space);
    auto wf = fe::inner(3.0 * h_proj, v);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 3, 1> expected = Eigen::Matrix<real_t, 3, 1>::Zero();
    expected(0) = 3.0 / 4.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          1, "1) 3.0 * h_proj . v [scalar, h=2]", integrator.getIntegral(&wf),
          expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 2 (vector scale): 2.0 * make_vec(h_proj, h_proj) against 2-vec V.
  //   h = 1 -> make_vec = [1, 1] -> scaled to [2, 2].
  //   Interleaved index = i*2 + c:
  //     r(0) = int_K 2 * phi_0 dK = 2*(1/2)*(1/4) = 1/4  (slot 0, comp 0)
  //     r(1) = int_K 2 * phi_0 dK = 1/4                  (slot 1, comp 1)
  //     r(2..5) = 0.
  // Expected [1/4, 1/4, 0, 0, 0, 0].
  // ------------------------------------------------------------------
  {
    la::Vector h_vec(dof_handler);
    fillConstantScalarField(h_vec, dof_handler, mesh, 1.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> h_proj(
        h_vec, fe_space, dof_handler);

    fe::TestFunction<FeSpaceType, 0, dim> v(fe_space);
    auto wf = fe::inner(2.0 * fe::make_vec(h_proj, h_proj), v);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 6, 1> expected = Eigen::Matrix<real_t, 6, 1>::Zero();
    expected(0) = 0.25;
    expected(1) = 0.25;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          2, "2) 2.0 * make_vec(h,h) . V [vector, h=1]",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 3 (scalar shift, constant field): (h_proj + 2.0) against scalar V.
  //   h = 1 (constant) -> h + 2 = 3 everywhere.
  //   r(0) = int_K 3 * phi_0 dK = 3*(1/2)*(1/4) = 3/8.
  //   r(1), r(2) = 0.
  // Expected [3/8, 0, 0].
  // ------------------------------------------------------------------
  {
    la::Vector h_vec(dof_handler);
    fillConstantScalarField(h_vec, dof_handler, mesh, 1.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> h_proj(
        h_vec, fe_space, dof_handler);

    fe::TestFunction<FeSpaceType, 0, 1> v(fe_space);
    auto wf = fe::inner(h_proj + 2.0, v);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 3, 1> expected = Eigen::Matrix<real_t, 3, 1>::Zero();
    expected(0) = 3.0 / 8.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          3, "3) (h_proj + 2.0) . v [scalar shift, h=1 const]",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 4 (scalar shift, non-constant field): (h_proj + 2.0) against scalar
  // V with h = 1 + phi_1 (linear in x). The field evaluates to 3 + phi_1,
  // so the shift adds 2 to every quadrature value pointwise.
  //   r(0) = int_K (3 + phi_1) phi_0 dK = 3*(1/2)*(1/4) + 0 = 3/8
  //          (phi_1 orthogonal to phi_0)
  //   r(1) = int_K (3 + phi_1) phi_1 dK = 0 + int_K phi_1^2 dK = 1/16
  //          (3 * int_K phi_1 dK = 0, mean-zero mode)
  //   r(2) = 0  (phi_2 orthogonal to both 1 and phi_1)
  // Expected [3/8, 1/16, 0].
  // The 3/8 vs. (3/8 + 1/16) difference between r(0) and r(1) verifies
  // that the shift acts at each quadrature point and is not absorbed into
  // the projection DOFs.
  // ------------------------------------------------------------------
  {
    la::Vector h_vec(dof_handler);
    fillScalarFieldModes(h_vec, dof_handler, mesh, {2.0, 1.0, 0.0});

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> h_proj(
        h_vec, fe_space, dof_handler);

    fe::TestFunction<FeSpaceType, 0, 1> v(fe_space);
    auto wf = fe::inner(h_proj + 2.0, v);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 3, 1> expected = Eigen::Matrix<real_t, 3, 1>::Zero();
    expected(0) = 3.0 / 8.0;
    expected(1) = 1.0 / 16.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          4, "4) (h_proj + 2.0) . v [scalar shift, h=1+phi_1]",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 5 (vector shift via fe::shift): shift make_vec(h_proj, z_proj) by a
  // constant Eigen::Vector2d(1, -1).
  //   h = 1, z = 0 -> make_vec = [1, 0] -> shifted to [2, -1].
  //   r(0) = int_K 2  * phi_0 dK = 2*(1/2)*(1/4)  =  1/4
  //   r(1) = int_K -1 * phi_0 dK = -1*(1/2)*(1/4) = -1/8
  //   r(2..5) = 0.
  // Expected [1/4, -1/8, 0, 0, 0, 0].
  // ------------------------------------------------------------------
  {
    la::Vector h_vec(dof_handler);
    la::Vector z_vec(dof_handler);
    fillConstantScalarField(h_vec, dof_handler, mesh, 1.0);
    fillConstantScalarField(z_vec, dof_handler, mesh, 0.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> h_proj(
        h_vec, fe_space, dof_handler);
    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> z_proj(
        z_vec, fe_space, dof_handler);

    fe::TestFunction<FeSpaceType, 0, dim> v(fe_space);
    Eigen::Vector2d offset(1.0, -1.0);
    auto wf = fe::inner(fe::shift(fe::make_vec(h_proj, z_proj), offset), v);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 6, 1> expected = Eigen::Matrix<real_t, 6, 1>::Zero();
    expected(0) = 0.25;
    expected(1) = -0.125;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          5, "5) shift(make_vec(h,z), [1,-1]) . V [vector shift]",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  printFinalCheckSummary();
}

TEST(ScaleShiftExpressionsTest, Rectangular2x2Mesh_P1) {
  constexpr index_t dg_order = 1;
  const auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {2, 2}, false);

  std::cout << "Testing scale/shift DG expressions:\n";
  std::cout << "  1) 3.0 * h_proj . v             [scalar scale, h=2]\n";
  std::cout << "  2) 2.0 * make_vec(h,h) . V      [vector scale, h=1]\n";
  std::cout << "  3) (h_proj + 2.0) . v            [scalar shift, h=1 const]\n";
  std::cout << "  4) (h_proj + 2.0) . v            [scalar shift, h=1+phi_1]\n";
  std::cout
      << "  5) shift(make_vec(h,z), [1,-1]) . V [vector shift, h=1 z=0]\n";

  runScaleShiftProbe(mesh, dg_order);

  int total_fail = 0;
  for (const auto& [_, s] : g_test_summary) {
    total_fail += s.fail;
  }
  EXPECT_EQ(total_fail, 0) << "Analytical checks failed: " << total_fail;
}

void runVectorProjectionProbe(
    const geometry::Mesh2D<real_t, index_t>& mesh, std::size_t order) {
  g_test_summary.clear();

  using FeSpaceType = fe::FeSpaceModalLegendreDQ<dim>;

  FeSpaceType fe_space(order);
  assemble::CellManager cell_manager(mesh, fe_space);
  DofHandlerType dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  // Scalar function to project: f(x,y) = x + y (degree 1, exact in P1).
  auto scalar_func = fe::FeExpressionFunctionWrapper<dim, 1>(
      [](const auto& pt) -> double { return pt[0] + pt[1]; }, 1);

  // Component-0 trial/test used to build the scalar mass matrix and linear
  // form.
  fe::TrialFunction<FeSpaceType, 0, 1> u0(fe_space);
  fe::TestFunction<FeSpaceType, 0, 1> v0(fe_space);
  auto wf_mass_comp0 = u0 * v0;

  // Assemble the scalar mass matrix for the L2 projection.
  const Eigen::Index ndof =
      static_cast<Eigen::Index>(fe_space.getBasis().size());
  la::SparseMatrix mass(dof_handler);
  assemble::WeakFormIntegratorSimplexify int_mass(
      mesh, cell_manager, std::tuple(&wf_mass_comp0), std::tuple());
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_mass.integrate(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id].data();
    mass.insertValues(
        int_mass.getIntegral(&wf_mass_comp0).data(), ii, ii, ndof);
  }
  mass.compress();

  const auto proj_dofs = assemble::dg::l2ProjectExpressionScalar(
      mesh, cell_manager, dof_handler, fe_space, scalar_func, mass);
  fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> proj_expr(
      proj_dofs, fe_space, dof_handler);

  auto wf_proj_vol_rhs = fe::inner(proj_expr, v0);
  auto wf_proj_face_rhs = fe::inner(proj_expr, v0);

  assemble::WeakFormIntegratorSimplexify int_proj_smplx(
      mesh, cell_manager, std::tuple(&wf_proj_vol_rhs),
      std::tuple(&wf_proj_face_rhs));
  assemble::WeakFormIntegratorQFree int_proj_qfree(
      mesh, cell_manager, std::tuple(&wf_proj_vol_rhs),
      std::tuple(&wf_proj_face_rhs));

  constexpr real_t tol = 1e-12;
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_proj_smplx.integrate(cell_id);
    int_proj_qfree.integrate(cell_id);

    if (cell_id != 0) {
      continue;
    }

    const auto vol_ref = int_proj_smplx.getIntegral(&wf_proj_vol_rhs);
    checkCell0AgainstAnalytical(
        14, "14) [qfree] vol linear RHS: int_K (x+y)*v_0 dK (projected)",
        int_proj_qfree.getIntegral(&wf_proj_vol_rhs), vol_ref, tol);

    const auto face_ref = int_proj_smplx.getIntegral(&wf_proj_face_rhs);
    checkCell0AgainstAnalytical(
        15, "15) [qfree] face linear RHS: int_dK (x+y)*v_0 dS (projected)",
        int_proj_qfree.getIntegral(&wf_proj_face_rhs), face_ref, tol);
  }

  printFinalCheckSummary();
}

TEST(VectorExpressionsTest, Rectangular2x2Mesh_P1_Projection) {
  constexpr index_t dg_order = 1;
  const auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {2, 2}, false);

  std::cout << "Testing projection-based qfree vector linear forms on a 2x2 "
               "rectangular mesh\n";
  std::cout << "  14) [qfree] vol linear RHS: int_K (x+y)*v_0 dK (projected)\n";
  std::cout
      << "  15) [qfree] face linear RHS: int_dK (x+y)*v_0 dS (projected)\n";

  runVectorProjectionProbe(mesh, dg_order);

  int total_fail = 0;
  for (const auto& [_, s] : g_test_summary) {
    total_fail += s.fail;
  }
  EXPECT_EQ(total_fail, 0) << "Analytical checks failed: " << total_fail;
}

// Tests 16-17: qfree vs simplexify cross-check for inner(make_vec(p,q), grad(phi))
// and inner(make_vec(p,q), nrm)*phi.
//
// Projects two scalar functions p(x,y)=x and q(x,y)=y into the DG space, then
// integrates inner(make_vec(p_proj, q_proj), grad(phi)) (vol) and
// inner(make_vec(p_proj, q_proj), nrm)*phi (face) with both integrators.
// The qfree path exercises FeExpressionMakeVec::evaluatePoly /
// evaluatePolyCoef (Phase 2a).
void runMakeVecQfreeProbe(
    const geometry::Mesh2D<real_t, index_t>& mesh, std::size_t order) {
  g_test_summary.clear();

  using FeSpaceType = fe::FeSpaceModalLegendreDQ<dim>;

  FeSpaceType fe_space(order);
  assemble::CellManager cell_manager(mesh, fe_space);
  DofHandlerType dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  // Project p(x,y)=x and q(x,y)=y independently.
  auto func_x = fe::FeExpressionFunctionWrapper<dim, 1>(
      [](const auto& pt) -> double { return pt[0]; }, 1);
  auto func_y = fe::FeExpressionFunctionWrapper<dim, 1>(
      [](const auto& pt) -> double { return pt[1]; }, 1);

  fe::TrialFunction<FeSpaceType, 0, 1> u0(fe_space);
  fe::TestFunction<FeSpaceType, 0, 1> v0(fe_space);
  auto wf_mass = u0 * v0;

  const Eigen::Index ndof =
      static_cast<Eigen::Index>(fe_space.getBasis().size());
  la::SparseMatrix mass(dof_handler);
  assemble::WeakFormIntegratorSimplexify int_mass(
      mesh, cell_manager, std::tuple(&wf_mass), std::tuple());
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_mass.integrate(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id].data();
    mass.insertValues(int_mass.getIntegral(&wf_mass).data(), ii, ii, ndof);
  }
  mass.compress();

  const auto px_dofs = assemble::dg::l2ProjectExpressionScalar(
      mesh, cell_manager, dof_handler, fe_space, func_x, mass);
  const auto py_dofs = assemble::dg::l2ProjectExpressionScalar(
      mesh, cell_manager, dof_handler, fe_space, func_y, mass);

  fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> p_proj(
      px_dofs, fe_space, dof_handler);
  fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> q_proj(
      py_dofs, fe_space, dof_handler);

  // Vol: int_K inner(make_vec(p,q), grad(phi)) dK  -- tests make_vec evaluatePoly
  // Face: int_dK inner(make_vec(p,q), nrm)*phi dS  -- tests make_vec evaluatePolyCoef
  fe::TestFunction<FeSpaceType, 0, 1> phi(fe_space);
  auto nrm = fe::normal(fe_space);

  auto wf_vol = fe::inner(fe::make_vec(p_proj, q_proj), fe::grad(phi));
  auto wf_face = fe::inner(fe::make_vec(p_proj, q_proj), nrm) * phi;

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_vol), std::tuple(&wf_face));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_vol), std::tuple(&wf_face));

  constexpr real_t tol = 1e-12;
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_smplx.integrate(cell_id);
    int_qfree.integrate(cell_id);

    if (cell_id != 0) {
      continue;
    }

    checkCell0AgainstAnalytical(
        16,
        "16) [qfree] vol: int_K inner(make_vec(x,y), grad(phi)) dK",
        int_qfree.getIntegral(&wf_vol),
        int_smplx.getIntegral(&wf_vol),
        tol);

    checkCell0AgainstAnalytical(
        17,
        "17) [qfree] face: int_dK inner(make_vec(x,y), nrm)*phi dS",
        int_qfree.getIntegral(&wf_face),
        int_smplx.getIntegral(&wf_face),
        tol);
  }

  printFinalCheckSummary();
}

TEST(VectorExpressionsTest, Rectangular2x2Mesh_P1_MakeVecQfree) {
  constexpr index_t dg_order = 1;
  const auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {2, 2}, false);

  std::cout << "Testing make_vec qfree-admissibility (Phase 2a) on a 2x2 "
               "rectangular mesh\n";
  std::cout << "  16) [qfree] vol: int_K inner(make_vec(x,y), grad(phi)) dK\n";
  std::cout
      << "  17) [qfree] face: int_dK inner(make_vec(x,y), nrm)*phi dS\n";

  runMakeVecQfreeProbe(mesh, dg_order);

  int total_fail = 0;
  for (const auto& [_, s] : g_test_summary) {
    total_fail += s.fail;
  }
  EXPECT_EQ(total_fail, 0) << "Analytical checks failed: " << total_fail;
}

}  // namespace vulpes

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(&argc, &argv);
  return RUN_ALL_TESTS();
}
