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
// Diagnostic Infrastructure for Nonlinear Expression Validation
// ======================================================================
//
// Mirrors the analytical-check infrastructure from test_expr_vector.cpp:
// computed cell-0 blocks are compared against hand-derived references and the
// outcome is summarised in a final table.

/// \brief CheckOutcome enum for characterizing analytical mismatches
enum class CheckOutcome {
  Pass,
  PassApprox,
  FailTransposed,
  FailSignFlip,
  FailMismatch
};

/// \brief Analyze the nature of a matrix/vector mismatch
CheckOutcome diagnoseMatrixMismatch(
    const Eigen::MatrixXd& computed,
    const Eigen::MatrixXd& expected,
    real_t tolerance) {
  if (computed.rows() != expected.rows() ||
      computed.cols() != expected.cols()) {
    return CheckOutcome::FailMismatch;
  }

  const real_t max_error = (computed - expected).cwiseAbs().maxCoeff();
  if (max_error <= tolerance) {
    return CheckOutcome::Pass;
  }

  if (max_error <= tolerance * 10.0) {
    return CheckOutcome::PassApprox;
  }

  // Guard the subtraction so rectangular blocks (RHS vectors) do not trigger
  // an Eigen dimension assertion.
  if (computed.rows() == expected.cols() &&
      computed.cols() == expected.rows()) {
    const real_t transposed_error =
        (computed - expected.transpose()).cwiseAbs().maxCoeff();
    if (transposed_error <= tolerance) {
      return CheckOutcome::FailTransposed;
    }
  }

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
  std::cout << "\n=== Nonlinear Analytic Check Summary ===\n";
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

using FeSpaceType = fe::FeSpaceModalLegendreDQ<dim>;
using MeshType = geometry::Mesh2D<real_t, index_t>;
using DofHandlerType = dofs::DofHandler<MeshType>;
using CellManagerType = assemble::CellManager<MeshType, FeSpaceType>;

/// \brief Fill a scalar DG vector with explicit modal coefficients
/// [c0, c1, c2] on every cell, representing the field
///   f = c0 * phi_0 + c1 * phi_1 + c2 * phi_2,
/// where phi_0 is the constant mode (1/2 in reference), phi_1 the x-linear mode
/// and phi_2 the y-linear mode. Nonzero c1 or c2 give a spatially-varying
/// (non-constant) field. The FeProjection precompute evaluates
/// f(q) = sum_i c_i phi_i(q_ref), so the coefficients are written directly to
/// the per-cell DOFs.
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

/// \brief Fill a scalar DG vector so that it represents a constant field f(x) =
/// value on every cell.
///
/// In FeSpaceModalLegendreDQ<2> the constant mode is phi_0 = 1/2 in reference
/// coordinates (consistent with the mass test int_K phi_0^2 dK = 1/16), so to
/// obtain f == value the constant-mode coefficient must be 2 * value and the
/// linear modes stay zero.
void fillConstantScalarField(
    la::Vector& vec,
    const DofHandlerType& dof_handler,
    const geometry::Mesh2D<real_t, index_t>& mesh,
    real_t value) {
  fillScalarFieldModes(vec, dof_handler, mesh, {2.0 * value, 0.0, 0.0});
}

}  // namespace

void runMakeVecProbe(
    const geometry::Mesh2D<real_t, index_t>& mesh, std::size_t order) {
  g_test_summary.clear();

  FeSpaceType fe_space(order);
  assemble::CellManager cell_manager(mesh, fe_space);
  DofHandlerType dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  std::cout << "\n=== make_vec nonlinear expressions on mesh, P" << order
            << " ===\n";
  std::cout << "Cells: " << mesh.numCells()
            << ", Total scalar DOFs: " << dof_handler.ndofs() << "\n";
  std::cout << "\nThe weak form is the volume linear projection\n";
  std::cout << "  r_(i, c) = int_K F_c * phi_i dK,  F = make_vec(...),\n";
  std::cout << "so the constant mode (basis i=0, phi_0 = 1/2) recovers the\n";
  std::cout << "cell average of each component of the flux F = h * vec{u}.\n";

  constexpr real_t tol = 1e-12;

  // ------------------------------------------------------------------
  // Test 1 (N = 2): F = make_vec(h*u_x, h*u_y) with h = 2, u = (1, 0).
  //   => F = (2, 0).
  // Interleaved 2-component ordering: index = i * 2 + c, with
  //   [F_x(phi0), F_y(phi0), F_x(phi1), F_y(phi1), F_x(phi2), F_y(phi2)].
  // Only the constant mode of F_x survives:
  //   r(0) = int_K F_x * phi_0 dK = 2 * (1/2) * |K| = 2 * (1/2) * (1/4) = 1/4.
  // All other entries vanish (F_y = 0; phi_1, phi_2 are mean-zero over K).
  // ------------------------------------------------------------------
  {
    la::Vector h_vec(dof_handler);
    la::Vector ux_vec(dof_handler);
    la::Vector uy_vec(dof_handler);
    fillConstantScalarField(h_vec, dof_handler, mesh, 2.0);
    fillConstantScalarField(ux_vec, dof_handler, mesh, 1.0);
    fillConstantScalarField(uy_vec, dof_handler, mesh, 0.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> h_proj(
        h_vec, fe_space, dof_handler);
    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> ux_proj(
        ux_vec, fe_space, dof_handler);
    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> uy_proj(
        uy_vec, fe_space, dof_handler);

    fe::TestFunction<FeSpaceType, 0, dim> V(fe_space);

    auto wf = fe::inner(fe::make_vec(h_proj * ux_proj, h_proj * uy_proj), V);

    assemble::WeakFormIntegratorSimplexify int_simplexify(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 6, 1> expected = Eigen::Matrix<real_t, 6, 1>::Zero();
    expected(0, 0) = 0.25;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      int_simplexify.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      const Eigen::MatrixXd computed = int_simplexify.getIntegral(&wf);
      checkCell0AgainstAnalytical(
          1, "1) make_vec(h*u_x, h*u_y) . V, h=2 u=(1,0) -> F=(2,0)", computed,
          expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 2 (N = 2): F = make_vec(h*u_x, h*u_y) with h = 1, u = (0, 1).
  //   => F = (0, 1).
  // Only the constant mode of F_y survives, in slot index = 0 * 2 + 1 = 1:
  //   r(1) = int_K F_y * phi_0 dK = 1 * (1/2) * (1/4) = 1/8.
  // ------------------------------------------------------------------
  {
    la::Vector h_vec(dof_handler);
    la::Vector ux_vec(dof_handler);
    la::Vector uy_vec(dof_handler);
    fillConstantScalarField(h_vec, dof_handler, mesh, 1.0);
    fillConstantScalarField(ux_vec, dof_handler, mesh, 0.0);
    fillConstantScalarField(uy_vec, dof_handler, mesh, 1.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> h_proj(
        h_vec, fe_space, dof_handler);
    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> ux_proj(
        ux_vec, fe_space, dof_handler);
    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> uy_proj(
        uy_vec, fe_space, dof_handler);

    fe::TestFunction<FeSpaceType, 0, dim> V(fe_space);

    auto wf = fe::inner(fe::make_vec(h_proj * ux_proj, h_proj * uy_proj), V);

    assemble::WeakFormIntegratorSimplexify int_simplexify(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 6, 1> expected = Eigen::Matrix<real_t, 6, 1>::Zero();
    expected(1, 0) = 0.125;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      int_simplexify.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      const Eigen::MatrixXd computed = int_simplexify.getIntegral(&wf);
      checkCell0AgainstAnalytical(
          2, "2) make_vec(h*u_x, h*u_y) . V, h=1 u=(0,1) -> F=(0,1)", computed,
          expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 3 (N = 3): dimension-generic make_vec with three components.
  //   F = make_vec(h, h*u_x, h*u_y) with h = 1, u = (1, 0) => F = (1, 1, 0).
  // Projected onto a 3-component vector test function V3; interleaved ordering
  // is index = i * 3 + c with
  //   [F_0(phi0), F_1(phi0), F_2(phi0), F_0(phi1), ...].
  // Surviving constant modes:
  //   r(0) = int_K F_0 * phi_0 dK = 1 * (1/2) * (1/4) = 1/8,
  //   r(1) = int_K F_1 * phi_0 dK = 1 * (1/2) * (1/4) = 1/8,
  //   r(2) = 0  (F_2 = h*u_y = 0).
  // This exercises the 3-argument path: make_vec returns a 3D vector.
  // ------------------------------------------------------------------
  {
    constexpr std::size_t n_fields3 = 3;

    la::Vector h_vec(dof_handler);
    la::Vector ux_vec(dof_handler);
    la::Vector uy_vec(dof_handler);
    fillConstantScalarField(h_vec, dof_handler, mesh, 1.0);
    fillConstantScalarField(ux_vec, dof_handler, mesh, 1.0);
    fillConstantScalarField(uy_vec, dof_handler, mesh, 0.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> h_proj(
        h_vec, fe_space, dof_handler);
    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> ux_proj(
        ux_vec, fe_space, dof_handler);
    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> uy_proj(
        uy_vec, fe_space, dof_handler);

    fe::TestFunction<FeSpaceType, 0, n_fields3> V3(fe_space);

    auto wf =
        fe::inner(fe::make_vec(h_proj, h_proj * ux_proj, h_proj * uy_proj), V3);

    assemble::WeakFormIntegratorSimplexify int_simplexify(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 9, 1> expected = Eigen::Matrix<real_t, 9, 1>::Zero();
    expected(0, 0) = 0.125;
    expected(1, 0) = 0.125;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      int_simplexify.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      const Eigen::MatrixXd computed = int_simplexify.getIntegral(&wf);
      checkCell0AgainstAnalytical(
          3, "3) make_vec(h, h*u_x, h*u_y) . V3 [N=3], F=(1,1,0)", computed,
          expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 4 (N=2, non-constant, quadratic): h = u_x = 1 + phi_1 (linear in x),
  // u_y = 0. The flux x-component is the genuine pointwise product
  //   F_x = h * u_x = (1 + phi_1)^2 = 1 + 2 phi_1 + phi_1^2,
  // so a correct result depends on make_vec forming the quadratic product at
  // each quadrature point (the phi_1^2 self-term projects onto the constant
  // mode). With M_s = (1/16) I_3, phi_0 = 1/2 and |K| = 1/4 on cell 0:
  //   r(0) = int_K F_x phi_0 = 1/8 + int_K phi_1^2 phi_0
  //        = 1/8 + 6 * int_K (x-xc)^2 dK = 1/8 + 6 * (1/192) = 1/8 + 1/32 =
  //        5/32
  //   r(2) = int_K F_x phi_1 = 2 * int_K phi_1^2 = 2 * (1/16) = 1/8
  //   r(4) = int_K F_x phi_2 = 0   (all terms orthogonal / odd in y)
  //   r(1,3,5) = 0   (F_y = h * u_y = 0)
  // Interleaved index = i * 2 + c. Expected [5/32, 0, 1/8, 0, 0, 0].
  // ------------------------------------------------------------------
  {
    la::Vector h_vec(dof_handler);
    la::Vector ux_vec(dof_handler);
    la::Vector uy_vec(dof_handler);
    fillScalarFieldModes(h_vec, dof_handler, mesh, {2.0, 1.0, 0.0});
    fillScalarFieldModes(ux_vec, dof_handler, mesh, {2.0, 1.0, 0.0});
    fillScalarFieldModes(uy_vec, dof_handler, mesh, {0.0, 0.0, 0.0});

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> h_proj(
        h_vec, fe_space, dof_handler);
    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> ux_proj(
        ux_vec, fe_space, dof_handler);
    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> uy_proj(
        uy_vec, fe_space, dof_handler);

    fe::TestFunction<FeSpaceType, 0, dim> V(fe_space);

    auto wf = fe::inner(fe::make_vec(h_proj * ux_proj, h_proj * uy_proj), V);

    assemble::WeakFormIntegratorSimplexify int_simplexify(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 6, 1> expected = Eigen::Matrix<real_t, 6, 1>::Zero();
    expected(0, 0) = 5.0 / 32.0;
    expected(2, 0) = 1.0 / 8.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      int_simplexify.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      const Eigen::MatrixXd computed = int_simplexify.getIntegral(&wf);
      checkCell0AgainstAnalytical(
          4, "4) make_vec(h*u_x, h*u_y) . V, h=u_x=1+phi_1 -> F_x=(1+phi_1)^2",
          computed, expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 5 (N=2, non-constant, mixed directions): h = 1 + phi_1 (linear in x),
  // u_x = 1 + phi_2 (linear in y), u_y = 0. The flux x-component is
  //   F_x = h * u_x = (1 + phi_1)(1 + phi_2) = 1 + phi_1 + phi_2 + phi_1 phi_2.
  // The cross term phi_1 phi_2 is orthogonal to every P1 mode, so on cell 0:
  //   r(0) = int_K F_x phi_0 = 1/8
  //   r(2) = int_K F_x phi_1 = int_K phi_1^2 = 1/16
  //   r(4) = int_K F_x phi_2 = int_K phi_2^2 = 1/16
  //   r(1,3,5) = 0   (F_y = 0)
  // Expected [1/8, 0, 1/16, 0, 1/16, 0]. Exercises both x- and y-linear modes.
  // ------------------------------------------------------------------
  {
    la::Vector h_vec(dof_handler);
    la::Vector ux_vec(dof_handler);
    la::Vector uy_vec(dof_handler);
    fillScalarFieldModes(h_vec, dof_handler, mesh, {2.0, 1.0, 0.0});
    fillScalarFieldModes(ux_vec, dof_handler, mesh, {2.0, 0.0, 1.0});
    fillScalarFieldModes(uy_vec, dof_handler, mesh, {0.0, 0.0, 0.0});

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> h_proj(
        h_vec, fe_space, dof_handler);
    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> ux_proj(
        ux_vec, fe_space, dof_handler);
    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> uy_proj(
        uy_vec, fe_space, dof_handler);

    fe::TestFunction<FeSpaceType, 0, dim> V(fe_space);

    auto wf = fe::inner(fe::make_vec(h_proj * ux_proj, h_proj * uy_proj), V);

    assemble::WeakFormIntegratorSimplexify int_simplexify(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 6, 1> expected = Eigen::Matrix<real_t, 6, 1>::Zero();
    expected(0, 0) = 1.0 / 8.0;
    expected(2, 0) = 1.0 / 16.0;
    expected(4, 0) = 1.0 / 16.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      int_simplexify.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      const Eigen::MatrixXd computed = int_simplexify.getIntegral(&wf);
      checkCell0AgainstAnalytical(
          5, "5) make_vec(h*u_x, h*u_y) . V, h=1+phi_1 u_x=1+phi_2 (mixed)",
          computed, expected, tol);
    }
  }

  printFinalCheckSummary();
}

TEST(NonlinearExpressionTest, Rectangular2x2Mesh_P1) {
  constexpr index_t dg_order = 1;
  const auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {2, 2}, false);

  std::cout << "Testing nonlinear DG expressions (make_vec):\n";
  std::cout << "  1) make_vec(h*u_x, h*u_y) . V    [N=2], h=2 u=(1,0)\n";
  std::cout << "  2) make_vec(h*u_x, h*u_y) . V    [N=2], h=1 u=(0,1)\n";
  std::cout << "  3) make_vec(h, h*u_x, h*u_y) . V3 [N=3], h=1 u=(1,0)\n";
  std::cout << "  4) make_vec(h*u_x, h*u_y) . V    [N=2], h=u_x=1+phi_1 "
               "(quadratic)\n";
  std::cout << "  5) make_vec(h*u_x, h*u_y) . V    [N=2], h=1+phi_1 "
               "u_x=1+phi_2 (mixed)\n";

  runMakeVecProbe(mesh, dg_order);

  int total_fail = 0;
  for (const auto& [_, s] : g_test_summary) {
    total_fail += s.fail;
  }
  EXPECT_EQ(total_fail, 0) << "Analytical checks failed: " << total_fail;
}

// Tests 6-10: spatial_component of grad_proj and vorticity forms.
void runSpatialGradAndVorticityTests(
    const MeshType& mesh,
    CellManagerType& cell_manager,
    const DofHandlerType& dof_handler,
    const FeSpaceType& fe_space) {
  constexpr real_t tol = 1e-12;
  const real_t s3 = std::sqrt(3.0);

  // ------------------------------------------------------------------
  // Test 6 (grad x-component): spatial_component<0>(grad_proj(u_h)) . v
  //   u_h = 1 + phi_1  (modal DOFs {2, 1, 0}).
  //   grad(u_h) = 1*(2*sqrt(3), 0) = (2*sqrt(3), 0) -- constant on cell.
  //   spatial_component<0> = 2*sqrt(3) at every quadrature point.
  //   r(i=0) = int_K 2*sqrt(3) * phi_0 dK = 2*sqrt(3)*(1/2)*(1/4) = sqrt(3)/4.
  //   r(i=1,2) = 0  (phi_1, phi_2 are mean-zero over cell).
  // Expected [sqrt(3)/4, 0, 0].
  // ------------------------------------------------------------------
  {
    la::Vector u_vec(dof_handler);
    fillScalarFieldModes(u_vec, dof_handler, mesh, {2.0, 1.0, 0.0});

    auto grad_u = fe::grad_proj(u_vec, fe_space, dof_handler);
    fe::TestFunction<FeSpaceType, 0, 1> v(fe_space);
    auto wf = fe::inner(fe::spatial_component<0>(grad_u), v);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 3, 1> expected = Eigen::Matrix<real_t, 3, 1>::Zero();
    expected(0) = s3 / 4.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          6,
          "6) spatial_component<0>(grad_proj(u)) . v, u=1+phi_1 -> d_x "
          "u=2sqrt(3)",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 7 (grad y-component): spatial_component<1>(grad_proj(u_h)) . v
  //   u_h = 1 + phi_2  (modal DOFs {2, 0, 1}).
  //   grad(u_h) = 1*(0, 2*sqrt(3)) = (0, 2*sqrt(3)) -- constant on cell.
  //   spatial_component<1> = 2*sqrt(3) at every quadrature point.
  //   r(i=0) = 2*sqrt(3)*(1/2)*(1/4) = sqrt(3)/4.
  //   r(i=1,2) = 0.
  // Expected [sqrt(3)/4, 0, 0]. Same value as Test 6; tests the y-path.
  // ------------------------------------------------------------------
  {
    la::Vector u_vec(dof_handler);
    fillScalarFieldModes(u_vec, dof_handler, mesh, {2.0, 0.0, 1.0});

    auto grad_u = fe::grad_proj(u_vec, fe_space, dof_handler);
    fe::TestFunction<FeSpaceType, 0, 1> v(fe_space);
    auto wf = fe::inner(fe::spatial_component<1>(grad_u), v);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 3, 1> expected = Eigen::Matrix<real_t, 3, 1>::Zero();
    expected(0) = s3 / 4.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          7,
          "7) spatial_component<1>(grad_proj(u)) . v, u=1+phi_2 -> d_y "
          "u=2sqrt(3)",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 8 (positive vorticity): zeta = d_x(v) - d_y(u) with
  //   v_h = 1 + phi_1  (DOFs {2,1,0}) -> d_x v = 2*sqrt(3),
  //   u_h = 1          (DOFs {2,0,0}) -> d_y u = 0.
  //   zeta = 2*sqrt(3) everywhere.
  //   r(0) = sqrt(3)/4,  r(1,2) = 0.
  // Expected [sqrt(3)/4, 0, 0].
  // ------------------------------------------------------------------
  {
    la::Vector u_vec(dof_handler);
    la::Vector v_vec(dof_handler);
    fillScalarFieldModes(u_vec, dof_handler, mesh, {2.0, 0.0, 0.0});
    fillScalarFieldModes(v_vec, dof_handler, mesh, {2.0, 1.0, 0.0});

    auto grad_u = fe::grad_proj(u_vec, fe_space, dof_handler);
    auto grad_v = fe::grad_proj(v_vec, fe_space, dof_handler);
    fe::TestFunction<FeSpaceType, 0, 1> phi(fe_space);
    auto wf = fe::inner(
        fe::spatial_component<0>(grad_v) - fe::spatial_component<1>(grad_u),
        phi);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 3, 1> expected = Eigen::Matrix<real_t, 3, 1>::Zero();
    expected(0) = s3 / 4.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          8, "8) vorticity d_x(v)-d_y(u), v=1+phi_1 u=1 -> zeta=2sqrt(3)",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 9 (negative vorticity): zeta = d_x(v) - d_y(u) with
  //   v_h = 0          (DOFs {0,0,0}) -> d_x v = 0,
  //   u_h = 1 + phi_2  (DOFs {2,0,1}) -> d_y u = 2*sqrt(3).
  //   zeta = 0 - 2*sqrt(3) = -2*sqrt(3) everywhere.
  //   r(0) = -sqrt(3)/4,  r(1,2) = 0.
  // Expected [-sqrt(3)/4, 0, 0]. Tests correct sign of the d_y(u) term.
  // ------------------------------------------------------------------
  {
    la::Vector u_vec(dof_handler);
    la::Vector v_vec(dof_handler);
    fillScalarFieldModes(u_vec, dof_handler, mesh, {2.0, 0.0, 1.0});
    fillScalarFieldModes(v_vec, dof_handler, mesh, {0.0, 0.0, 0.0});

    auto grad_u = fe::grad_proj(u_vec, fe_space, dof_handler);
    auto grad_v = fe::grad_proj(v_vec, fe_space, dof_handler);
    fe::TestFunction<FeSpaceType, 0, 1> phi(fe_space);
    auto wf = fe::inner(
        fe::spatial_component<0>(grad_v) - fe::spatial_component<1>(grad_u),
        phi);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 3, 1> expected = Eigen::Matrix<real_t, 3, 1>::Zero();
    expected(0) = -s3 / 4.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          9, "9) vorticity d_x(v)-d_y(u), v=0 u=1+phi_2 -> zeta=-2sqrt(3)",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 10 (zero vorticity cancellation): zeta = d_x(v) - d_y(u) with
  //   v_h = 1 + phi_1  (DOFs {2,1,0}) -> d_x v = 2*sqrt(3),
  //   u_h = 1 + phi_2  (DOFs {2,0,1}) -> d_y u = 2*sqrt(3).
  //   zeta = 2*sqrt(3) - 2*sqrt(3) = 0 everywhere.
  // Expected [0, 0, 0]. Tests that the two components cancel correctly;
  // a wrong sign on either term would give +/-sqrt(3)/2 at r(0).
  // ------------------------------------------------------------------
  {
    la::Vector u_vec(dof_handler);
    la::Vector v_vec(dof_handler);
    fillScalarFieldModes(u_vec, dof_handler, mesh, {2.0, 0.0, 1.0});
    fillScalarFieldModes(v_vec, dof_handler, mesh, {2.0, 1.0, 0.0});

    auto grad_u = fe::grad_proj(u_vec, fe_space, dof_handler);
    auto grad_v = fe::grad_proj(v_vec, fe_space, dof_handler);
    fe::TestFunction<FeSpaceType, 0, 1> phi(fe_space);
    auto wf = fe::inner(
        fe::spatial_component<0>(grad_v) - fe::spatial_component<1>(grad_u),
        phi);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 3, 1> expected = Eigen::Matrix<real_t, 3, 1>::Zero();

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          10,
          "10) vorticity d_x(v)-d_y(u), v=1+phi_1 u=1+phi_2 -> zeta=0 "
          "(cancel)",
          integrator.getIntegral(&wf), expected, tol);
    }
  }
}

// Tests 11-14: perp, KE gradient, and spatial_component on test gradients.
void runPerpKEAndTestGradTests(
    const MeshType& mesh,
    CellManagerType& cell_manager,
    const DofHandlerType& dof_handler,
    const FeSpaceType& fe_space) {
  constexpr real_t tol = 1e-12;
  const real_t s3 = std::sqrt(3.0);

  // ------------------------------------------------------------------
  // Test 11 (perp): perp(grad_proj(u_h)) . 2-vector V.
  //   u_h = 1 + phi_1  (DOFs {2,1,0}) -> grad(u_h) = (2*sqrt(3), 0).
  //   perp([a,b]) = [-b, a], so perp(grad_u) = [0, 2*sqrt(3)].
  //   Interleaved index = i*2 + c:
  //     r(0) = int_K 0  * phi_0 dK = 0               (comp 0 is zero)
  //     r(1) = int_K 2*sqrt(3) * phi_0 dK = sqrt(3)/4  (comp 1)
  //     r(2..5) = 0.
  // Expected [0, sqrt(3)/4, 0, 0, 0, 0].
  // ------------------------------------------------------------------
  {
    la::Vector u_vec(dof_handler);
    fillScalarFieldModes(u_vec, dof_handler, mesh, {2.0, 1.0, 0.0});

    auto grad_u = fe::grad_proj(u_vec, fe_space, dof_handler);
    fe::TestFunction<FeSpaceType, 0, dim> V(fe_space);
    auto wf = fe::inner(fe::perp(grad_u), V);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 6, 1> expected = Eigen::Matrix<real_t, 6, 1>::Zero();
    expected(1) = s3 / 4.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          11, "11) perp(grad_proj(u)) . V, u=1+phi_1 -> perp=(0,2sqrt(3))",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 12 (grad of projected KE = u_h^2 + v_h^2):
  //   u_h = 1 + phi_1  (DOFs {2,1,0}), v_h = 1 + phi_2  (DOFs {2,0,1}).
  //   KE = u_h^2 + v_h^2 = 2 + 2*phi_1 + 2*phi_2 + phi_1^2 + phi_2^2.
  //   L2 projection onto P1 (M_s = (1/16)*I_3, phi_0 = 1/2):
  //     c_0 = 16 * (1/2)*[2*(1/4) + 1/16 + 1/16] = 5
  //     c_1 = 16 * 2*int_K phi_1^2 dK = 16*(1/8) = 2
  //     c_2 = 2   (by symmetry with c_1)
  //   grad(ke_h) = 2*(2*sqrt(3),0) + 2*(0,2*sqrt(3)) = (4*sqrt(3), 4*sqrt(3)).
  //   inner(grad_proj(ke_vec), V) with 2D test function V (interleaved):
  //     r(0) = int_K 4*sqrt(3)*phi_0 dK = 4*sqrt(3)*(1/2)*(1/4) = sqrt(3)/2
  //     r(1) = sqrt(3)/2   (y-component, same value by symmetry)
  //     r(2..5) = 0.
  //   Both gradient components are nonzero: this is the key difference from
  //   Tests 6 and 7 (gradient of a projected quadratic field).
  // Expected [sqrt(3)/2, sqrt(3)/2, 0, 0, 0, 0].
  // ------------------------------------------------------------------
  {
    la::Vector ke_vec(dof_handler);
    fillScalarFieldModes(ke_vec, dof_handler, mesh, {5.0, 2.0, 2.0});

    auto grad_ke = fe::grad_proj(ke_vec, fe_space, dof_handler);
    fe::TestFunction<FeSpaceType, 0, dim> V(fe_space);
    auto wf = fe::inner(grad_ke, V);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 6, 1> expected = Eigen::Matrix<real_t, 6, 1>::Zero();
    expected(0) = s3 / 2.0;
    expected(1) = s3 / 2.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          12,
          "12) grad_proj(L2_proj(u^2+v^2)) . V, both components = sqrt(3)/2",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 13 (spatial_component on a TEST gradient, x-direction):
  //   wf = c * spatial_component<0>(grad(phi)),  c = 1,  phi scalar test.
  //   Unlike Tests 6-12 (which take spatial_component of a coefficient
  //   grad_proj), here spatial_component wraps grad of a TEST function -- the
  //   path enabled by relaxing the IsNothing restriction on
  //   FeExpressionSpatialComponent.
  //   r(i) = int_K 1 * [grad(phi_i)]_x dK:
  //     i=0 (const mode):    d_x(phi_0) = 0          -> 0
  //     i=1 (x-linear mode): d_x(phi_1) = 2*sqrt(3)  -> 2*sqrt(3)*|K| =
  //     sqrt(3)/2 i=2 (y-linear mode): d_x(phi_2) = 0          -> 0
  // Expected [0, sqrt(3)/2, 0].
  // ------------------------------------------------------------------
  {
    la::Vector c_vec(dof_handler);
    fillConstantScalarField(c_vec, dof_handler, mesh, 1.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> c_proj(
        c_vec, fe_space, dof_handler);
    fe::TestFunction<FeSpaceType, 0, 1> phi(fe_space);
    auto wf = c_proj * fe::spatial_component<0>(fe::grad(phi));

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 3, 1> expected = Eigen::Matrix<real_t, 3, 1>::Zero();
    expected(1) = s3 / 2.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          13, "13) c * spatial_component<0>(grad(phi)), d_x test -> sqrt(3)/2",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 14 (spatial_component on a TEST gradient, y-direction):
  //   wf = c * spatial_component<1>(grad(phi)),  c = 1,  phi scalar test.
  //   The companion of Test 13 for the y-direction.
  //   r(i) = int_K 1 * [grad(phi_i)]_y dK:
  //     i=0: d_y(phi_0) = 0          -> 0
  //     i=1: d_y(phi_1) = 0          -> 0
  //     i=2: d_y(phi_2) = 2*sqrt(3)  -> 2*sqrt(3)*|K| = sqrt(3)/2
  // Expected [0, 0, sqrt(3)/2].
  // ------------------------------------------------------------------
  {
    la::Vector c_vec(dof_handler);
    fillConstantScalarField(c_vec, dof_handler, mesh, 1.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> c_proj(
        c_vec, fe_space, dof_handler);
    fe::TestFunction<FeSpaceType, 0, 1> phi(fe_space);
    auto wf = c_proj * fe::spatial_component<1>(fe::grad(phi));

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 3, 1> expected = Eigen::Matrix<real_t, 3, 1>::Zero();
    expected(2) = s3 / 2.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          14, "14) c * spatial_component<1>(grad(phi)), d_y test -> sqrt(3)/2",
          integrator.getIntegral(&wf), expected, tol);
    }
  }
}

// Tests 15-17: curl scalar (with constant offset) times a projection.
void runCurlScalarTests(
    const MeshType& mesh,
    CellManagerType& cell_manager,
    const DofHandlerType& dof_handler,
    const FeSpaceType& fe_space) {
  constexpr real_t tol = 1e-12;
  const real_t s3 = std::sqrt(3.0);

  // ------------------------------------------------------------------
  // Test 15 (2D curl scalar + constant, times a projection):
  //   wf = (curl(p,q) + k) * proj(q) * phi,  where the 2D curl scalar is
  //   curl(p,q) = spatial_component<0>(grad_proj(q))
  //             - spatial_component<1>(grad_proj(p)) = d_x q - d_y p.
  //   With p = 0, q = 1 (constant): d_x q = d_y p = 0, so curl = 0 and the
  //   coefficient is just k.  With k = 2:  wf = 2 * 1 * phi = 2 * phi.
  //   r(i) = int_K 2 * phi_i dK:
  //     i=0: 2 * int_K phi_0 dK = 2 * (1/2)*(1/4) = 1/4
  //     i=1,2: 0  (phi_1, phi_2 mean-zero)
  //   Constant-field limit: the projected-gradient curl vanishes, leaving k.
  // Expected [1/4, 0, 0].
  // ------------------------------------------------------------------
  {
    la::Vector p_vec(dof_handler);
    la::Vector q_vec(dof_handler);
    fillConstantScalarField(p_vec, dof_handler, mesh, 0.0);
    fillConstantScalarField(q_vec, dof_handler, mesh, 1.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> q_proj(
        q_vec, fe_space, dof_handler);
    auto grad_p = fe::grad_proj(p_vec, fe_space, dof_handler);
    auto grad_q = fe::grad_proj(q_vec, fe_space, dof_handler);
    auto curl =
        fe::spatial_component<0>(grad_q) - fe::spatial_component<1>(grad_p);
    const fe::FeExpressionConstant<dim> k_const(2.0);
    auto coeff = curl + k_const;

    fe::TestFunction<FeSpaceType, 0, 1> phi(fe_space);
    auto wf = (coeff * q_proj) * phi;

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 3, 1> expected = Eigen::Matrix<real_t, 3, 1>::Zero();
    expected(0) = 0.25;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          15, "15) (curl(p,q)+k)*proj(q)*phi, p=0 q=1 k=2 -> [1/4,0,0]",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 16 (negated curl scalar + constant, times a projection):
  //   wf = -(curl(p,q) + k) * proj(p) * phi.
  //   With p = 1, q = 0 (constant): curl = 0, coefficient = k = 2.
  //   wf = -2 * 1 * phi = -2 * phi.
  //   r(0) = -2 * int_K phi_0 dK = -1/4,  r(1,2) = 0.
  //   Companion of Test 15 with the opposite sign and the other field.
  // Expected [-1/4, 0, 0].
  // ------------------------------------------------------------------
  {
    la::Vector p_vec(dof_handler);
    la::Vector q_vec(dof_handler);
    fillConstantScalarField(p_vec, dof_handler, mesh, 1.0);
    fillConstantScalarField(q_vec, dof_handler, mesh, 0.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> p_proj(
        p_vec, fe_space, dof_handler);
    auto grad_p = fe::grad_proj(p_vec, fe_space, dof_handler);
    auto grad_q = fe::grad_proj(q_vec, fe_space, dof_handler);
    auto curl =
        fe::spatial_component<0>(grad_q) - fe::spatial_component<1>(grad_p);
    const fe::FeExpressionConstant<dim> k_const(2.0);
    auto coeff = curl + k_const;

    fe::TestFunction<FeSpaceType, 0, 1> phi(fe_space);
    auto wf = -(coeff * p_proj) * phi;

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 3, 1> expected = Eigen::Matrix<real_t, 3, 1>::Zero();
    expected(0) = -0.25;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          16, "16) -(curl(p,q)+k)*proj(p)*phi, p=1 q=0 k=2 -> [-1/4,0,0]",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 17 (nonzero curl times a non-constant projection):
  //   wf = curl(p,q) * proj(q) * phi  (k = 0 to isolate the curl).
  //   q = 1 + phi_1  (DOFs {2,1,0}) -> d_x q = 2*sqrt(3); p = 0 -> d_y p = 0.
  //   curl = 2*sqrt(3) (constant on the cell); proj(q) = 1 + phi_1 (varies).
  //   wf = 2*sqrt(3) * (1 + phi_1) * phi_i.
  //   r(i) = 2*sqrt(3) * [int_K phi_i dK + int_K phi_1 phi_i dK]:
  //     i=0: 2*sqrt(3) * [1/8 + 0]    = sqrt(3)/4
  //     i=1: 2*sqrt(3) * [0   + 1/16] = sqrt(3)/8   (int_K phi_1^2 = 1/16)
  //     i=2: 2*sqrt(3) * [0   + 0]    = 0
  //   Exercises a nonzero curl AND a non-constant projected factor together.
  // Expected [sqrt(3)/4, sqrt(3)/8, 0].
  // ------------------------------------------------------------------
  {
    la::Vector p_vec(dof_handler);
    la::Vector q_vec(dof_handler);
    fillConstantScalarField(p_vec, dof_handler, mesh, 0.0);
    fillScalarFieldModes(q_vec, dof_handler, mesh, {2.0, 1.0, 0.0});

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> q_proj(
        q_vec, fe_space, dof_handler);
    auto grad_p = fe::grad_proj(p_vec, fe_space, dof_handler);
    auto grad_q = fe::grad_proj(q_vec, fe_space, dof_handler);
    auto curl =
        fe::spatial_component<0>(grad_q) - fe::spatial_component<1>(grad_p);
    const fe::FeExpressionConstant<dim> k_const(0.0);
    auto coeff = curl + k_const;

    fe::TestFunction<FeSpaceType, 0, 1> phi(fe_space);
    auto wf = (coeff * q_proj) * phi;

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 3, 1> expected = Eigen::Matrix<real_t, 3, 1>::Zero();
    expected(0) = s3 / 4.0;
    expected(1) = s3 / 8.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          17, "17) curl(p,q)*proj(q)*phi, q=1+phi_1 -> [sqrt(3)/4,sqrt(3)/8,0]",
          integrator.getIntegral(&wf), expected, tol);
    }
  }
}

// Tests 18-22: field_component (N=2 and N=3) and per-neighbor face RHS.
void runFieldComponentAndFaceTests(
    const MeshType& mesh,
    CellManagerType& cell_manager,
    const DofHandlerType& dof_handler,
    const FeSpaceType& fe_space) {
  constexpr real_t tol = 1e-12;

  // ------------------------------------------------------------------
  // Test 18 (field_component, constant coeff, N=2): block-diagonal write of a
  //   scalar coefficient into every field of a vector test function.
  //   wf = c * field_component(V),  c = 1,  V = TestFunction<FS, 0, 2>.
  //   field_component(V) selects test block I = d at each rhs iteration, so the
  //   scalar form int_K c * phi_i is written into BOTH field blocks d in {0,1}
  //   (equivalently inner(make_vec(c, c), V)). The k_index range of V is
  //   forwarded so nblocks = 2 and the loop reaches block 1 -- the property
  //   that distinguishes field_component from a scalar test function.
  //   Interleaved index = i*2 + d:
  //     i=0: int_K c phi_0 = 1/8  -> r(0)=r(1)=1/8
  //     i=1,2: 0
  // Expected [1/8, 1/8, 0, 0, 0, 0].
  // ------------------------------------------------------------------
  {
    la::Vector c_vec(dof_handler);
    fillConstantScalarField(c_vec, dof_handler, mesh, 1.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> c_proj(
        c_vec, fe_space, dof_handler);
    fe::TestFunction<FeSpaceType, 0, dim> V(fe_space);
    auto wf = c_proj * fe::field_component(V);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 6, 1> expected = Eigen::Matrix<real_t, 6, 1>::Zero();
    expected(0) = 1.0 / 8.0;
    expected(1) = 1.0 / 8.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          18, "18) c * field_component(V) [N=2], c=1 -> [1/8,1/8,0,0,0,0]",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 19 (field_component, non-constant coeff, N=2): same block-diagonal
  //   write with a spatially varying coefficient, so the linear mode survives.
  //   wf = q * field_component(V),  q = 1 + phi_1 (DOFs {2,1,0}), N = 2.
  //   r(i,d) = int_K (1 + phi_1) phi_i, identical across blocks d in {0,1}:
  //     i=0: int_K (1+phi_1) phi_0 = 1/8 + 0    = 1/8
  //     i=1: int_K (1+phi_1) phi_1 = 0   + 1/16 = 1/16
  //     i=2: 0
  //   Interleaved index = i*2 + d.
  // Expected [1/8, 1/8, 1/16, 1/16, 0, 0].
  // ------------------------------------------------------------------
  {
    la::Vector q_vec(dof_handler);
    fillScalarFieldModes(q_vec, dof_handler, mesh, {2.0, 1.0, 0.0});

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> q_proj(
        q_vec, fe_space, dof_handler);
    fe::TestFunction<FeSpaceType, 0, dim> V(fe_space);
    auto wf = q_proj * fe::field_component(V);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 6, 1> expected = Eigen::Matrix<real_t, 6, 1>::Zero();
    expected(0) = 1.0 / 8.0;
    expected(1) = 1.0 / 8.0;
    expected(2) = 1.0 / 16.0;
    expected(3) = 1.0 / 16.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          19,
          "19) q * field_component(V) [N=2], q=1+phi_1 -> "
          "[1/8,1/8,1/16,1/16,0,0]",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Test 20 (field_component, N=3): confirms the forwarded k_index range gives
  //   nblocks = 3, so the rhs loop reaches all three field blocks.
  //   wf = c * field_component(V3), c = 1, V3 = TestFunction<FS, 0, 3>.
  //   r(i,d) = int_K c phi_i for d in {0,1,2}; interleaved index = i*3 + d:
  //     i=0: 1/8 -> r(0)=r(1)=r(2)=1/8
  //     i=1,2: 0
  // Expected [1/8, 1/8, 1/8, 0, 0, 0, 0, 0, 0] (size 9).
  // ------------------------------------------------------------------
  {
    constexpr std::size_t n_fields3 = 3;
    la::Vector c_vec(dof_handler);
    fillConstantScalarField(c_vec, dof_handler, mesh, 1.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> c_proj(
        c_vec, fe_space, dof_handler);
    fe::TestFunction<FeSpaceType, 0, n_fields3> V3(fe_space);
    auto wf = c_proj * fe::field_component(V3);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf));

    Eigen::Matrix<real_t, 9, 1> expected = Eigen::Matrix<real_t, 9, 1>::Zero();
    expected(0) = 1.0 / 8.0;
    expected(1) = 1.0 / 8.0;
    expected(2) = 1.0 / 8.0;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      checkCell0AgainstAnalytical(
          20,
          "20) c * field_component(V3) [N=3], c=1 -> three equal blocks 1/8",
          integrator.getIntegral(&wf), expected, tol);
    }
  }

  // ------------------------------------------------------------------
  // Tests 21-22: face neigh rhs -- per-neighbor storage correctness.
  //   Weak form: wf_face_neigh = c_proj * neigh(phi),  c = 1.
  //   c_proj * neigh(phi) is a LINEAR (rhs) face form whose test function
  //   is evaluated on the NEIGHBOR cell (sets UpdateNeighborValues).
  //
  //   Mesh topology: a 2x2 periodic quad mesh on [0,1]^2 gives each cell
  //   exactly 2 distinct dual-map neighbors (left/right faces share one
  //   neighbor, top/bottom faces share another via periodic wrapping).
  //   getDualMap()[0].size() == 2, so the loop produces tests 21 and 22.
  //
  //   Analytical value (constant mode, ni=0 and ni=1):
  //     int_face 1 * phi_0^neigh dS = (1/2) * face_length = (1/2) * 0.5 = 0.25.
  //   This is the same for both neighbors because c=1, phi_0=1/2, and all
  //   faces are equal length in this uniform mesh.
  //
  //   The old flat-buffer bug: all faces accumulated into the single slot ni=0
  //   (each face contributes 0.25, so ni=0 read back 0.5 -- total over both
  //   faces), and ni=1 was uninitialized garbage.  The fix allocates a
  //   per-neighbor slice so ni=0 and ni=1 each read back exactly 0.25.
  //
  //   Only the constant mode (row index 0) is asserted; the linear modes
  //   (rows 1-2) vary by face orientation and are not the focus here.
  // ------------------------------------------------------------------
  {
    la::Vector c_vec(dof_handler);
    fillConstantScalarField(c_vec, dof_handler, mesh, 1.0);

    fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType> c_proj(
        c_vec, fe_space, dof_handler);
    fe::TestFunction<FeSpaceType, 0, 1> phi(fe_space);

    auto wf_vol = c_proj * phi;
    auto wf_face_neigh = c_proj * fe::neigh(phi);

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf_vol), std::tuple(&wf_face_neigh));

    // constant-mode reference: int_face phi_0^neigh dS = 0.5 * 0.5 = 0.25
    Eigen::Matrix<real_t, 3, 1> expected_ni =
        Eigen::Matrix<real_t, 3, 1>::Zero();
    expected_ni(0) = 0.25;

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      if (cell_id != 0) {
        continue;
      }
      const index_t n_neigh = static_cast<index_t>(mesh.getDualMap()[0].size());
      for (index_t ni = 0; ni < n_neigh; ++ni) {
        const Eigen::MatrixXd computed_ni =
            integrator.getIntegral(&wf_face_neigh, static_cast<int32_t>(ni));
        // extract constant-mode row only; higher modes vary by face and are
        // not checked
        Eigen::Matrix<real_t, 3, 1> computed_mode0 =
            Eigen::Matrix<real_t, 3, 1>::Zero();
        computed_mode0(0) = computed_ni(0, 0);
        checkCell0AgainstAnalytical(
            20 + ni + 1,
            "2" + std::to_string(ni + 1) + ") c*neigh(phi) face rhs, ni=" +
                std::to_string(ni) + " const-mode slot = 0.25",
            computed_mode0, expected_ni, tol);
      }
    }
  }

  printFinalCheckSummary();
}

void runGradProjProbe(const MeshType& mesh, std::size_t order) {
  g_test_summary.clear();

  FeSpaceType fe_space(order);
  CellManagerType cell_manager(mesh, fe_space);
  DofHandlerType dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  std::cout << "\n=== grad_proj / component / perp on mesh, P" << order
            << " ===\n";
  std::cout << "Cells: " << mesh.numCells()
            << ", Total scalar DOFs: " << dof_handler.ndofs() << "\n";
  std::cout << "\nP1 modal basis physical gradients on cell 0 = [0,0.5]^2:\n";
  std::cout << "  grad(phi_0) = (0, 0)\n";
  std::cout << "  grad(phi_1) = (2*sqrt(3), 0)   [x-linear mode]\n";
  std::cout << "  grad(phi_2) = (0, 2*sqrt(3))   [y-linear mode]\n";
  std::cout << "For field u_h with modal DOFs {c0, c1, c2}:\n";
  std::cout << "  grad(u_h) = c1*(2*sqrt(3),0) + c2*(0,2*sqrt(3))\n";

  runSpatialGradAndVorticityTests(mesh, cell_manager, dof_handler, fe_space);
  runPerpKEAndTestGradTests(mesh, cell_manager, dof_handler, fe_space);
  runCurlScalarTests(mesh, cell_manager, dof_handler, fe_space);
  runFieldComponentAndFaceTests(mesh, cell_manager, dof_handler, fe_space);
}

TEST(GradProjExpressionsTest, Rectangular2x2Mesh_P1) {
  constexpr index_t dg_order = 1;
  const auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {2, 2}, false);

  std::cout << "Testing grad_proj / spatial_component<K> / perp expressions:\n";
  std::cout
      << "  6) spatial_component<0>(grad_proj(u)) . v  [d_x u, u=1+phi_1]\n";
  std::cout
      << "  7) spatial_component<1>(grad_proj(u)) . v  [d_y u, u=1+phi_2]\n";
  std::cout << "  8) d_x(v) - d_y(u) . phi  [vorticity > 0]\n";
  std::cout << "  9) d_x(v) - d_y(u) . phi  [vorticity < 0, sign check]\n";
  std::cout << " 10) d_x(v) - d_y(u) . phi  [vorticity = 0, cancellation]\n";
  std::cout << " 11) perp(grad_proj(u)) . V  [90-deg rotation of gradient]\n";
  std::cout << " 12) grad_proj(L2_proj(u^2+v^2)) . V  [both components "
               "nonzero, KE gradient]\n";
  std::cout << " 13) c * spatial_component<0>(grad(phi))  [d_x of a test fn]\n";
  std::cout << " 14) c * spatial_component<1>(grad(phi))  [d_y of a test fn]\n";
  std::cout << " 15) (curl(p,q)+k)*proj(q)*phi  [const fields -> k only]\n";
  std::cout << " 16) -(curl(p,q)+k)*proj(p)*phi  [negated, other field]\n";
  std::cout << " 17) curl(p,q)*proj(q)*phi  [nonzero curl, varying proj]\n";
  std::cout << " 18) c * field_component(V)   [N=2, block-diagonal write]\n";
  std::cout << " 19) q * field_component(V)   [N=2, varying coeff]\n";
  std::cout << " 20) c * field_component(V3)  [N=3, block-count propagation]\n";
  std::cout
      << " 21-22) c * neigh(phi) face rhs, ni=0,1  [per-neigh slot = 0.25]\n";

  runGradProjProbe(mesh, dg_order);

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
