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
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/utils/io.hpp"

namespace vulpes {
using real_t = double;
using index_t = int32_t;
constexpr std::size_t dim = 2;

namespace {
std::set<int> g_enabled_tests;

enum class CheckOutcome {
  Pass,
  PassApprox,
  FailMismatch,
  FailTransposed,
  FailSignFlip,
};

struct TestSummary {
  std::string label;
  int total_checks = 0;
  int pass = 0;
  int pass_approx = 0;
  int fail_mismatch = 0;
  int fail_transposed = 0;
  int fail_sign_flip = 0;
};

std::map<int, TestSummary> g_test_summary;

void recordCheckResult(
    int test_id, const std::string& weak_form_label, CheckOutcome outcome) {
  if (test_id < 0) {
    return;
  }
  auto& entry = g_test_summary[test_id];
  if (entry.label.empty()) {
    entry.label = weak_form_label;
  }
  ++entry.total_checks;
  switch (outcome) {
    case CheckOutcome::Pass:
      ++entry.pass;
      break;
    case CheckOutcome::PassApprox:
      ++entry.pass_approx;
      break;
    case CheckOutcome::FailMismatch:
      ++entry.fail_mismatch;
      break;
    case CheckOutcome::FailTransposed:
      ++entry.fail_transposed;
      break;
    case CheckOutcome::FailSignFlip:
      ++entry.fail_sign_flip;
      break;
  }
}

void printFinalCheckSummary() {
  std::cout << "\n=== Analytic Check Summary ===\n";
  if (g_test_summary.empty()) {
    std::cout << "No analytic checks were recorded.\n\n";
    return;
  }

  std::vector<int> passed_tests;
  std::vector<int> failed_tests;
  std::vector<int> transpose_fail_tests;
  std::vector<int> sign_flip_fail_tests;
  std::vector<int> mismatch_fail_tests;

  for (const auto& [test_id, s] : g_test_summary) {
    const bool has_failures =
        (s.fail_mismatch + s.fail_transposed + s.fail_sign_flip) > 0;
    if (has_failures) {
      failed_tests.push_back(test_id);
    } else {
      passed_tests.push_back(test_id);
    }
    if (s.fail_transposed > 0) {
      transpose_fail_tests.push_back(test_id);
    }
    if (s.fail_sign_flip > 0) {
      sign_flip_fail_tests.push_back(test_id);
    }
    if (s.fail_mismatch > 0) {
      mismatch_fail_tests.push_back(test_id);
    }

    std::cout << "- " << s.label << " : " << (has_failures ? "FAIL" : "PASS")
              << " (pass " << s.pass;
    if (s.pass_approx > 0) {
      std::cout << ", pass_approx " << s.pass_approx;
    }
    std::cout << "/" << s.total_checks << ")";
    if (has_failures) {
      std::cout << " [transpose=" << s.fail_transposed
                << ", sign_flip=" << s.fail_sign_flip
                << ", mismatch=" << s.fail_mismatch << "]";
    }
    std::cout << "\n";
  }

  auto print_id_list = [](const std::string& title,
                          const std::vector<int>& ids) {
    std::cout << title;
    if (ids.empty()) {
      std::cout << "none\n";
      return;
    }
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (i != 0) {
        std::cout << ", ";
      }
      std::cout << ids[i];
    }
    std::cout << "\n";
  };

  print_id_list("\n\nPassed tests: ", passed_tests);
  print_id_list("Failed tests: ", failed_tests);
  print_id_list("Failed by transpose: ", transpose_fail_tests);
  print_id_list("Failed by sign flip: ", sign_flip_fail_tests);
  print_id_list("Failed by mismatch: ", mismatch_fail_tests);
  std::cout << "\n";
}

}  // namespace

struct P1FaceAnalyticData {
  Eigen::Matrix<real_t, 3, 1> neigh_v_cell0_to_neigh1;
  Eigen::Matrix<real_t, 3, 3> u_neigh_v_cell0_to_neigh1;
  Eigen::Matrix<real_t, 3, 3> upwind_u_neigh_v_cell0_to_neigh1;
  Eigen::Matrix<real_t, 3, 3> upwind_v_neigh_u_cell0_to_neigh1;
  Eigen::Matrix<real_t, 3, 3> v_neigh_u_cell0_to_neigh1;
  Eigen::Matrix<real_t, 3, 3> cn_u_v_cell0_edge2;
  Eigen::Matrix<real_t, 3, 3> var_cn_u_v_cell0_edge2;
  Eigen::Matrix<real_t, 3, 3> stream_cn_u_v_cell0_edge2;
  Eigen::Matrix<real_t, 3, 3> upwind_v_u_cell0_edge2;
  Eigen::Matrix<real_t, 3, 3> upwind_u_v_cell0_edge2;
  Eigen::Matrix<real_t, 3, 3> upwind_var_u_v_cell0_edge2;
  Eigen::Matrix<real_t, 3, 3> n_grad_u_neigh_v_cell0_to_neigh1;
  Eigen::Matrix<real_t, 3, 3> n_grad_v_neigh_u_cell0_to_neigh1;
  Eigen::Matrix<real_t, 3, 3> stream_advec_cell0;
};

P1FaceAnalyticData computeP1FaceAnalyticData() {
  P1FaceAnalyticData analytic;

  // P1 modal basis on the reference box [-1,1]^2, as built in
  // fe_modal_tensor.hpp for order 1 and Dim = 2, is ordered as:
  //   phi_0(xi,eta) = 1/2
  //   phi_1(xi,eta) = (sqrt(3)/2) * xi
  //   phi_2(xi,eta) = (sqrt(3)/2) * eta
  // because the monomial ordering is (0,0), (1,0), (0,1).
  //
  // Reference interface used by checks: cell 0 edge 2 -> neigh 1.
  // Cell 0 is the lower-left cell and neigh 1 is above it, so this is the
  // top edge of cell 0:
  //   current-cell trace:  eta = +1
  //   neighbor trace:      eta = -1
  //   xi varies in [-1, 1]
  //   ds = (h_x / 2) dxi = (1/6) dxi, since h_x = 1/3.
  //
  // We enforce the matrix convention:
  //   rows (i) = test basis index, columns (j) = trial basis index.
  //
  // Define B as the expected block for v * neigh(u):
  //   B_ij = int_e [v_i on cell 0] * [neigh(u)_j on neigh 1] ds
  //       = int_e phi_i^{cell 0}(xi,+1) * phi_j^{neigh 1}(xi,-1) ds.
  //
  // Then the expected block for u * neigh(v) is
  //   C = B^T,
  // because test/trial roles are swapped.
  //
  // For upwind * v * neigh(u) and upwind * u * neigh(v) with
  // createUpwindFlux(lambda_const=(1,1)), on this
  // specific top edge the outward normal is n = (0, 1), hence
  //   velocity . n = (1,1) . (0,1) = 1.
  // The upwind coefficient is therefore
  //   0.5 * (|velocity . n| + velocity . n) = 0.5 * (1 + 1) = 1.
  // So on this reference interface,
  //   int_e upwind * v_i * neigh(u)_j ds = int_e v_i * neigh(u)_j ds,
  //   int_e upwind * u_j * neigh(v)_i ds = int_e u_j * neigh(v)_i ds,
  // and the expected blocks for the upwind-weighted forms are exactly the
  // same matrices as their non-upwind counterparts.
  //
  // For B_ij above, the needed one-dimensional integrals are:
  //   int_{-1}^1 1 dxi    = 2
  //   int_{-1}^1 xi dxi   = 0
  //   int_{-1}^1 xi^2 dxi = 2/3
  // which gives the exact matrix B:
  //   [   1/12         0       -sqrt(3)/12 ]
  //   [    0          1/12          0      ]
  //   [ sqrt(3)/12     0          -1/4     ]

  // For the linear face expression neigh(v), the expected vector is
  // b_i = int_e phi_i^{neigh 1}(xi,-1) ds, i = 0..2, giving
  //   [  1/6 ]
  //   [   0  ]
  //   [ -sqrt(3)/6 ]
  analytic.neigh_v_cell0_to_neigh1 << 1.0 / 6.0, 0.0, -std::sqrt(3.0) / 6.0;

  Eigen::Matrix<real_t, 3, 3> reference_trial_current_test_neigh;
  reference_trial_current_test_neigh << 1.0 / 12.0, 0.0, -std::sqrt(3.0) / 12.0,
      0.0, 1.0 / 12.0, 0.0, std::sqrt(3.0) / 12.0, 0.0, -1.0 / 4.0;

  // Convention enforced in checks: trial function u is always on columns.
  // For u * neigh(v), expected block is A^T.
  analytic.u_neigh_v_cell0_to_neigh1 =
      reference_trial_current_test_neigh.transpose();

  // On the reference interface, upwind = 1, so the block matches A^T.
  analytic.upwind_u_neigh_v_cell0_to_neigh1 =
      reference_trial_current_test_neigh.transpose();

  // For v * neigh(u), expected block is A.
  analytic.v_neigh_u_cell0_to_neigh1 = reference_trial_current_test_neigh;

  // On the reference interface, upwind = 1, so the block matches B.
  analytic.upwind_v_neigh_u_cell0_to_neigh1 =
      reference_trial_current_test_neigh;

  // Face mass matrix at the top edge of cell 0 (eta=+1, n=(0,1)):
  //   traces: phi_0=1/2, phi_1=(sqrt(3)/2)*xi, phi_2=sqrt(3)/2.
  //   F_ij = (h_x/2)*int_{-1}^{1} phi_i^trace * phi_j^trace dxi = (1/6)*int.
  //     F_00=1/12, F_11=1/12, F_22=1/4, F_02=F_20=sqrt(3)/12.
  //
  // Test 9: inner(velocity=(1,1), n=(0,1)) = 1, so expected = F.
  // Test 10: inner((x,y), n=(0,1)) = y. On top edge of cell 0,
  //   y_top = y_c + h_y/2 = 1/6 + 1/6 = 1/3 (constant), so expected = (1/3)*F.
  Eigen::Matrix<real_t, 3, 3> face_mass_top_edge;
  face_mass_top_edge << 1.0 / 12.0, 0.0, std::sqrt(3.0) / 12.0, 0.0, 1.0 / 12.0,
      0.0, std::sqrt(3.0) / 12.0, 0.0, 1.0 / 4.0;
  analytic.cn_u_v_cell0_edge2 = face_mass_top_edge;
  analytic.var_cn_u_v_cell0_edge2 = (1.0 / 3.0) * face_mass_top_edge;

  // Test 15: inner(stream_velocity, n) * u * v, where stream_velocity comes
  // from the negated stream function psi = -sin(pi*x) cos(pi*y). On the
  // reference top edge of cell 0, y = 1/3 and n = (0,1), so
  //   stream_velocity . n = c_y = (pi/2) * cos(pi*x)
  //                       = (pi/2) * cos(pi/6 + (pi/6) * xi),
  // with x = 1/6 + (1/6) * xi and ds = (1/6) dxi.
  const real_t pi = std::acos(-1.0);
  Eigen::Matrix<real_t, 3, 3> stream_face_top_edge;
  stream_face_top_edge << std::sqrt(3.0) / 16.0,
      3.0 / 16.0 - (3.0 * std::sqrt(3.0)) / (8.0 * pi), 3.0 / 16.0,
      3.0 / 16.0 - (3.0 * std::sqrt(3.0)) / (8.0 * pi),
      (3.0 * std::sqrt(3.0)) / 16.0 + 27.0 / (4.0 * pi) -
          (27.0 * std::sqrt(3.0)) / (2.0 * pi * pi),
      (3.0 * std::sqrt(3.0)) / 16.0 - 9.0 / (8.0 * pi), 3.0 / 16.0,
      (3.0 * std::sqrt(3.0)) / 16.0 - 9.0 / (8.0 * pi),
      (3.0 * std::sqrt(3.0)) / 16.0;
  analytic.stream_cn_u_v_cell0_edge2 = stream_face_top_edge;

  // Tests 7 and 8: upwind * v * u and upwind * u * v on the current cell only.
  // Both accumulate int_e upwind * phi_i * phi_j ds, single-cell trace at
  // eta=+1. On the reference top edge, upwind = 0.5*(|(1,1).(0,1)| +
  // (1,1).(0,1)) = 1, so the expected block equals face_mass_top_edge. The
  // bilinear form is symmetric, so both expressions produce the same matrix.
  analytic.upwind_v_u_cell0_edge2 = face_mass_top_edge;
  analytic.upwind_u_v_cell0_edge2 = face_mass_top_edge;

  // Test 17: upwind_var * u * v where
  // upwind_var = createUpwindFlux<dim>(variable_velocity=(x,y)).
  // On the reference top edge y=1/3 and n=(0,1), so
  // v.n = (x,y).n = y = 1/3 (constant everywhere on the edge).
  // Therefore, upwind = 0.5*(|1/3| + 1/3) = 1/3 (constant).
  // The expected block is computed via proper face quadrature:
  //   B_ij = (1/3) * (1/6) * int_{-1}^{1} phi_i(xi,+1) * phi_j(xi,+1) dxi
  //        = (1/3) * face_mass_top_edge.
  analytic.upwind_var_u_v_cell0_edge2 = (1.0 / 3.0) * face_mass_top_edge;

  // Tests 13 and 14 on cell 0 edge 2 -> neigh 1:
  //   13) inner(n, grad(u)) * neigh(v)
  //   14) inner(n, grad(v)) * neigh(u)
  // On the top edge n=(0,1). For current-cell basis functions,
  // n.grad(phi_0)=0, n.grad(phi_1)=0, n.grad(phi_2)=3*sqrt(3).
  // Neighbor traces are at eta=-1:
  //   phi_0=1/2, phi_1=(sqrt(3)/2)xi, phi_2=-sqrt(3)/2.
  // With ds=(1/6)dxi, the nonzero entries are:
  //   A13(0,2)=sqrt(3)/2, A13(2,2)=-3/2.
  Eigen::Matrix<real_t, 3, 3> a13 = Eigen::Matrix<real_t, 3, 3>::Zero();
  a13(0, 2) = std::sqrt(3.0) / 2.0;
  a13(2, 2) = -3.0 / 2.0;
  analytic.n_grad_u_neigh_v_cell0_to_neigh1 = a13;
  analytic.n_grad_v_neigh_u_cell0_to_neigh1 = a13.transpose();

  // Test 16: u * inner(stream_velocity, grad(v)) on volume of cell 0.
  // stream_velocity is derived from the negated stream function
  // psi = -sin(pi*x)cos(pi*y), i.e.
  //   c(x,y) = (pi sin(pi*x) sin(pi*y), pi cos(pi*x) cos(pi*y)).
  // For P1 modal basis on the square K=[0,1/3]^2:
  //   phi0=1/2, phi1=3*sqrt(3)*(x-1/6), phi2=3*sqrt(3)*(y-1/6),
  // with grad(phi0)=0, grad(phi1)=(3*sqrt(3),0), grad(phi2)=(0,3*sqrt(3)).
  // The resulting local block has a closed-form analytic expression.
  {
    const real_t a10 = (3.0 * std::sqrt(3.0)) / (8.0 * pi);
    const real_t a11 =
        -(27.0 / (8.0 * pi)) + (27.0 * std::sqrt(3.0)) / (4.0 * pi * pi);
    const real_t a20 = (9.0 * std::sqrt(3.0)) / (8.0 * pi);
    const real_t a21 =
        (27.0 / (8.0 * pi)) - (27.0 * std::sqrt(3.0)) / (4.0 * pi * pi);

    Eigen::Matrix<real_t, 3, 3> expected = Eigen::Matrix<real_t, 3, 3>::Zero();
    expected(1, 0) = a10;
    expected(1, 1) = a11;
    expected(1, 2) = a11;
    expected(2, 0) = a20;
    expected(2, 1) = a21;
    expected(2, 2) = a21;

    analytic.stream_advec_cell0 = expected;
  }

  return analytic;
}

template <typename MatrixType>
void printFaceBlock(
    const MatrixType& block,
    const std::string& label,
    index_t cell_id,
    index_t edge_id,
    index_t neigh_cell_id) {
  std::cout << label << " | cell " << cell_id << " edge " << edge_id
            << " -> neigh " << neigh_cell_id << "\n";
  std::cout << std::fixed << std::setprecision(12);
  for (Eigen::Index r = 0; r < block.rows(); ++r) {
    std::cout << "  [";
    for (Eigen::Index c = 0; c < block.cols(); ++c) {
      std::cout << std::setw(16) << block(r, c);
      if (c + 1 < block.cols()) {
        std::cout << " ";
      }
    }
    std::cout << " ]\n";
  }
}

template <typename MatrixType>
void printVolumeBlock(
    const MatrixType& block, const std::string& label, index_t cell_id) {
  std::cout << label << " | cell " << cell_id << " (volume)\n";
  std::cout << std::fixed << std::setprecision(12);
  for (Eigen::Index r = 0; r < block.rows(); ++r) {
    std::cout << "  [";
    for (Eigen::Index c = 0; c < block.cols(); ++c) {
      std::cout << std::setw(16) << block(r, c);
      if (c + 1 < block.cols()) {
        std::cout << " ";
      }
    }
    std::cout << " ]\n";
  }
}

Eigen::Matrix<real_t, 3, 3> computeP1VolumeExpectedBlock() {
  Eigen::Matrix<real_t, 3, 3> expected = Eigen::Matrix<real_t, 3, 3>::Zero();
  // For the modal basis {1/2, (sqrt(3)/2)xi, (sqrt(3)/2)eta} on a 3x3 mesh,
  // the cell mass block is diagonal with 1/36 on each P1 mode.
  expected(0, 0) = 1.0 / 36.0;
  expected(1, 1) = 1.0 / 36.0;
  expected(2, 2) = 1.0 / 36.0;
  return expected;
}

Eigen::Matrix<real_t, 3, 3> computeP1AdvectionCellExpectedBlock(
    real_t velocity_x, real_t velocity_y) {
  Eigen::Matrix<real_t, 3, 3> expected = Eigen::Matrix<real_t, 3, 3>::Zero();

  // Weak form: int_K u * inner(c, grad(v)) dx with rows=test(v), cols=trial(u).
  // On a 3x3 mesh: h_x = h_y = 1/3 and |K| = 1/9.
  // Modal basis: phi0 = 1/2, phi1 = (sqrt(3)/2)xi, phi2 = (sqrt(3)/2)eta.
  // Only the integral of phi0 is nonzero over the cell:
  //   int_K phi0 dx = |K|/2 = 1/18, int_K phi1 dx = int_K phi2 dx = 0.
  // Gradients in physical coordinates are constants:
  //   d(phi1)/dx = sqrt(3)/h_x = 3*sqrt(3), d(phi2)/dy = sqrt(3)/h_y =
  //   3*sqrt(3).
  // Therefore in the mathematical convention row=test(v), col=trial(u):
  //   A_10 = (sqrt(3)/6) * c_x, A_20 = (sqrt(3)/6) * c_y.
  // Keeping this orientation is intentional for transpose-detection checks.
  expected(1, 0) = (std::sqrt(3.0) / 6.0) * velocity_x;
  expected(2, 0) = (std::sqrt(3.0) / 6.0) * velocity_y;
  return expected;
}

Eigen::Matrix<real_t, 3, 3> computeP1VariableAdvectionCellExpectedBlock(
    real_t cell_center_x, real_t cell_center_y) {
  Eigen::Matrix<real_t, 3, 3> expected = Eigen::Matrix<real_t, 3, 3>::Zero();

  // Weak form: int_K u * inner((x,y), grad(v)) dx.
  // Short derivation on a 3x3 cell:
  //   x = x_c + (h_x/2)xi, y = y_c + (h_y/2)eta, h_x = h_y = 1/3.
  //   d(phi_1)/dx = 3*sqrt(3), d(phi_2)/dy = 3*sqrt(3).
  //   Only four entries survive after symmetry/orthogonality:
  //     A_10 = (sqrt(3)/6) * x_c, A_11 = 1/36,
  //     A_20 = (sqrt(3)/6) * y_c, A_22 = 1/36.
  // We keep row=test(v), col=trial(u) on purpose, so a transposed assembly is
  // still detected by the diagnostic.
  expected(1, 0) = (std::sqrt(3.0) / 6.0) * cell_center_x;
  expected(1, 1) = 1.0 / 36.0;
  expected(2, 0) = (std::sqrt(3.0) / 6.0) * cell_center_y;
  expected(2, 2) = 1.0 / 36.0;
  return expected;
}

template <typename MatrixType>
void check_with_analytic(
    const std::string& weak_form_label,
    const MatrixType& computed_block,
    std::size_t order,
    index_t cell_id,
    index_t edge_id,
    index_t neigh_cell_id,
    real_t tolerance,
    real_t tolerance_approx,
    const P1FaceAnalyticData& p1_face_data,
    const Eigen::Matrix<real_t, 3, 3>& p1_volume_expected,
    const Eigen::Matrix<real_t, 3, 3>& p1_advec_cell_expected,
    const Eigen::Matrix<real_t, 3, 3>& p1_var_advec_cell_expected) {
  constexpr index_t diagnostic_cell_id = 0;
  if (cell_id != diagnostic_cell_id) {
    return;
  }

  Eigen::Matrix<real_t, 3, 3> expected_p1 = Eigen::Matrix<real_t, 3, 3>::Zero();
  Eigen::MatrixXd expected_block;
  bool expects_square_block = true;
  bool has_reference = false;

  const std::size_t label_sep = weak_form_label.find(')');
  const int test_id =
      (label_sep == std::string::npos)
          ? -1
          : std::atoi(weak_form_label.substr(0, label_sep).c_str());
  if (!g_enabled_tests.empty() && !g_enabled_tests.contains(test_id)) {
    return;
  }
  const bool is_ref_face = (cell_id == 0 && edge_id == 2 && neigh_cell_id == 1);

  switch (test_id) {
    // 1) u * v
    case 1:
      expected_p1 = p1_volume_expected;
      expected_block = expected_p1;
      has_reference = true;
      break;
    // 2) u * neigh(v)
    case 2:
      if (is_ref_face) {
        expected_p1 = p1_face_data.u_neigh_v_cell0_to_neigh1;
        expected_block = expected_p1;
        has_reference = true;
      }
      break;
    // 3) 1 * neigh(v)
    case 3:
      if (is_ref_face) {
        expected_block = p1_face_data.neigh_v_cell0_to_neigh1;
        expects_square_block = false;
        has_reference = true;
      }
      break;
    // 4) v * neigh(u)
    case 4:
      if (is_ref_face) {
        expected_p1 = p1_face_data.v_neigh_u_cell0_to_neigh1;
        expected_block = expected_p1;
        has_reference = true;
      }
      break;
    // 5) upwind * v * neigh(u)
    case 5:
      if (is_ref_face) {
        expected_p1 = p1_face_data.upwind_v_neigh_u_cell0_to_neigh1;
        expected_block = expected_p1;
        has_reference = true;
      }
      break;
    // 6) upwind * u * neigh(v)
    case 6:
      if (is_ref_face) {
        expected_p1 = p1_face_data.upwind_u_neigh_v_cell0_to_neigh1;
        expected_block = expected_p1;
        has_reference = true;
      }
      break;
    // 7) upwind * v * u
    case 7:
      if (is_ref_face) {
        expected_p1 = p1_face_data.upwind_v_u_cell0_edge2;
        expected_block = expected_p1;
        has_reference = true;
      }
      break;
    // 8) upwind * u * v
    case 8:
      if (is_ref_face) {
        expected_p1 = p1_face_data.upwind_u_v_cell0_edge2;
        expected_block = expected_p1;
        has_reference = true;
      }
      break;
    // 9) u * inner(velocity, grad(v))
    case 9:
      expected_p1 = p1_advec_cell_expected;
      expected_block = expected_p1;
      has_reference = true;
      break;
    // 10) u * inner(variable_velocity, grad(v))
    case 10:
      expected_p1 = p1_var_advec_cell_expected;
      expected_block = expected_p1;
      has_reference = true;
      break;
    // 16) u * inner(stream_velocity, grad(v))
    case 16:
      expected_p1 = p1_face_data.stream_advec_cell0;
      expected_block = expected_p1;
      has_reference = true;
      break;
    // 11) inner(velocity, n) * u * v
    case 11:
      if (is_ref_face) {
        expected_p1 = p1_face_data.cn_u_v_cell0_edge2;
        expected_block = expected_p1;
        has_reference = true;
      }
      break;
    // 12) inner(variable_velocity, n) * u * v
    case 12:
      if (is_ref_face) {
        expected_p1 = p1_face_data.var_cn_u_v_cell0_edge2;
        expected_block = expected_p1;
        has_reference = true;
      }
      break;
    // 15) inner(stream_velocity, n) * u * v
    case 15:
      if (is_ref_face) {
        expected_p1 = p1_face_data.stream_cn_u_v_cell0_edge2;
        expected_block = expected_p1;
        has_reference = true;
      }
      break;
    // 13) inner(n, grad(u)) * neigh(v)
    case 13:
      if (is_ref_face) {
        expected_p1 = p1_face_data.n_grad_u_neigh_v_cell0_to_neigh1;
        expected_block = expected_p1;
        has_reference = true;
      }
      break;
    // 14) inner(n, grad(v)) * neigh(u)
    case 14:
      if (is_ref_face) {
        expected_p1 = p1_face_data.n_grad_v_neigh_u_cell0_to_neigh1;
        expected_block = expected_p1;
        has_reference = true;
      }
      break;
    // 17) upwind_var * u * v
    case 17:
      if (is_ref_face) {
        expected_p1 = p1_face_data.upwind_var_u_v_cell0_edge2;
        expected_block = expected_p1;
        has_reference = true;
      }
      break;
    default:
      break;
  }

  if (!has_reference) {
    return;
  }

  const Eigen::Index n_dofs = static_cast<Eigen::Index>(
      (order == 0) ? 1 : 3);  // P0 is the top-left subset of P1 references.
  if (expects_square_block) {
    expected_block = expected_p1.topLeftCorner(n_dofs, n_dofs);
  } else {
    expected_block = expected_block.topRows(n_dofs);
  }
  const Eigen::MatrixXd computed_dense = computed_block;

  if (edge_id < 0) {
    printVolumeBlock(computed_dense, weak_form_label + " computed", cell_id);
    printVolumeBlock(expected_block, weak_form_label + " expected", cell_id);
  } else {
    printFaceBlock(
        computed_dense, weak_form_label + " computed", cell_id, edge_id,
        neigh_cell_id);
    printFaceBlock(
        expected_block, weak_form_label + " expected", cell_id, edge_id,
        neigh_cell_id);
  }

  const real_t max_abs_error =
      (computed_dense - expected_block).cwiseAbs().maxCoeff();
  real_t max_abs_error_transposed = std::numeric_limits<real_t>::infinity();
  if (expects_square_block) {
    max_abs_error_transposed =
        (computed_dense - expected_block.transpose()).cwiseAbs().maxCoeff();
  }

  std::cout << std::fixed << std::setprecision(12);
  if (expects_square_block && max_abs_error > tolerance &&
      max_abs_error_transposed <= tolerance) {
    recordCheckResult(test_id, weak_form_label, CheckOutcome::FailTransposed);
    if (edge_id < 0) {
      std::cout << "CHECK " << weak_form_label << " | cell " << cell_id
                << " (volume) | FAIL. MATRIX TRANSPOSED!\n\n";
    } else {
      std::cout << "CHECK " << weak_form_label << " | cell " << cell_id
                << " edge " << edge_id << " -> neigh " << neigh_cell_id
                << " | FAIL. MATRIX TRANSPOSED!\n\n";
    }
    return;
  }

  if (!expects_square_block && max_abs_error > tolerance && n_dofs >= 2 &&
      computed_dense.cols() == 1 && expected_block.cols() == 1) {
    // For linear forms, detect a pure sign flip on tail components while
    // intentionally ignoring the first component.
    const auto computed_tail = computed_dense.bottomRows(n_dofs - 1);
    const auto expected_tail = expected_block.bottomRows(n_dofs - 1);
    const real_t max_abs_error_sign_flip =
        (computed_tail + expected_tail).cwiseAbs().maxCoeff();

    if (max_abs_error_sign_flip <= tolerance) {
      recordCheckResult(test_id, weak_form_label, CheckOutcome::FailSignFlip);
      if (edge_id < 0) {
        std::cout << "CHECK " << weak_form_label << " | cell " << cell_id
                  << " (volume) | FAIL. SIGN FLIP!\n\n";
      } else {
        std::cout << "CHECK " << weak_form_label << " | cell " << cell_id
                  << " edge " << edge_id << " -> neigh " << neigh_cell_id
                  << " | FAIL. SIGN FLIP!\n\n";
      }
      return;
    }
  }

  const bool pass_strict = (max_abs_error <= tolerance);
  const bool pass_approx = (!pass_strict && max_abs_error <= tolerance_approx);

  if (pass_strict) {
    recordCheckResult(test_id, weak_form_label, CheckOutcome::Pass);
  } else if (pass_approx) {
    recordCheckResult(test_id, weak_form_label, CheckOutcome::PassApprox);
  } else {
    recordCheckResult(test_id, weak_form_label, CheckOutcome::FailMismatch);
  }

  if (edge_id < 0) {
    if (pass_approx) {
      std::cout << "CHECK " << weak_form_label << " | cell " << cell_id
                << " (volume) | max abs error = " << max_abs_error
                << " (strict tol = " << tolerance
                << ", approx tol = " << tolerance_approx
                << ") -> PASS by numerical approximation\n\n";
    } else {
      std::cout << "CHECK " << weak_form_label << " | cell " << cell_id
                << " (volume) | max abs error = " << max_abs_error
                << " (tol = " << tolerance << ") -> "
                << (pass_strict ? "OK" : "FAIL") << "\n\n";
    }
  } else {
    if (pass_approx) {
      std::cout << "CHECK " << weak_form_label << " | cell " << cell_id
                << " edge " << edge_id << " -> neigh " << neigh_cell_id
                << " | max abs error = " << max_abs_error
                << " (strict tol = " << tolerance
                << ", approx tol = " << tolerance_approx
                << ") -> PASS by numerical approximation\n\n";
    } else {
      std::cout << "CHECK " << weak_form_label << " | cell " << cell_id
                << " edge " << edge_id << " -> neigh " << neigh_cell_id
                << " | max abs error = " << max_abs_error
                << " (tol = " << tolerance << ") -> "
                << (pass_strict ? "OK" : "FAIL") << "\n\n";
    }
  }
}

void runUnslicedFaceChecks(
    index_t cell_id,
    auto& integrator,
    auto& wf_cn_u_v,
    auto& wf_var_cn_u_v,
    auto& wf_stream_cn_u_v,
    std::size_t order,
    real_t analytic_tolerance,
    real_t analytic_tolerance_approx,
    const P1FaceAnalyticData& p1_face_data,
    const Eigen::Matrix<real_t, 3, 3>& p1_volume_expected,
    const Eigen::Matrix<real_t, 3, 3>& p1_advec_cell_expected,
    const Eigen::Matrix<real_t, 3, 3>& p1_var_advec_cell_expected) {
  if (cell_id != 0) {
    return;
  }
  constexpr index_t ref_edge = 2;
  constexpr index_t ref_neigh = 1;
  const auto block_cn_u_v = integrator.getIntegral(&wf_cn_u_v);
  check_with_analytic(
      "11) inner(velocity, n) * u * v", block_cn_u_v, order, cell_id, ref_edge,
      ref_neigh, analytic_tolerance, analytic_tolerance_approx, p1_face_data,
      p1_volume_expected, p1_advec_cell_expected, p1_var_advec_cell_expected);
  const auto block_var_cn_u_v = integrator.getIntegral(&wf_var_cn_u_v);
  check_with_analytic(
      "12) inner(variable_velocity, n) * u * v", block_var_cn_u_v, order,
      cell_id, ref_edge, ref_neigh, analytic_tolerance,
      analytic_tolerance_approx, p1_face_data, p1_volume_expected,
      p1_advec_cell_expected, p1_var_advec_cell_expected);
  const auto block_stream_cn_u_v = integrator.getIntegral(&wf_stream_cn_u_v);
  check_with_analytic(
      "15) inner(stream_velocity, n) * u * v", block_stream_cn_u_v, order,
      cell_id, ref_edge, ref_neigh, analytic_tolerance,
      analytic_tolerance_approx, p1_face_data, p1_volume_expected,
      p1_advec_cell_expected, p1_var_advec_cell_expected);
}

void runExpressionProbe(
    const geometry::Mesh2D<real_t, index_t>& mesh, std::size_t order) {
  g_test_summary.clear();

  using MeshType = geometry::Mesh2D<real_t, index_t>;
  using FeSpaceType = fe::FeSpaceModalLegendreDQ<dim>;
  using CellManagerType = assemble::CellManager<MeshType, FeSpaceType>;

  FeSpaceType fe_space(order);
  CellManagerType cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<dim> one(1.0);
  fe::FeExpressionConstant<dim> c_rhs_vol(2.0);
  fe::FeExpressionConstant<dim> c_rhs_face(3.0);
  auto wf_const_vol_rhs = fe::inner(c_rhs_vol, v);
  auto wf_const_face_rhs = fe::inner(c_rhs_face, v);
  constexpr real_t velocity_x = 1.0;
  constexpr real_t velocity_y = 1.0;
  auto velocity = fe::FeExpressionFunctionWrapper<dim, dim>(
      [velocity_x, velocity_y](const auto&) {
        Eigen::Vector<real_t, dim> vel;
        vel << velocity_x, velocity_y;
        return vel;
      },
      0);
  auto variable_velocity = fe::FeExpressionFunctionWrapper<dim, dim>(
      [](const auto& pt) {
        Eigen::Vector<real_t, dim> vel;
        vel << pt[0], pt[1];
        return vel;
      },
      1);
  auto stream_velocity = fe::FeExpressionFunctionWrapper<dim, dim>(
      [](const auto& pt) {
        const real_t pi = std::acos(-1.0);
        Eigen::Vector<real_t, dim> vel;
        vel << pi * std::sin(pi * pt[0]) * std::sin(pi * pt[1]),
            pi * std::cos(pi * pt[0]) * std::cos(pi * pt[1]);
        return vel;
      },
      order + 2);
  auto n = fe::normal(fe_space);
  auto upwind = assemble::dg::createUpwindFlux<dim>([](const auto&) {
    Eigen::Vector<real_t, dim> vel;
    vel << 1.0, 1.0;
    return vel;
  });

  // Variable velocity upwind flux using the q-point based path.
  auto upwind_var = assemble::dg::createUpwindFlux<dim>([](const auto& pt) {
    Eigen::Vector<real_t, dim> vel;
    vel << pt[0], pt[1];
    return vel;
  });

  // Keep weak-form declarations aligned with the printed list in main().
  auto wf_u_v = u * v;
  auto wf_u_neigh_v = u * fe::neigh(v);
  auto wf_neigh_v =
      fe::skip<dim>(one * fe::neigh(v), [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() && fe_values.getCellId() == 0 &&
               fe_values.getFaceId() == 2 &&
               fe_values.neighValues().getCellId() == 1;
      });
  auto wf_v_neigh_u = v * fe::neigh(u);
  auto wf_upwind_v_neigh_u = upwind * v * fe::neigh(u);
  auto wf_upwind_u_neigh_v = upwind * u * fe::neigh(v);
  auto wf_upwind_v_u =
      fe::skip<dim>(upwind * v * u, [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() && fe_values.getCellId() == 0 &&
               fe_values.getFaceId() == 2 &&
               fe_values.neighValues().getCellId() == 1;
      });
  auto wf_upwind_u_v =
      fe::skip<dim>(upwind * u * v, [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() && fe_values.getCellId() == 0 &&
               fe_values.getFaceId() == 2 &&
               fe_values.neighValues().getCellId() == 1;
      });
  auto wf_n_grad_u_neigh_v = fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_n_grad_v_neigh_u = fe::inner(n, fe::grad(v)) * fe::neigh(u);
  auto wf_advec_cell = u * fe::inner(velocity, fe::grad(v));
  auto wf_var_advec_cell = u * fe::inner(variable_velocity, fe::grad(v));
  auto wf_stream_advec_cell = u * fe::inner(stream_velocity, fe::grad(v));
  auto wf_cn_u_v = fe::skip<dim>(
      fe::inner(velocity, n) * u * v, [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() && fe_values.getCellId() == 0 &&
               fe_values.getFaceId() == 2 &&
               fe_values.neighValues().getCellId() == 1;
      });
  auto wf_var_cn_u_v = fe::skip<dim>(
      fe::inner(variable_velocity, n) * u * v,
      [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() && fe_values.getCellId() == 0 &&
               fe_values.getFaceId() == 2 &&
               fe_values.neighValues().getCellId() == 1;
      });
  auto wf_stream_cn_u_v = fe::skip<dim>(
      fe::inner(stream_velocity, n) * u * v,
      [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() && fe_values.getCellId() == 0 &&
               fe_values.getFaceId() == 2 &&
               fe_values.neighValues().getCellId() == 1;
      });
  auto wf_upwind_var_u_v =
      fe::skip<dim>(upwind_var * u * v, [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() && fe_values.getCellId() == 0 &&
               fe_values.getFaceId() == 2 &&
               fe_values.neighValues().getCellId() == 1;
      });

  assemble::WeakFormIntegratorSimplexify integrator(
      mesh, cell_manager,
      std::tuple(
          &wf_u_v, &wf_advec_cell, &wf_var_advec_cell, &wf_stream_advec_cell,
          &wf_const_vol_rhs),
      std::tuple(
          &wf_u_neigh_v, &wf_neigh_v, &wf_v_neigh_u, &wf_upwind_v_neigh_u,
          &wf_upwind_u_neigh_v, &wf_upwind_v_u, &wf_upwind_u_v, &wf_cn_u_v,
          &wf_var_cn_u_v, &wf_stream_cn_u_v, &wf_n_grad_u_neigh_v,
          &wf_n_grad_v_neigh_u, &wf_upwind_var_u_v, &wf_const_face_rhs));
  // qfree integrator: polynomial bilinear forms and polynomial linear forms
  // (no FunctionWrapper coefficients, no FeExpressionGradContr).
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_u_v, &wf_const_vol_rhs),
      std::tuple(
          &wf_u_neigh_v, &wf_v_neigh_u, &wf_n_grad_u_neigh_v,
          &wf_n_grad_v_neigh_u, &wf_const_face_rhs));

  constexpr real_t analytic_tolerance = 1e-12;
  constexpr real_t analytic_tolerance_approx = 1e-4;
  // Gauss quadrature on transcendental (sin/cos) integrands introduces O(h^5)
  // error (~1e-3 for h=1/3); use a looser tolerance for those checks.
  constexpr real_t analytic_tolerance_approx_trig = 1e-3;
  const auto p1_face_data = computeP1FaceAnalyticData();
  const auto p1_volume_expected = computeP1VolumeExpectedBlock();
  const auto p1_advec_cell_expected =
      computeP1AdvectionCellExpectedBlock(velocity_x, velocity_y);

  // std::cout << "\n=== Periodic 3x3, P" << order << " ===\n";
  // std::cout << "Cells: " << mesh.numCells()
  //           << ", Total DOFs: " << dof_handler.ndofs() << "\n";
  // std::cout << "Local basis size per cell: " << fe_space.getBasis().size()
  //           << "\n";

  // Reference interface used by face diagnostics in this test.
  // constexpr index_t ref_cell_id = 0;
  // constexpr index_t ref_edge_id = 2;
  // const auto ref_cell_vtx = mesh.getCellToVtxMap().getRow(ref_cell_id);
  // const index_t ref_edge_v0 = ref_cell_vtx[ref_edge_id];
  // const index_t ref_edge_v1 =
  //     ref_cell_vtx[(ref_edge_id + 1) % ref_cell_vtx.size()];
  // const auto& ref_p0 = mesh.getVertexes()[ref_edge_v0];
  // const auto& ref_p1 = mesh.getVertexes()[ref_edge_v1];
  // std::cout << "Reference face checks use cell " << ref_cell_id
  //           << ", local edge " << ref_edge_id << "\n";
  // std::cout << "Edge endpoints (vertex ids): " << ref_edge_v0 << " -> "
  //           << ref_edge_v1 << "\n";
  // std::cout << "Edge endpoint coordinates: (" << ref_p0[0] << ", "
  //           << ref_p0[1] << ") -> (" << ref_p1[0] << ", " << ref_p1[1]
  //           << ")\n\n\n";

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integrator.integrate(cell_id);
    int_qfree.integrate(cell_id);

    const geometry::Cell2D<real_t, index_t> cell(
        mesh, cell_id, geometry::CellInitBarycenter);
    const auto cell_center = cell.barycenter();
    const auto p1_var_advec_cell_expected =
        computeP1VariableAdvectionCellExpectedBlock(
            cell_center[0], cell_center[1]);

    const auto chk = [&](const std::string& label, const auto& block, index_t c,
                         index_t ni_arg, index_t nc) {
      check_with_analytic(
          label, block, order, c, ni_arg, nc, analytic_tolerance,
          analytic_tolerance_approx, p1_face_data, p1_volume_expected,
          p1_advec_cell_expected, p1_var_advec_cell_expected);
    };
    const auto chk_trig = [&](const std::string& label, const auto& block,
                              index_t c, index_t ni_arg, index_t nc) {
      check_with_analytic(
          label, block, order, c, ni_arg, nc, analytic_tolerance,
          analytic_tolerance_approx_trig, p1_face_data, p1_volume_expected,
          p1_advec_cell_expected, p1_var_advec_cell_expected);
    };

    chk("1) u * v", integrator.getIntegral(&wf_u_v), cell_id, -1, cell_id);
    chk("1) [qfree] u * v", int_qfree.getIntegral(&wf_u_v), cell_id, -1,
        cell_id);
    chk("9) u * inner(velocity, grad(v))",
        integrator.getIntegral(&wf_advec_cell), cell_id, -1, cell_id);
    chk("10) u * inner(variable_velocity, grad(v))",
        integrator.getIntegral(&wf_var_advec_cell), cell_id, -1, cell_id);
    chk_trig(
        "16) u * inner(stream_velocity, grad(v))",
        integrator.getIntegral(&wf_stream_advec_cell), cell_id, -1, cell_id);

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    Eigen::MatrixXd sum_neigh_v_slices;
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto slice_neigh_v = integrator.getIntegral(&wf_neigh_v, ni);
      if (ni == 0) {
        sum_neigh_v_slices = slice_neigh_v;
      } else {
        sum_neigh_v_slices += slice_neigh_v;
      }
      const auto block_u_neigh_v = integrator.getIntegral(&wf_u_neigh_v, ni);
      const auto block_v_neigh_u = integrator.getIntegral(&wf_v_neigh_u, ni);
      const auto block_upwind_v_neigh_u =
          integrator.getIntegral(&wf_upwind_v_neigh_u, ni);
      const auto block_upwind_u_neigh_v =
          integrator.getIntegral(&wf_upwind_u_neigh_v, ni);

      chk("2) u * neigh(v)", block_u_neigh_v, cell_id, ni, neigh_cell_id);
      chk("2) [qfree] u * neigh(v)", int_qfree.getIntegral(&wf_u_neigh_v, ni),
          cell_id, ni, neigh_cell_id);
      if (cell_id == 0 && ni == 2 && neigh_cell_id == 1) {
        chk("3) 1 * neigh(v)", integrator.getIntegral(&wf_neigh_v, ni), cell_id,
            ni, neigh_cell_id);
      }
      chk("4) v * neigh(u)", block_v_neigh_u, cell_id, ni, neigh_cell_id);
      chk("4) [qfree] v * neigh(u)", int_qfree.getIntegral(&wf_v_neigh_u, ni),
          cell_id, ni, neigh_cell_id);
      chk("5) upwind * v * neigh(u)", block_upwind_v_neigh_u, cell_id, ni,
          neigh_cell_id);
      chk("6) upwind * u * neigh(v)", block_upwind_u_neigh_v, cell_id, ni,
          neigh_cell_id);
      chk("13) inner(n, grad(u)) * neigh(v)",
          integrator.getIntegral(&wf_n_grad_u_neigh_v, ni), cell_id, ni,
          neigh_cell_id);
      chk("13) [qfree] inner(n, grad(u)) * neigh(v)",
          int_qfree.getIntegral(&wf_n_grad_u_neigh_v, ni), cell_id, ni,
          neigh_cell_id);
      chk("14) inner(n, grad(v)) * neigh(u)",
          integrator.getIntegral(&wf_n_grad_v_neigh_u, ni), cell_id, ni,
          neigh_cell_id);
      chk("14) [qfree] inner(n, grad(v)) * neigh(u)",
          int_qfree.getIntegral(&wf_n_grad_v_neigh_u, ni), cell_id, ni,
          neigh_cell_id);
      if (cell_id == 0 && ni == 2 && neigh_cell_id == 1) {
        chk("7) upwind * v * u", integrator.getIntegral(&wf_upwind_v_u),
            cell_id, ni, neigh_cell_id);
        chk("8) upwind * u * v", integrator.getIntegral(&wf_upwind_u_v),
            cell_id, ni, neigh_cell_id);
        chk("17) upwind_var * u * v",
            integrator.getIntegral(&wf_upwind_var_u_v), cell_id, ni,
            neigh_cell_id);
      }
    }

    // Test 18: consistency check -- getIntegral without ni returns the sum of
    // all per-neighbor slices (exercises the new default sentinel path).
    if (n_neighs > 0) {
      const auto block_neigh_v_sum = integrator.getIntegral(&wf_neigh_v);
      const double diff_norm = (block_neigh_v_sum - sum_neigh_v_slices).norm();
      recordCheckResult(
          18, "18) 1 * neigh(v): sum-all-ni == accumulate-per-ni",
          diff_norm < 1e-12 ? CheckOutcome::Pass : CheckOutcome::FailMismatch);
    }

    // Tests 11-15: unsliced face forms (no ni argument), cell 0 only.
    runUnslicedFaceChecks(
        cell_id, integrator, wf_cn_u_v, wf_var_cn_u_v, wf_stream_cn_u_v, order,
        analytic_tolerance, analytic_tolerance_approx, p1_face_data,
        p1_volume_expected, p1_advec_cell_expected, p1_var_advec_cell_expected);

    // Tests 19-20: qfree vs simplexify cross-check for scalar linear forms.
    {
      const double vol_diff = (int_qfree.getIntegral(&wf_const_vol_rhs) -
                               integrator.getIntegral(&wf_const_vol_rhs))
                                  .norm();
      recordCheckResult(
          19, "19) [qfree] vol linear RHS: int_K 2*v dK",
          vol_diff < analytic_tolerance ? CheckOutcome::Pass
                                        : CheckOutcome::FailMismatch);
      const double face_diff = (int_qfree.getIntegral(&wf_const_face_rhs) -
                                integrator.getIntegral(&wf_const_face_rhs))
                                   .norm();
      recordCheckResult(
          20, "20) [qfree] face linear RHS: int_dK 3*v dS",
          face_diff < analytic_tolerance ? CheckOutcome::Pass
                                         : CheckOutcome::FailMismatch);
    }
  }

  printFinalCheckSummary();
}

TEST(ExpressionProbeTest, Periodic3x3Mesh_P1) {
  const auto mesh = geometry::mesh2d::rectangle_periodic<real_t, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {3, 3}, false);

  std::cout << "Testing DG volume/face expressions on a periodic 3x3 "
               "rectangular mesh\n";
  std::cout << "Expressions:\n";
  std::cout << "  1) u * v\n";
  std::cout << "  2) u * fe::neigh(v)\n";
  std::cout << "  3) 1 * neigh(v)\n";
  std::cout << "  4) v * fe::neigh(u)\n";
  std::cout << "  5) upwind * v * fe::neigh(u), upwind = "
               "createUpwindFlux(lambda_const=(1,1))\n";
  std::cout << "  6) upwind * u * fe::neigh(v), upwind = "
               "createUpwindFlux(lambda_const=(1,1))\n";
  std::cout
      << "  7) upwind * v * u, upwind = createUpwindFlux(lambda_const=(1,1))\n";
  std::cout
      << "  8) upwind * u * v, upwind = createUpwindFlux(lambda_const=(1,1))\n";
  std::cout << "  9) u * inner(velocity, grad(v)), velocity = (1,1)\n";
  std::cout << "  10) u * inner(variable_velocity, grad(v)), variable_velocity "
               "= (x,y)\n";
  std::cout << "  11) inner(velocity, n) * u * v, velocity = (1,1)\n";
  std::cout << "  12) inner(variable_velocity, n) * u * v, variable_velocity = "
               "(x,y)\n";
  std::cout << "  13) inner(n, grad(u)) * neigh(v)\n";
  std::cout << "  14) inner(n, grad(v)) * neigh(u)\n";
  std::cout << "  15) inner(stream_velocity, n) * u * v, stream_velocity = "
               "curl(-sin(pi*x)cos(pi*y))\n";
  std::cout << "  16) u * inner(stream_velocity, grad(v)), stream_velocity = "
               "curl(-sin(pi*x)cos(pi*y))\n";
  std::cout << "  17) upwind_var * u * v, upwind_var = "
               "createUpwindFlux<dim>(variable_velocity=(x,y))\n";
  std::cout << "  18) consistency: getIntegral(&wf_neigh_v) == sum of "
               "getIntegral(&wf_neigh_v, ni) over all ni\n";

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

  constexpr index_t dg_order = 1;
  runExpressionProbe(mesh, dg_order);

  int total_fail = 0;
  for (const auto& [_, s] : g_test_summary) {
    total_fail += s.fail_mismatch + s.fail_transposed + s.fail_sign_flip;
  }
  EXPECT_EQ(total_fail, 0) << "Analytical checks failed: " << total_fail;
}

void runProjectionProbe(
    const geometry::Mesh2D<real_t, index_t>& mesh, std::size_t order) {
  g_test_summary.clear();

  using MeshType = geometry::Mesh2D<real_t, index_t>;
  using FeSpaceType = fe::FeSpaceModalLegendreDQ<dim>;
  using CellManagerType = assemble::CellManager<MeshType, FeSpaceType>;

  FeSpaceType fe_space(order);
  CellManagerType cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);

  // Scalar function to project: f(x,y) = x + y (degree 1, exact in P1).
  auto scalar_func = fe::FeExpressionFunctionWrapper<dim, 1>(
      [](const auto& pt) -> double { return pt[0] + pt[1]; }, 1);

  auto wf_mass = u * v;

  // Assemble the scalar mass matrix for use in the L2 projection.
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

  const auto proj_dofs = assemble::dg::l2ProjectExpressionScalar(
      mesh, cell_manager, dof_handler, fe_space, scalar_func, mass);
  fe::FeExpressionFeProjection<dim, FeSpaceType, decltype(dof_handler)>
      proj_expr(proj_dofs, fe_space, dof_handler);

  auto wf_proj_vol_rhs = fe::inner(proj_expr, v);
  auto wf_proj_face_rhs = fe::inner(proj_expr, v);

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

    const double vol_diff = (int_proj_qfree.getIntegral(&wf_proj_vol_rhs) -
                             int_proj_smplx.getIntegral(&wf_proj_vol_rhs))
                                .norm();
    recordCheckResult(
        21, "21) [qfree] vol linear RHS: int_K (x+y)*v dK (projected)",
        vol_diff < tol ? CheckOutcome::Pass : CheckOutcome::FailMismatch);

    const double face_diff = (int_proj_qfree.getIntegral(&wf_proj_face_rhs) -
                              int_proj_smplx.getIntegral(&wf_proj_face_rhs))
                                 .norm();
    recordCheckResult(
        22, "22) [qfree] face linear RHS: int_dK (x+y)*v dS (projected)",
        face_diff < tol ? CheckOutcome::Pass : CheckOutcome::FailMismatch);
  }

  printFinalCheckSummary();
}

TEST(ExpressionProbeTest, Periodic3x3Mesh_P1_Projection) {
  const auto mesh = geometry::mesh2d::rectangle_periodic<real_t, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {3, 3}, false);

  std::cout << "Testing projection-based qfree linear forms on a periodic 3x3 "
               "rectangular mesh\n";
  std::cout << "  21) [qfree] vol linear RHS: int_K (x+y)*v dK (projected)\n";
  std::cout << "  22) [qfree] face linear RHS: int_dK (x+y)*v dS (projected)\n";

  constexpr index_t dg_order = 1;
  runProjectionProbe(mesh, dg_order);

  int total_fail = 0;
  for (const auto& [_, s] : g_test_summary) {
    total_fail += s.fail_mismatch + s.fail_transposed + s.fail_sign_flip;
  }
  EXPECT_EQ(total_fail, 0) << "Analytical checks failed: " << total_fail;
}

}  // namespace vulpes

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(&argc, &argv);
  return RUN_ALL_TESTS();
}
