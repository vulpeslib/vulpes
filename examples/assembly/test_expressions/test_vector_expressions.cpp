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

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"

using namespace vulpes;
using real_t = double;
using index_t = int32_t;
constexpr std::size_t dim = 2;

namespace {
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

std::set<int> parseTestFilter(const std::string& spec) {
  std::set<int> tests;
  std::size_t start = 0;
  while (start < spec.size()) {
    const std::size_t comma = spec.find(',', start);
    const std::string token = spec.substr(
        start,
        (comma == std::string::npos) ? std::string::npos : comma - start);
    if (!token.empty()) {
      const std::size_t dash = token.find('-');
      if (dash == std::string::npos) {
        tests.insert(std::atoi(token.c_str()));
      } else {
        const int a = std::atoi(token.substr(0, dash).c_str());
        const int b = std::atoi(token.substr(dash + 1).c_str());
        const int lo = std::min(a, b);
        const int hi = std::max(a, b);
        for (int t = lo; t <= hi; ++t) {
          tests.insert(t);
        }
      }
    }
    if (comma == std::string::npos) {
      break;
    }
    start = comma + 1;
  }
  tests.erase(0);
  return tests;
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

  // P1 modal basis on each cell (reference element [-1,1]^2):
  //   phi0 = constant
  //   phi1 ~ x, grad_ref(phi1) = (2*sqrt(3), 0)
  //   phi2 ~ y, grad_ref(phi2) = (0, 2*sqrt(3))
  //
  // To get gradients in the physical cell, use:
  //   grad_phys(phi) = J^{-T} * grad_ref(phi)
  // where J is the Jacobian of the mapping from reference to physical cell.
  //
  // For a vector field u = (u_1, u_2), the symmetric gradient is:
  //   symgrad(u) = 0.5 * (grad(u) + grad(u)^T)
  //
  // The local 6x6 matrix for symgrad(u):symgrad(v) is assembled as:
  //   [symgrad(phi_i e_a) : symgrad(phi_j e_b)] integrated over the cell,
  //   where e_a, e_b are unit vectors for components 1 and 2, i,j = 0..2.
  //
  // Block structure: [u_1(phi0), u_2(phi0), u_1(phi1), u_2(phi1), u_1(phi2), u_2(phi2)] (interleaved)
  //   - Even indices: component 1, Odd indices: component 2, for each phi_i
  //
  // The analytic entries are:
  //   a = ∫_K (∂_x phi1)^2 dK = 3.0
  //   b = ∫_K (∂_x phi1)(∂_y phi2) dK = 1.5
  //
  // These values are for cell 0, using reference derivatives and mapped area.
  constexpr real_t a = 3.0;
  constexpr real_t b = 1.5;

  // Only nonzero entries for modal basis:
  // u_1(phi1) vs u_1(phi1): a
  // u_1(phi2) vs u_1(phi2): b
  // u_2(phi1) vs u_2(phi2): b (cross)
  // u_2(phi2) vs u_2(phi2): a
  // u_1(phi2) vs u_2(phi2): b (cross)

  // Index map: [u_1(phi0), u_2(phi0), u_1(phi1), u_2(phi1), u_1(phi2), u_2(phi2)]
  // Indices:      0           1           2           3           4           5

  expected(2, 2) = a; // u_1(phi1) vs u_1(phi1)
  expected(4, 4) = b; // u_1(phi2) vs u_1(phi2)
  expected(3, 5) = b; // u_2(phi1) vs u_2(phi2)
  expected(5, 5) = a; // u_2(phi2) vs u_2(phi2)
  expected(4, 5) = b; // u_1(phi2) vs u_2(phi2)
  expected(5, 4) = b; // u_2(phi2) vs u_1(phi2)

  return expected;
}


Eigen::Matrix<real_t, 6, 6> buildExpectedVectorTraceSymGradCellBlock() {
  Eigen::Matrix<real_t, 6, 6> expected = Eigen::Matrix<real_t, 6, 6>::Zero();

  // Integrating tr(symgrad(u))*tr(symgrad(v)) over |K|=1/4 gives the
  // coefficients below for ordering: [u_x(phi0..2), u_y(phi0..2)].
  constexpr real_t a = 3.0;

  expected(1, 1) = a;
  expected(5, 5) = a;
  expected(1, 5) = a;
  expected(5, 1) = a;

  return expected;
}

Eigen::Matrix<real_t, 2, 6> buildExpectedVectorGradVCellBlock() {
  Eigen::Matrix<real_t, 2, 6> expected = Eigen::Matrix<real_t, 2, 6>::Zero();
  constexpr real_t h = 0.5;
  constexpr real_t area = 0.25;
  constexpr real_t grad1 = 2.0 * std::sqrt(3.0) / h * area; // (4*sqrt(3))*0.25
  constexpr real_t grad2 = grad1;
  // Ordering: [u1(phi0), u2(phi0), u1(phi1), u2(phi1), u1(phi2), u2(phi2)]
  expected(0, 2) = grad1; // d/dx phi1, u1
  expected(1, 4) = grad2; // d/dy phi2, u2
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

  const real_t max_abs_error =
      (computed_block - expected_block).cwiseAbs().maxCoeff();
  const bool pass = max_abs_error <= tolerance;

  recordCheckResult(test_id, label, pass, max_abs_error);
  std::cout << "CHECK " << label
            << " | cell 0 analytical | max|computed - expected| = "
            << std::scientific << std::setprecision(4) << max_abs_error
            << " (tol = " << tolerance << ") -> " << (pass ? "PASS" : "FAIL")
            << "\n\n";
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
  auto wf_vector_trace = fe::trsymgrad(u) * fe::trsymgrad(v);

  // Test 4: Integrate grad(v) (no f)
  // This is a linear form: grad(v)
  auto wf_vector_gradv = fe::grad(v);


  assemble::WeakFormIntegratorSimplexify int_simplexify(
      mesh, cell_manager,
      std::tuple(&wf_vector_mass, &wf_vector_symgrad, &wf_vector_trace),
      std::tuple());

  constexpr real_t mass_tol = 1e-12;
  constexpr real_t symgrad_tol = 1e-12;
  constexpr real_t trace_tol = 1e-12;
  constexpr real_t gradv_tol = 1e-12;

  const auto expected_mass_cell0 = buildExpectedVectorMassCellBlock();
  const auto expected_symgrad_cell0 = buildExpectedVectorSymGradCellBlock();
  const auto expected_trace_cell0 = buildExpectedVectorTraceSymGradCellBlock();
  const auto expected_gradv_cell0 = buildExpectedVectorGradVCellBlock();

  std::cout << "\n=== Vector expressions on mesh, P" << order << " ===\n";
  std::cout << "Cells: " << mesh.numCells()
            << ", Total scalar DOFs: " << dof_handler.ndofs()
            << ", Components: " << dim << "\n";

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_simplexify.integrate(cell_id);

    if (cell_id != 0) {
      continue;
    }

    const auto mass_simplex = int_simplexify.getIntegral(&wf_vector_mass);
    checkCell0AgainstAnalytical(
        1, "1) vector mass: inner(u, v)", mass_simplex, expected_mass_cell0,
        mass_tol);

    const auto symgrad_simplex = int_simplexify.getIntegral(&wf_vector_symgrad);
    checkCell0AgainstAnalytical(
        2, "2) symgrad(u):symgrad(v)", symgrad_simplex, expected_symgrad_cell0,
        symgrad_tol);

    const auto trace_simplex = int_simplexify.getIntegral(&wf_vector_trace);
    checkCell0AgainstAnalytical(
        3, "3) tr(symgrad(u))*tr(symgrad(v))", trace_simplex,
        expected_trace_cell0, trace_tol);

    // Test 4: Integrate grad(v)
    const auto gradv_simplex = int_simplexify.getIntegral(&wf_vector_gradv);
    
    printDenseLocalBlock("4) grad(v) computed", gradv_simplex);
    printDenseLocalBlock("4) grad(v) expected", expected_gradv_cell0);
  }

  printFinalCheckSummary();
}

int main(int argc, char* argv[]) {
  // Parse custom --tests argument before MPI initialization.
  {
    int custom_argc = argc;
    char** custom_argv = argv;
    for (int i = 1; i < custom_argc; ++i) {
      std::string arg = custom_argv[i];
      constexpr const char* prefix = "--tests=";
      if (arg.rfind(prefix, 0) == 0) {
        arg = arg.substr(std::char_traits<char>::length(prefix));
        g_enabled_tests = parseTestFilter(arg);
        for (int j = i; j < custom_argc - 1; ++j) {
          custom_argv[j] = custom_argv[j + 1];
        }
        --custom_argc;
        --i;
      }
    }
    argc = custom_argc;
  }

  mpi::MpiHandle::init(&argc, &argv);

  constexpr index_t dg_order = 1;

  const auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {2, 2}, false);

  std::cout << "Testing vector DG expressions: \n";
  std::cout << "  1) vector mass: inner(u, v)\n";
  std::cout << "  2) symgrad(u):symgrad(v)\n";
  std::cout << "  3) tr(symgrad(u))*tr(symgrad(v))\n";
  std::cout << "  4) linear form: (1,1)·grad(v)\n";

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

  return 0;
}
