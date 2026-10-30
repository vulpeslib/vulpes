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

// Author: Francesco Daniele <francesco.daniele@polimi.it>
// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <Eigen/Dense>

#include "examples/assembly/elasticity/elasticity_common.hpp"
#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/la/vector_block_utils.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/utils/env.hpp"
#include "vulpes/quadrature/qlibrary.hpp"

namespace {

using real_t = double;
using index_t = int32_t;
constexpr std::size_t Dim = 3;
constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double lambda_value = 1.0;
constexpr double mu_value = 1.0;
constexpr double C_gamma = 10.0;
using VectorD = Eigen::Matrix<double, Dim, 1>;
using Mesh = vulpes::geometry::Mesh3D<double, index_t>;

// Imported meshes form a predefined coarse-to-fine sequence.
Mesh makeMesh(index_t n, const std::string& mesh_kind, index_t level) {
  if (mesh_kind == "voro_cubes") {
    const index_t cells = 64 * (index_t{1} << level);
    const std::string path = vulpes::getVulpesRoot() +
                             "/test/data/mesh/voro_cubes/Mesh_cube_poly_" +
                             std::to_string(cells) + ".vtu";
    if (!std::filesystem::exists(path)) {
      elasticity_example::detail::fail(
          "missing 3D " + mesh_kind + " mesh file: " + path);
    }
    return vulpes::geometry::mesh3d::readVTU<real_t, index_t>(path);
  }
  return vulpes::geometry::mesh3d::rect_cuboid<real_t, index_t>(
      {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {n, n, n}, mesh_kind == "tet");
}

VectorD exactDisplacement(const VectorD& x) {
  return VectorD{
      std::cos(pi * x[0]) * std::sin(pi * x[1]) * std::sin(pi * x[2]),
      std::sin(pi * x[0]) * std::cos(pi * x[1]) * std::sin(pi * x[2]),
      std::sin(pi * x[0]) * std::sin(pi * x[1]) * std::cos(pi * x[2])};
}

VectorD bodyForce(const VectorD& x) {
  return (3 * pi * pi * (lambda_value + 2 * mu_value)) * exactDisplacement(x);
}

VectorD exactGradientRow(const VectorD& x, std::size_t c) {
  const double sx = std::sin(pi * x[0]), cx = std::cos(pi * x[0]);
  const double sy = std::sin(pi * x[1]), cy = std::cos(pi * x[1]);
  const double sz = std::sin(pi * x[2]), cz = std::cos(pi * x[2]);
  if (c == 0) {
    return {-pi * sx * sy * sz, pi * cx * cy * sz, pi * cx * sy * cz};
  }
  if (c == 1) {
    return {pi * cx * cy * sz, -pi * sx * sy * sz, pi * sx * cy * cz};
  }
  return {pi * cx * sy * cz, pi * sx * cy * cz, -pi * sx * sy * sz};
}

struct Errors {
  double l2 = 0.0;
  double broken_h1 = 0.0;
  double jump = 0.0;
  double elastic_dg = 0.0;
  double h = 0.0;
  index_t cells = 0;
};

// Integral of the prescribed Dirichlet datum's symmetric-jump penalty
// on external faces. Works on general convex cells as well as Cartesian cubes.
template <typename FeSpace>
double integrateExactBoundaryPenalty(
    const Mesh& mesh,
    vulpes::assemble::CellManager<Mesh, FeSpace>& manager,
    index_t p,
    double half_penalty_scale,
    uint32_t quad_degree) {
  const auto qrule = vulpes::qrule::QuadratureLibrary<Dim - 1, double>::getRule(
      vulpes::qrule::QuadratureElemType::Simplex, quad_degree);
  double integral = 0.0;
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    const auto& cell = manager.getCell(cell_id);
    const auto& mapping = *manager.getMapping(cell_id);
    vulpes::geometry::Simplexify<Dim> simplexified(cell, true);
    const auto& points = simplexified.getPointList();
    for (index_t face_id = 0; face_id < static_cast<index_t>(cell.nfaces());
         ++face_id) {
      const index_t global_face = mesh.getCellToFacetMap()[cell_id][face_id];
      const auto adjacent = mesh.getFacetToCellMap()[global_face];
      if (adjacent[0] != Mesh::UNDEF && adjacent[1] != Mesh::UNDEF) {
        continue;
      }
      const double h = cell.diameter();
      if (!(h > 0.0)) {
        throw std::runtime_error("Nonpositive cell diameter on a boundary face");
      }
      const double gamma_half = half_penalty_scale * p * p / h;
      const VectorD normal = cell.normals().col(face_id);
      const auto triangles = simplexified.getSubsimplexesListFacet(face_id);
      for (Eigen::Index j = 0; j < triangles.cols(); ++j) {
        const VectorD x0 = mapping.transform(points.col(triangles(0, j)));
        const VectorD x1 = mapping.transform(points.col(triangles(1, j)));
        const VectorD x2 = mapping.transform(points.col(triangles(2, j)));
        const VectorD e0 = x1 - x0;
        const VectorD e1 = x2 - x0;
        const double jac = e0.cross(e1).norm();
        for (const auto& node : qrule->nodes) {
          const VectorD x = x0 + node.point[0] * e0 + node.point[1] * e1;
          const VectorD g = exactDisplacement(x);
          integral += gamma_half *
                      (g.squaredNorm() + std::pow(g.dot(normal), 2)) *
                      node.weight * jac;
        }
      }
    }
  }
  return integral;
}

Errors solve(const Mesh& mesh, index_t p) {
  using namespace vulpes;
  using FeSpace = fe::FeSpaceModalLegendreDQ<Dim>;
  FeSpace fe_space(p);
  fe::TrialFunction<FeSpace, 0, Dim> u(fe_space);
  fe::TestFunction<FeSpace, 0, Dim> v(fe_space);

  fe::FeExpressionConstant<Dim> lambda(lambda_value);
  fe::FeExpressionConstant<Dim> twice_mu(2.0 * mu_value);
  fe::FeExpressionConstant<Dim> half(0.5);
  auto n = fe::normal(fe_space);

  // gamma_half = (C_gamma * (lambda + 2mu) / 2) * p^2 / h_K.
  // On interior faces, take the maximum of the adjacent-cell penalties.
  // The symmetric jump satisfies (a ⊗_s n):(b ⊗_s n)
  //                = (a.b + (a.n)(b.n))/2 for unit n.
  constexpr double half_penalty_scale =
      0.5 * C_gamma * (lambda_value + 2.0 * mu_value);
  auto gamma_half =
      assemble::dg::createPenaltyExpression<Dim>(p, half_penalty_scale);
  fe::FeExpressionCellConstantNeedNeigh<Dim> bc(
      [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
      });

  const auto S = [&](const auto& w, const auto& t) {
    return gamma_half * (fe::inner(w, t) + fe::inner(w, n) * fe::inner(t, n));
  };
  const auto traction = [&](const auto& w, const auto& t) {
    return twice_mu * fe::inner(fe::symgrad(w), fe::outer(t, n)) +
           lambda * (fe::trsymgrad(w) * fe::inner(t, n));
  };

  // Exact non-polynomial forcing / boundary data: increase quadrature order
  // with p. This is a quadrature hint, not the FE approximation degree.
  fe::FeExpressionFunctionWrapper<Dim, Dim> force(bodyForce, p + 5);
  auto wf_stiff = twice_mu * fe::inner(fe::symgrad(u), fe::symgrad(v)) +
                  lambda * (fe::trsymgrad(u) * fe::trsymgrad(v));
  auto wf_IT = bc * traction(u, v);
  auto wf_ITn = half * traction(u, fe::neigh(v));
  auto wf_S = S(u, v);
  auto wf_Sn = -S(u, fe::neigh(v));
  auto wf_F = fe::inner(force, v);

  // Nonhomogeneous Dirichlet data from the 3D manufactured solution.
  fe::FeExpressionFunctionWrapper<Dim, Dim> u_exact(exactDisplacement, p + 5);
  auto wf_F_bnd = S(u_exact, v) - traction(v, u_exact);
  auto wf_F_dirichlet =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  // Boundary cross term for ||u_h - g_D||_jump^2, with accurate integration.
  const uint32_t boundary_error_degree = static_cast<uint32_t>(2 * p + 7);
  fe::FeExpressionFunctionWrapper<Dim, Dim> u_exact_penalty(
      exactDisplacement, boundary_error_degree - p - 1);
  auto wf_boundary_cross_term = S(u_exact_penalty, v);
  auto wf_boundary_cross = fe::skip<Dim>(
      wf_boundary_cross_term, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });

  const Eigen::Index ndof_scalar = fe_space.getBasis().size();
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  assemble::CellManager cell_manager(mesh, fe_space);
  la::SparseMatrix A(dof_handler, la::SparseMatrix::Block, Dim);
  la::SparseMatrix S_matrix(dof_handler, la::SparseMatrix::Block, Dim);
  la::Vector rhs(dof_handler, Dim);
  la::Vector boundary_cross_vec(dof_handler, Dim);

  assemble::WeakFormIntegratorSimplexify integrator(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_F),
      std::tuple(
          &wf_IT, &wf_S, &wf_ITn, &wf_Sn, &wf_F_dirichlet, &wf_boundary_cross));

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integrator.integrate(cell_id);
    const auto* ii = dof_handler.getCellToDof()[cell_id].data();
    A.insertValuesBlocked(
        integrator.getIntegral(&wf_stiff).data(), ii, ii, ndof_scalar);
    const auto& IT = integrator.getIntegral(&wf_IT);
    A.insertValuesBlocked(IT.data(), ii, ii, ndof_scalar);
    A.insertValuesBlocked(IT.data(), ii, ii, ndof_scalar, la::RowMajor);

    const auto& S_loc = integrator.getIntegral(&wf_S);
    A.insertValuesBlocked(S_loc.data(), ii, ii, ndof_scalar);
    S_matrix.insertValuesBlocked(S_loc.data(), ii, ii, ndof_scalar);
    rhs.insertValuesBlocked(
        integrator.getIntegral(&wf_F).data(), ii, ndof_scalar);
    rhs.insertValuesBlocked(
        integrator.getIntegral(&wf_F_dirichlet).data(), ii, ndof_scalar);
    boundary_cross_vec.insertValuesBlocked(
        integrator.getIntegral(&wf_boundary_cross).data(), ii, ndof_scalar);

    const auto& neighbors = mesh.getDualMap()[cell_id];
    for (index_t ni = 0; ni < static_cast<index_t>(neighbors.size()); ++ni) {
      const auto neighbor_id = neighbors[ni];
      const auto* jj = dof_handler.getCellToDof()[neighbor_id].data();
      const auto& ITn = integrator.getIntegral(&wf_ITn, ni);
      A.insertValuesBlocked(ITn.data(), jj, ii, ndof_scalar);
      A.insertValuesBlocked(ITn.data(), ii, jj, ndof_scalar, la::RowMajor);
      const auto& Sn = integrator.getIntegral(&wf_Sn, ni);
      A.insertValuesBlocked(Sn.data(), jj, ii, ndof_scalar);
      S_matrix.insertValuesBlocked(Sn.data(), jj, ii, ndof_scalar);
    }
  }
  A.compress();
  S_matrix.compress();
  rhs.compress();
  boundary_cross_vec.compress();

  la::Vector solution(dof_handler, Dim);
  la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver.setOperators(A);
  solver.solve(rhs, solution);
  if (solver.getConvergenceReason() <= 0) {
    throw std::runtime_error("Elasticity solver did not converge");
  }

  const auto components = la::extractAllComponents<Dim>(solution, dof_handler);
  const uint32_t error_degree = static_cast<uint32_t>(2 * p + 7);
  double l2_squared = 0.0;
  for (std::size_t c = 0; c < Dim; ++c) {
    fe::FeExpressionFunctionWrapper<Dim> exact_component(
        [c](const auto& x) { return exactDisplacement(x)[c]; }, p + 3);
    const double e_c = assemble::dg::computeL2Error(
        mesh, cell_manager, dof_handler, components[c], exact_component,
        error_degree);
    l2_squared += e_c * e_c;
  }

  fe::FeExpressionFunctionWrapper<Dim, Dim> exact_grad0(
      [](const auto& x) { return exactGradientRow(x, 0); }, p + 3);
  fe::FeExpressionFunctionWrapper<Dim, Dim> exact_grad1(
      [](const auto& x) { return exactGradientRow(x, 1); }, p + 3);
  fe::FeExpressionFunctionWrapper<Dim, Dim> exact_grad2(
      [](const auto& x) { return exactGradientRow(x, 2); }, p + 3);
  auto grad_h0 = fe::grad_proj(components[0], fe_space, dof_handler);
  auto grad_h1 = fe::grad_proj(components[1], fe_space, dof_handler);
  auto grad_h2 = fe::grad_proj(components[2], fe_space, dof_handler);
  auto g0 = grad_h0 - exact_grad0;
  auto g1 = grad_h1 - exact_grad1;
  auto g2 = grad_h2 - exact_grad2;
  auto d00 = fe::spatial_component<0>(g0);
  auto d11 = fe::spatial_component<1>(g1);
  auto d22 = fe::spatial_component<2>(g2);
  auto shear01 = fe::spatial_component<1>(g0) + fe::spatial_component<0>(g1);
  auto shear02 = fe::spatial_component<2>(g0) + fe::spatial_component<0>(g2);
  auto shear12 = fe::spatial_component<2>(g1) + fe::spatial_component<1>(g2);
  auto h1_density = fe::inner(g0, g0) + fe::inner(g1, g1) + fe::inner(g2, g2);
  auto strain_squared =
      d00 * d00 + d11 * d11 + d22 * d22 +
      half * (shear01 * shear01 + shear02 * shear02 + shear12 * shear12);
  auto div_error = d00 + d11 + d22;
  auto elastic_density =
      twice_mu * strain_squared + lambda * div_error * div_error;

  const double h1_squared = assemble::dg::integrateFeExpression(
      mesh, cell_manager, h1_density, error_degree);
  const double elastic_volume_squared = assemble::dg::integrateFeExpression(
      mesh, cell_manager, elastic_density, error_degree);

  // The penalty quadratic form is the exact FE jump integral, with the
  // same diameter scaling and symmetric tensor jump as the stiffness operator.
  la::Vector Su(dof_handler, Dim);
  S_matrix.vmult(solution, Su);
  const double discrete_penalty_squared = la::dot(solution, Su);
  const double boundary_cross = la::dot(solution, boundary_cross_vec);
  const double exact_boundary_penalty = integrateExactBoundaryPenalty(
      mesh, cell_manager, p, half_penalty_scale, error_degree);
  const double penalty_squared =
      discrete_penalty_squared - 2.0 * boundary_cross + exact_boundary_penalty;

  Errors errors;
  errors.l2 = assemble::dg::sqrtNonNegative(l2_squared);
  errors.broken_h1 = assemble::dg::sqrtNonNegative(h1_squared);
  errors.jump = assemble::dg::sqrtNonNegative(penalty_squared);
  errors.elastic_dg =
      assemble::dg::sqrtNonNegative(elastic_volume_squared + penalty_squared);
  errors.cells = mesh.numCells();
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    errors.h = std::max(errors.h, cell_manager.getCell(cell_id).diameter());
  }
  return errors;
}

}  // namespace

int main(int argc, char* argv[]) {
  using namespace vulpes;
  mpi::MpiHandle::init(&argc, &argv);

  if (argc > 1 && elasticity_example::detail::isHelpFlag(argv[1])) {
    elasticity_example::printUsage3D(argv[0]);
    return 0;
  }

  const auto cfg = elasticity_example::parseElasticityParameters(argc, argv);
  if (cfg.mesh_kind != "hexa" && cfg.mesh_kind != "tet" &&
      cfg.mesh_kind != "voro_cubes") {
    std::cerr << "ERROR: unsupported 3D mesh kind '" << cfg.mesh_kind
              << "'.\n";
    elasticity_example::printMeshKindOptions3D();
    return 1;
  }

  const bool imported_mesh = cfg.mesh_kind == "voro_cubes";
  if (imported_mesh && cfg.n_lvls > 7) {
    std::cerr << "ERROR: voro_cubes supports at most 7 levels "
                 "(64 through 4096 cells).\n";
    return 1;
  }

  const index_t order = cfg.order;
  const index_t n_lvls = cfg.n_lvls;
  std::cout << "order: " << order << "\n";
  std::cout << "nlvls: " << n_lvls << "\n";
  std::cout << "mesh_kind: " << cfg.mesh_kind << "\n";
  std::cout << "Elasticity " << Dim << "D | lambda=" << lambda_value
            << " mu=" << mu_value << " C_gamma=" << C_gamma << "\n";

  std::vector<double> h_vec;
  std::vector<double> l2_errors;
  std::vector<double> broken_h1_errors;
  std::vector<double> jump_errors;
  std::vector<double> elastic_dg_errors;
  const auto levels = static_cast<std::size_t>(n_lvls);
  h_vec.reserve(levels);
  l2_errors.reserve(levels);
  broken_h1_errors.reserve(levels);
  jump_errors.reserve(levels);
  elastic_dg_errors.reserve(levels);

  index_t n = 2;
  for (index_t level = 0; level < n_lvls; ++level) {
    const auto mesh = makeMesh(n, cfg.mesh_kind, level);
    const Errors e = solve(mesh, order);
    h_vec.push_back(e.h);
    l2_errors.push_back(e.l2);
    broken_h1_errors.push_back(e.broken_h1);
    jump_errors.push_back(e.jump);
    elastic_dg_errors.push_back(e.elastic_dg);

    std::cout << "Level " << level + 1;
    if (!imported_mesh) {
      std::cout << ": n=" << n << ", cells=";
    } else {
      std::cout << ": cells=";
    }
    std::cout << e.cells
              << ", h=" << e.h << ", L2=" << e.l2
              << ", H1_broken=" << e.broken_h1 << ", jump_penalty=" << e.jump
              << ", elastic_DG=" << e.elastic_dg << "\n";

    // As in Laplacian: approximately double the total cell count per level.
    if (!imported_mesh && level + 1 < n_lvls) {
      const double next =
          std::round(static_cast<double>(n) * std::pow(2.0, 1.0 / Dim));
      if (!std::isfinite(next) ||
          next > static_cast<double>(std::numeric_limits<index_t>::max()) ||
          next <= static_cast<double>(n)) {
        throw std::runtime_error("Invalid Cartesian mesh refinement size");
      }
      n = static_cast<index_t>(next);
    }
  }

  postprocessing::printConvergenceTable(
      h_vec,
      {{"L2_integral", l2_errors},
       {"H1_broken", broken_h1_errors},
       {"jump_penalty", jump_errors},
       {"elastic_DG", elastic_dg_errors}},
      cfg.output_path,
      "convergence_3d_p" + std::to_string(order) + "_" + cfg.mesh_kind);

  return 0;
}
