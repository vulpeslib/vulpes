// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#include <chrono>
#include <fstream>
#include <iostream>
#include <regex>

#include <nlohmann/json.hpp>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_gauss.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

using real_t = double;
using index_t = int32_t;
using namespace vulpes;
using json = nlohmann::json;

geometry::Mesh2D<real_t, index_t> getMesh2D(const std::string& path) {
  if (path.ends_with(".vtk") || path.ends_with(".vtu")) {
    return geometry::mesh2d::read<real_t, index_t>(path);
  } else if (std::smatch match;
             std::regex_match(path, match, std::regex("^cartesian(\\d+)$"))) {
    index_t n = std::stoi(match[1]);
    return geometry::mesh2d::rectangle<real_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {n, n}, false);
  } else {
    std::cout << "ERROR: cannot handle mesh " << path << std::endl;
    std::exit(-1);
  }
  return {};
}

geometry::Mesh3D<real_t, index_t> getMesh3D(const std::string& path) {
  if (path.ends_with(".vtu")) {
    return geometry::mesh3d::readVTU<real_t, index_t>(path);
  } else if (std::smatch match;
             std::regex_match(path, match, std::regex("^cartesian(\\d+)$"))) {
    index_t n = std::stoi(match[1]);
    return geometry::mesh3d::rect_cuboid<real_t, index_t>(
        {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {n, n, n}, false);
  } else {
    std::cout << "ERROR: cannot handle mesh " << path << std::endl;
    std::exit(-1);
  }
  return {};
}

struct DiffusionInfo {
  std::size_t seed;
  double lower;
  double upper;
};

void solve(
    la::SparseMatrix& A,
    la::Vector& rhs,
    la::Vector& x,
    la::Vector& residual,
    const std::string& out_filename,
    const std::vector<double>& thetas,
    std::size_t ncells,
    std::size_t order) {
  if (true) {
    la::LinearSolver solver(la::LinearSolver::CG, la::LinearSolver::BoomerAMG);
    solver.setNormType(KSP_NORM_PRECONDITIONED);
    solver.setOperators(A);
    solver.setMaxIterations(1000);
    const auto ndof = A.getSize()[0];

    std::ofstream fout(out_filename);
    fout << "theta,mrs,agg,smooth,subit,rn,prn,it,dt,ncells,order,ndof"
         << std::endl;
    for (uint nagg : {0}) {
      for (int smooth : {6, 12, 13}) {
        for (const auto& theta : thetas) {
          for (double max_row_sum : {0.9}) {
            for (uint max_iter : {1}) {
              x.zero();
              solver.setOptionsBoomerAMG(
                  la::DataBoomerAMG{
                      .strong_threshold = theta,
                      .max_row_sum = max_row_sum,
                      .aggressive_coarsening_num_levels = nagg,
                      .relaxation_type_up =
                          la::DataBoomerAMG::RelaxationType(smooth),
                      .relaxation_type_down =
                          la::DataBoomerAMG::RelaxationType(smooth),
                      .max_iter = max_iter});
              const auto t0 = std::chrono::high_resolution_clock::now();
              solver.solve(rhs, x);
              const auto t1 = std::chrono::high_resolution_clock::now();
              const auto dt =
                  std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                      .count();

              A.vmult(x, residual);
              residual.add(-1.0, rhs);
              const double rn = residual.norm();
              const auto nit = solver.getIterationCount();
              const double prn = solver.getResidualNorm();
              fout << theta << "," << max_row_sum << "," << nagg << ","
                   << smooth << "," << max_iter << "," << rn << "," << prn
                   << "," << nit << "," << dt / 1.e6 << "," << ncells << ","
                   << order << "," << ndof << std::flush << std::endl;
            }
          }
        }
      }
    }
  } else {
    la::LinearSolver solver(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver.setOperators(A);
    solver.solve(rhs, x);
  }
}

void pooling(
    la::SparseMatrix& A,
    index_t pooling_size,
    const std::string& out_filename) {
  const auto ps2 = pooling_size * pooling_size;
  std::vector<PetscScalar> system_matrix_view(ps2, 0.0),
      system_matrix_view_max_pp(ps2, 0.0), system_matrix_view_max_np(ps2, 0.0);
  std::vector<PetscInt> system_matrix_view_count(ps2, 0);

  const auto& petsc_matrix = A.getPetscMatrix();
  PetscInt ncols;
  const PetscInt* cols;
  const PetscScalar* vals;

  const PetscInt n = A.getSize()[0];
  const PetscInt q = n / pooling_size;
  const PetscInt q1 = q + 1;
  const PetscInt p = n % pooling_size;
  const PetscInt t = q1 * p;

  for (PetscInt i = 0; i < n; ++i) {
    if (MatGetRow(petsc_matrix, i, &ncols, &cols, &vals) != 0) {
      std::cout << "MatGetRow ierr" << std::endl;
      std::exit(1);
    }
    const auto bin_row = (i < t) ? (i / q1) : ((i - t) / q + p);
    for (PetscInt j = 0; j < ncols; ++j) {
      const PetscInt col = cols[j];
      const auto bin_col = (col < t) ? (col / q1) : ((col - t) / q + p);
      const auto flat_bin = pooling_size * bin_row + bin_col;
      system_matrix_view[flat_bin] += vals[j];
      system_matrix_view_count[flat_bin] += 1;

      system_matrix_view_max_pp[flat_bin] = std::max(
          std::max(vals[j], PetscScalar(0.0)),
          system_matrix_view_max_pp[flat_bin]);
      system_matrix_view_max_np[flat_bin] = std::max(
          std::max(-vals[j], PetscScalar(0.0)),
          system_matrix_view_max_np[flat_bin]);
    }
    if (MatRestoreRow(petsc_matrix, i, &ncols, &cols, &vals) != 0) {
      std::cout << "MatRestoreRow ierr" << std::endl;
      std::exit(1);
    }
  }

  std::ofstream fout(out_filename);
  fout << "view_size,view,view_count,view_max_pp,view_max_np\n";
  fout << pooling_size << ",";
  print(fout, system_matrix_view, ";", ",");
  print(fout, system_matrix_view_count, ";", ",");
  print(fout, system_matrix_view_max_pp, ";", ",");
  print(fout, system_matrix_view_max_np, ";");
}

template <std::size_t dim>
void assembleAndSolve(
    const std::string& out_filename,
    std::size_t problem_id,
    index_t max_dofs,
    const auto& mesh,
    std::size_t order,
    double penalty,
    const DiffusionInfo& diff_info,
    const std::vector<double>& thetas,
    index_t pooling_size) {
  if (problem_id == 0) {
    std::mt19937 generator(diff_info.seed);
    std::uniform_real_distribution<double> dist(
        diff_info.lower, diff_info.upper);
    std::vector<double> mu_values;
    for (index_t i = 0; i < mesh.numCells(); ++i) {
      mu_values.push_back(std::pow(10.0, dist(generator)));
    }

    fe::FeSpaceModalLegendreDQ<dim> fe_space(order);
    fe::TrialFunction u(fe_space);
    fe::TestFunction v(fe_space);
    fe::FeExpressionConstant<dim> half(0.5);
    fe::FeExpressionCellConstant<dim> mu(
        [&mu_values](const auto& fe_values, const auto&) {
          return mu_values[fe_values.getCellId()];
        });
    auto gamma = assemble::dg::createPenaltyExpression<dim>(order, penalty);
    fe::FeExpressionCellConstantNeedNeigh<dim> bc(
        [](const auto& fe_values, const auto&) {
          return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
        });
    fe::FeExpressionCellConstantNeedNeigh<dim> mu_avg(
        [&mu_values](const auto& fe_values, const auto&) {
          const auto mu = mu_values[fe_values.getCellId()];
          if (fe_values.hasFaceNeigh()) {
            const auto mu_n = mu_values[fe_values.neighValues().getCellId()];
            return 2.0 / (1. / mu + 1. / mu_n);
          } else {
            return mu;
          }
        });
    fe::FeExpressionFunctionWrapper<dim> force(
        [](const auto& pt) {
          return 8.0 * M_PI * M_PI * std::sin(2 * M_PI * pt[0]) *
                 std::sin(2 * M_PI * pt[1]);
        },
        order);
    fe::FeExpressionFunctionWrapper<dim> u_exact_expr(
        [](const auto& pt) {
          return std::sin(2 * M_PI * pt[0]) * std::sin(2 * M_PI * pt[1]);
        },
        order);
    auto n = fe::normal(fe_space);
    auto wf_stiff = mu * fe::inner(fe::grad(u), fe::grad(v));
    auto wf_F = force * v;
    auto wf_IA = bc * (mu_avg * fe::inner(n, fe::grad(u)) * v);
    auto wf_SA = gamma * (mu_avg * u * v);
    auto wf_IAn = half * (mu_avg * fe::inner(n, fe::grad(u)) * fe::neigh(v));
    auto wf_SAn = -(gamma * (mu_avg * u * fe::neigh(v)));
    auto wf_F_bnd = u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v)));
    auto wf_F_dirichlet =
        fe::skip<dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
          return !fe_values.hasFaceNeigh();
        });

    const index_t ndofs = mesh.numCells() * fe_space.getBasis().size();
    if (ndofs > max_dofs) {
      std::cout << "mesh.numCells(): " << mesh.numCells() << std::endl;
      std::cout << "order: " << order << std::endl;
      std::cout << "fe_space.getBasis().size(): " << fe_space.getBasis().size()
                << std::endl;
      std::cout << "dim: " << dim << std::endl;
      std::cout << "WARNING: exceeding max dofs " << ndofs << " / " << max_dofs
                << std::endl;
      return;
    }

    assemble::CellManager cell_manager(mesh, fe_space);
    dofs::DofHandler dof_handler(mesh);
    dof_handler.distributeDofs(fe_space);

    assemble::WeakFormIntegratorSimplexify integrator_simplexify(
        mesh, cell_manager, std::tuple(&wf_F),
        std::tuple(&wf_IAn, &wf_SAn, &wf_F_dirichlet));
    assemble::WeakFormIntegratorQFree integrator_qfree(
        mesh, cell_manager, std::tuple(&wf_stiff), std::tuple(&wf_IA, &wf_SA));

    la::SparseMatrix A(dof_handler), Mprj(dof_handler);
    la::Vector rhs(dof_handler), x(dof_handler), residual(dof_handler);

    const Eigen::Index ndof = fe_space.getBasis().size();
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator_simplexify.integrate(cell_id);
      integrator_qfree.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();
      const auto& I = integrator_qfree.getIntegrals();
      A.insertValues(&I(0, 0, 0), ii, ii, ndof);

      const auto& IFq = integrator_qfree.getFaceIntegrals();
      A.insertValues(&IFq(0, 0, 0), ii, ii, ndof);
      A.insertValues(&IFq(0, 0, 0), ii, ii, ndof, la::RowMajor);
      A.insertValues(&IFq(0, 0, 1), ii, ii, ndof);

      const auto& rhsloc = integrator_simplexify.getRhsIntegrals();
      const auto& rhsloc_bnd = integrator_simplexify.getRhsFaceIntegrals();
      rhs.insertValues(&rhsloc(0, 0), ii, ndof);
      rhs.insertValues(&rhsloc_bnd(0, 0), ii, ndof);

      const auto& IFn = integrator_simplexify.getFaceIntegralsNeigh();
      const auto n_neighs = mesh.getDualMap()[cell_id].size();
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
        const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
        A.insertValues(&IFn(0, 0, 0, ni), ii, iin, ndof);
        A.insertValues(&IFn(0, 0, 0, ni), iin, ii, ndof, la::RowMajor);
        A.insertValues(&IFn(0, 0, 1, ni), ii, iin, ndof);
      }
    }
    A.compress();
    rhs.compress();
    if (pooling_size > 0) {
      pooling(A, pooling_size, out_filename);
    } else {
      solve(A, rhs, x, residual, out_filename, thetas, mesh.numCells(), order);
    }
  } else if (problem_id == 1) {
    std::mt19937 generator(diff_info.seed);
    std::uniform_real_distribution<double> dist(
        diff_info.lower, diff_info.upper);
    std::vector<double> young_values;
    for (index_t i = 0; i < mesh.numCells(); ++i) {
      young_values.push_back(std::pow(10.0, dist(generator)));
    }

    using FeSpace = fe::FeSpaceModalLegendreDQ<dim>;
    FeSpace fe_space(order);
    fe::TrialFunction<FeSpace, 0, dim> u(fe_space);
    fe::TestFunction<FeSpace, 0, dim> v(fe_space);
    constexpr double poisson_ratio = 0.29;

    fe::FeExpressionCellConstantNeedNeigh<dim> lambda_avg(
        [&young_values](const auto& fe_values, const auto&) {
          const auto E = young_values[fe_values.getCellId()];
          const auto other =
              poisson_ratio / (1 - 2.0 * poisson_ratio) / (1 + poisson_ratio);
          const auto lambda = E * other;
          if (fe_values.hasFaceNeigh()) {
            const auto En = young_values[fe_values.neighValues().getCellId()];
            const auto lambdan = En * other;
            return 2.0 / (1. / lambda + 1. / lambdan);
          } else {
            return lambda;
          }
        });

    fe::FeExpressionCellConstantNeedNeigh<dim> twice_mu_avg(
        [&young_values](const auto& fe_values, const auto&) {
          const auto E = young_values[fe_values.getCellId()];
          const auto other = 1 / 2.0 / (1 + poisson_ratio);
          const auto mu = E * other;
          if (fe_values.hasFaceNeigh()) {
            const auto En = young_values[fe_values.neighValues().getCellId()];
            const auto mu_n = En * other;
            return 2.0 / (1. / mu + 1. / mu_n);
          } else {
            return mu;
          }
        });

    fe::FeExpressionCellConstantNeedNeigh<dim> lambda_plus_twice_mu_avg(
        [&young_values](const auto& fe_values, const auto&) {
          const auto E = young_values[fe_values.getCellId()];
          const auto other_mu = 1 / 2.0 / (1 + poisson_ratio);
          const auto other_lambda =
              poisson_ratio / (1 - 2.0 * poisson_ratio) / (1 + poisson_ratio);
          const auto mu = E * other_mu;
          const auto lambda = E * other_lambda;
          if (fe_values.hasFaceNeigh()) {
            const auto En = young_values[fe_values.neighValues().getCellId()];
            const auto mu_n = En * other_mu;
            const auto lambda_n = En * other_lambda;
            const auto mu_avg = 2.0 / (1. / mu + 1. / mu_n);
            const auto lamdba_avg = 2.0 / (1. / lambda + 1. / lambda_n);
            return lamdba_avg + 2.0 * mu_avg;
          } else {
            return lambda + 2.0 * mu;
          }
        });

    fe::FeExpressionConstant<dim> half(0.5);
    auto gamma = assemble::dg::createPenaltyExpression<dim>(order, penalty);
    fe::FeExpressionCellConstant<dim> bc(
        [](const auto& fe_values, const auto&) {
          return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
        });

    fe::FeExpressionFunctionWrapper<dim, dim> force(
        [&](const auto& p) {
          constexpr double pi = M_PI;
          if constexpr (dim == 3) {
            return Eigen::Vector3d{
                sin(2. * pi * p[0]) * sin(2. * pi * p[1]) * sin(2. * pi * p[2]),
                sin(2. * pi * p[0]) * sin(2. * pi * p[1]) * sin(2. * pi * p[2]),
                sin(2. * pi * p[0]) * sin(2. * pi * p[1]) *
                    sin(2. * pi * p[2])};
          } else {
            return Eigen::Vector2d{
                sin(2. * pi * p[0]) * sin(2. * pi * p[1]),
                sin(2. * pi * p[0]) * sin(2. * pi * p[1])};
          }
        },
        order);

    fe::FeExpressionFunctionWrapper<dim, dim> u_ex(
        [&](const auto&) { return Eigen::Vector<real_t, dim>::Zero(); }, order);

    auto n = fe::normal(fe_space);

    const auto S = [&](auto&& w, auto&& t) {
      return gamma * (lambda_plus_twice_mu_avg *
                      (fe::inner(w, t) + fe::inner(w, n) * fe::inner(t, n)));
    };
    const auto IT = [&](auto&& w, auto&& t) {
      return twice_mu_avg * fe::inner(fe::symgrad(w), fe::outer(t, n)) +
             lambda_avg * (fe::trsymgrad(w) * fe::inner(t, n));
    };

    auto wf_stiff = twice_mu_avg * fe::inner(fe::symgrad(u), fe::symgrad(v)) +
                    lambda_avg * (fe::trsymgrad(u) * fe::trsymgrad(v));

    auto wf_IT = bc * IT(u, v);
    auto wf_S = S(u, v);
    auto wf_Sn = -S(u, fe::neigh(v));
    auto wf_ITn = half * IT(u, fe::neigh(v));

    auto wf_F = fe::inner(force, v);
    auto wf_F_bnd = S(u_ex, v) - IT(v, u_ex);
    auto wf_F_dir =
        fe::skip<dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
          return !fe_values.hasFaceNeigh();
        });

    const index_t ndofs = mesh.numCells() * fe_space.getBasis().size() * dim;
    if (ndofs > max_dofs) {
      std::cout << "mesh.numCells(): " << mesh.numCells() << std::endl;
      std::cout << "order: " << order << std::endl;
      std::cout << "fe_space.getBasis().size(): " << fe_space.getBasis().size()
                << std::endl;
      std::cout << "dim: " << dim << std::endl;
      std::cout << "WARNING: exceeding max dofs " << ndofs << " / " << max_dofs
                << std::endl;
      return;
    }

    const Eigen::Index ndof_comp = fe_space.getBasis().size();

    dofs::DofHandler dof_handler(mesh);
    dof_handler.distributeDofs(fe_space);
    assemble::CellManager cell_manager(mesh, fe_space);

    la::SparseMatrix A(dof_handler, la::SparseMatrix::Block, dim);
    la::Vector rhs(dof_handler, dim);
    la::Vector x(dof_handler, dim);
    la::Vector residual(dof_handler, dim);

    std::cout << "ndofs:" << x.getSize() << std::endl;

    assemble::WeakFormIntegratorSimplexify int_simplexify(
        mesh, cell_manager, std::tuple(&wf_F), std::tuple(&wf_F_dir));
    assemble::WeakFormIntegratorQFree int_qfree(
        mesh, cell_manager, std::tuple(&wf_stiff),
        std::tuple(&wf_IT, &wf_S, &wf_ITn, &wf_Sn));

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      PROFILE(int_simplexify.integrate(cell_id));
      PROFILE(int_qfree.integrate(cell_id));

      const auto cell_id_str = std::to_string(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();

      A.insertValuesBlocked(
          int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof_comp);

      const auto Floc = int_simplexify.getIntegral(&wf_F);
      const auto Floc_bnd = int_simplexify.getIntegral(&wf_F_dir);
      rhs.insertValuesBlocked(Floc.data(), ii, ndof_comp);
      rhs.insertValuesBlocked(Floc_bnd.data(), ii, ndof_comp);

      A.insertValuesBlocked(
          int_qfree.getIntegral(&wf_IT).data(), ii, ii, ndof_comp);
      A.insertValuesBlocked(
          int_qfree.getIntegral(&wf_IT).data(), ii, ii, ndof_comp,
          la::RowMajor);
      A.insertValuesBlocked(
          int_qfree.getIntegral(&wf_S).data(), ii, ii, ndof_comp);

      for (index_t ni = 0; ni < mesh.getDualMap()[cell_id].size(); ++ni) {
        const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
        const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
        A.insertValuesBlocked(
            int_qfree.getIntegral(&wf_ITn, ni).data(), ii, iin, ndof_comp);
        A.insertValuesBlocked(
            int_qfree.getIntegral(&wf_ITn, ni).data(), iin, ii, ndof_comp,
            la::RowMajor);
        A.insertValuesBlocked(
            int_qfree.getIntegral(&wf_Sn, ni).data(), ii, iin, ndof_comp);
      }
    }

    A.compress();
    rhs.compress();

    if (pooling_size > 0) {
      pooling(A, pooling_size, out_filename);
    } else {
      solve(A, rhs, x, residual, out_filename, thetas, mesh.numCells(), order);
    }
  } else {
    std::cout << "ERROR: unknown problem id" << problem_id << std::endl;
    std::exit(-1);
  }
}

json parseCmdOptions(int argc, char* argv[]) {
  std::string filename = "./settings.json";
  if (argc > 1) {
    filename = std::string(argv[1]);
  } else {
    std::cout << "ERROR: argc <= 0" << std::endl;
    std::exit(-1);
  }

  std::cout << "Using as settings file: " << filename << std::endl;

  std::ifstream f(filename);
  if (!f) {
    std::cout << "ERROR: cannot open file " << filename << std::endl;
    std::exit(-1);
  }
  json settings = json::parse(f);
  settings["filename"] = filename;
  return settings;
}

int main(int argc, char* argv[]) {
  const auto settings = parseCmdOptions(argc, argv);
  mpi::MpiHandle::init(&argc, &argv);

  const std::string mesh_path = settings["mesh_path"];

  index_t order = settings["order"];
  double penalty = settings["penalty"];
  DiffusionInfo mu_info = {
      .seed = settings["seed"],
      .lower = settings["mu_lower"],
      .upper = settings["mu_upper"],
  };
  std::vector<double> thetas;
  const double theta0 = settings.contains("theta_lower")
                            ? settings["theta_lower"].get<double>()
                            : 0.25;
  const double theta1 = settings.contains("theta_upper")
                            ? settings["theta_upper"].get<double>()
                            : 0.25;
  const double thetad = settings.contains("theta_delta")
                            ? settings["theta_delta"].get<double>()
                            : 1.0;

  for (double t = theta0; t <= theta1; t += thetad) {
    thetas.push_back(t);
  }
  const auto filename = settings["filename"].get<std::string>() + ".csv";
  const index_t max_dofs = settings.contains("max_dofs")
                               ? settings["max_dofs"].get<index_t>()
                               : std::numeric_limits<index_t>::max();
  const index_t pooling_size = settings.contains("pooling_size")
                                   ? settings["pooling_size"].get<index_t>()
                                   : 0;

  const std::size_t dim =
      settings.contains("dim") ? settings["dim"].get<std::size_t>() : 2;

  const std::size_t problem =
      settings.contains("problem") ? settings["problem"].get<std::size_t>() : 0;

  std::cout << "mesh:" << mesh_path << std::endl;

  if (dim == 2) {
    const auto mesh = getMesh2D(mesh_path);
    assembleAndSolve<2>(
        filename, problem, max_dofs, mesh, order, penalty, mu_info, thetas,
        pooling_size);
  } else if (dim == 3) {
    const auto mesh = getMesh3D(mesh_path);
    assembleAndSolve<3>(
        filename, problem, max_dofs, mesh, order, penalty, mu_info, thetas,
        pooling_size);
  } else {
    std::cout << "ERROR: unhandled dim: " << dim << std::endl;
  }

  return 0;
}
