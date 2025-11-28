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

// Author: Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>

#include <chrono>
#include <iostream>

#include <nlohmann/json.hpp>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/timeintegration/solverfkpp.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

using json = nlohmann::json;

using real_t = double;
using index_t = int32_t;
using namespace vulpes;

// Problem Dimension
constexpr std::size_t Dim = 3;

// Convergence
constexpr bool compute_convergence = true;

constexpr bool print_solution = false;

// Parser for settings file
json parseCmdOptions(int argc, char* argv[]) {
  std::string filename = "./settings.json";
  if (argc > 1) {
    filename = std::string(argv[1]);
  }

  std::cout << "Using as settings file: " << filename << std::endl;

  std::ifstream f(filename);
  if (!f) {
    std::cout << "ERROR: cannot open file " << filename << std::endl;
    std::exit(-1);
  }
  json settings = json::parse(f);
  return settings;
}

// Function to generate Cartesian meshes in 2D or 3D
template <std::size_t Dim>
auto getCartesianMeshes(const auto& settings, bool tet_elem = false) {
  using MeshType = std::conditional_t<
      Dim == 2, geometry::Mesh2D<real_t, index_t>,
      std::conditional_t<Dim == 3, geometry::Mesh3D<real_t, index_t>, void>>;
  std::vector<MeshType> meshes;
  index_t n = 2;
  if constexpr (compute_convergence) {
    const index_t n_lvls = settings["Mesh information"]["convergence_levels"];
    for (index_t lvl = 0; lvl < n_lvls; lvl = lvl + 2) {
      if constexpr (Dim == 2) {
        meshes.push_back(
            geometry::mesh2d::rectangle<real_t, index_t>(
                {0.0, 0.0}, {1.0, 1.0}, {n, n}, tet_elem));
      } else if constexpr (Dim == 3) {
        meshes.push_back(
            geometry::mesh3d::rect_cuboid<real_t, index_t>(
                {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {n, n, n}, tet_elem));
      }
      n = static_cast<index_t>(std::ceil(n * std::cbrt(2)));
    }
  } else {
    const index_t n_el = settings["Mesh information"]["N_elements"];
    meshes.push_back(
        geometry::mesh3d::rect_cuboid<real_t, index_t>(
            {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {n_el, n_el, n_el}, tet_elem));
  }
  return meshes;
}

auto getPolyMeshes2D(const std::string& base_path) {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  for (index_t nel : {8, 16, 32, 64, 128, 256, 512}) {
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        base_path + "/Mesh_P_" + std::to_string(nel) + ".vtk"));
  }
  return meshes;
}

struct ProbInfo {
  double errL2;
  double errDG;
  double h;
};

ProbInfo solveAndComputeError(
    const auto& settings, const auto& mesh, std::size_t order) {
  // Time parameters
  const real_t t0 = settings["Space-time discretization"]["Initial time"];
  const real_t T = settings["Space-time discretization"]["Simulation time"];
  const real_t dt = settings["Space-time discretization"]["Dt"];
  const real_t theta = settings["Space-time discretization"]["theta"];

  real_t t = t0;

  // Reaction parameter
  const real_t alpha = settings["Problem parameters"]["alpha"];
  // Isotropic diffusion parameter
  const real_t d_ext = settings["Problem parameters"]["d_ext"];

  std::cout << "Time integrator settings:" << std::endl;
  std::cout << "  - t0 = " << t0 << std::endl
            << "  - T = " << T << std::endl
            << "  - dt = " << dt << std::endl
            << "  - theta = " << theta << std::endl;

  std::cout << "Problem setup:" << std::endl
            << "  - alpha = " << alpha << std::endl
            << "  - d_ext = " << d_ext << std::endl;

  // FE setup
  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> half(0.5);
  fe::FeExpressionConstant<Dim> alpha_expr(alpha);
  fe::FeExpressionConstant<Dim> d_ext_expr(d_ext);
  auto gamma = assemble::dg::createPenaltyExpression<Dim>(order, 10);
  fe::FeExpressionCellConstant<Dim> bc([](const auto& fe_values, const auto&) {
    return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
  });

  // Force and exact solution expressions
  fe::FeExpressionFunctionWrapper<Dim> force_expr(
      [&t, &alpha](const auto& pt) {
        return (std::cos(M_PI * pt[0]) * std::cos(M_PI * pt[1]) *
                std::cos(M_PI * pt[2])) *
                   std::exp(-t) * (3.0 * M_PI * M_PI - 1.0 - 0.1) +
               0.1 *
                   (std::cos(M_PI * pt[0]) * std::cos(M_PI * pt[1]) *
                    std::cos(M_PI * pt[2])) *
                   std::exp(-t) *
                   (std::cos(M_PI * pt[0]) * std::cos(M_PI * pt[1]) *
                    std::cos(M_PI * pt[2])) *
                   std::exp(-t);
      },
      order);
  fe::FeExpressionFunctionWrapper<Dim> u_exact_expr(
      [&t, &alpha](const auto& pt) {
        return (std::cos(M_PI * pt[0]) * std::cos(M_PI * pt[1]) *
                std::cos(M_PI * pt[2])) *
               std::exp(-t);
      },
      order);

  // Weak forms
  auto n = fe::normal(fe_space);
  auto wf_stiff = d_ext_expr * fe::inner(fe::grad(u), fe::grad(v));
  auto wf_mass = u * v;  // linear reaction term
  auto wf_reaction = alpha_expr * u * v;
  auto wf_F = force_expr * v;
  auto wf_IA = d_ext_expr * bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = d_ext_expr * half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  auto wf_F_0_bnd =
      u_exact_expr * (gamma * v - d_ext_expr * fe::inner(n, fe::grad(v)));
  auto wf_F_0_dirichlet =
      fe::skip<Dim>(wf_F_0_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  auto wf_proj = u_exact_expr * v;  // For projection in the correct subspace

  // FE assembly objects
  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  const Eigen::Index ndof = fe_space.getBasis().size();

  // Matrix assembly
  assemble::WeakFormIntegratorSimplexify integrator_simplexify(
      mesh, cell_manager, std::tuple(&wf_F, &wf_proj),
      std::tuple(&wf_IAn, &wf_SAn, &wf_F_0_dirichlet));
  assemble::WeakFormIntegratorQFree integrator_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_reaction),
      std::tuple(&wf_IA, &wf_SA));

  la::SparseMatrix A(dof_handler), dGA(dof_handler), Mprj(dof_handler),
      M(dof_handler);
  la::Vector u_old(dof_handler), F_old(dof_handler);
  {
    la::Vector rhs_proj(dof_handler);
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator_simplexify.integrate(cell_id);
      integrator_qfree.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();
      const auto& I = integrator_qfree.getIntegrals();
      A.insertValues(&I(0, 0, 0), ii, ii, ndof);
      dGA.insertValues(&I(0, 0, 0), ii, ii, ndof);
      Mprj.insertValues(&I(0, 0, 1), ii, ii, ndof);
      M.insertValues(&I(0, 0, 2), ii, ii, ndof);

      const auto& IFq = integrator_qfree.getFaceIntegrals();
      A.insertValues(&IFq(0, 0, 0), ii, ii, ndof);
      A.insertValues(&IFq(0, 0, 0), ii, ii, ndof, la::RowMajor);
      dGA.insertValues(&IFq(0, 0, 1), ii, ii, ndof);
      A.insertValues(&IFq(0, 0, 1), ii, ii, ndof);

      const auto& IFn = integrator_simplexify.getFaceIntegralsNeigh();
      const auto n_neighs = mesh.getDualMap()[cell_id].size();
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
        const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
        A.insertValues(&IFn(0, 0, 0, ni), ii, iin, ndof);
        A.insertValues(&IFn(0, 0, 0, ni), iin, ii, ndof, la::RowMajor);
        A.insertValues(&IFn(0, 0, 1, ni), ii, iin, ndof);
        dGA.insertValues(&IFn(0, 0, 1, ni), ii, iin, ndof);
      }

      // Projection of initial condition
      const auto& rhsloc = integrator_simplexify.getRhsIntegrals();
      const auto& rhsloc_bnd = integrator_simplexify.getRhsFaceIntegrals();
      F_old.insertValues(&rhsloc(0, 0), ii, ndof);
      F_old.insertValues(&rhsloc_bnd(0, 0), ii, ndof);
      rhs_proj.insertValues(&rhsloc(0, 1), ii, ndof);
    }
    rhs_proj.compress();
    A.compress();
    dGA.compress();
    Mprj.compress();
    M.compress();
    F_old.compress();

    la::LinearSolver solver_proj(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver_proj.setOperators(Mprj);
    solver_proj.solve(rhs_proj, u_old);
  }

  la::Vector u_oold(dof_handler);
  {
    real_t t_save = t;  // salva t attuale
    t = t0 - dt;        // imposta t a t0 - dt
    la::Vector rhs_proj_oold(dof_handler);
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator_simplexify.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();
      const auto& rhsloc = integrator_simplexify.getRhsIntegrals();
      rhs_proj_oold.insertValues(&rhsloc(0, 1), ii, ndof);
    }
    rhs_proj_oold.compress();
    la::LinearSolver solver_proj_oold(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver_proj_oold.setOperators(Mprj);
    solver_proj_oold.solve(rhs_proj_oold, u_oold);
    t = t_save;  // ripristina t
  }

  // --- Initialize the SolverFKPP ---
  timeintegration::SolverFKPP stepper(
      dt, theta, t0, T, M, A, Mprj, u_oold, u_old, F_old, F_old);

  stepper.setSolver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);

  // Initialize quadrature for forcing and non linear term assembly
  assemble::WeakFormIntegratorSimplexify integrator_force(
      mesh, cell_manager, std::tuple(&wf_F), std::tuple(&wf_F_0_dirichlet));

  // Initialize forcing at t=0
  la::Vector F_new(dof_handler);
  // Non linear reaction term initialization: alpha |u| v
  la::Vector nl_reaction(dof_handler);

  // --- Time-stepping loop ---
  int nsteps = static_cast<int>((T - t0) / dt);
  for (int step = 0; step < nsteps; ++step) {
    t += dt;

    F_new.zero();        // Reset the new forcing term
    nl_reaction.zero();  // Reset the nonlinear reaction term

    // Compute u* = |1.5 u_old - 0.5 u_oold|
    la::Vector u_star = stepper.getustar();
    // Compute |u|
    u_star.abs();

    fe::FeExpressionFeProjection<Dim, decltype(fe_space), decltype(dof_handler)>
        wf_ustar(u_star, fe_space, dof_handler);
    auto wf_nl_reaction = alpha_expr * wf_ustar * v;

    assemble::WeakFormIntegratorSimplexify integrator_nl_reaction(
        mesh, cell_manager, std::tuple(&wf_nl_reaction));

    // Assemble the new forcing term
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      // Compute forcing term
      integrator_force.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();
      const auto& rhsloc = integrator_force.getRhsIntegrals();
      const auto& rhsloc_bnd = integrator_force.getRhsFaceIntegrals();
      F_new.insertValues(&rhsloc(0, 0), ii, ndof);
      F_new.insertValues(&rhsloc_bnd(0, 0), ii, ndof);
      // Compute nonlinear reaction term
      integrator_nl_reaction.integrate(cell_id);
      const auto ii_nl = dof_handler.getCellToDof()[cell_id].data();
      const auto& I_nl = integrator_nl_reaction.getRhsIntegrals();
      nl_reaction.insertValues(&I_nl(0, 0), ii_nl, ndof);
    }
    // Prepare matrices and vectors for the time step
    nl_reaction.compress();
    F_new.compress();

    stepper.setForcing(F_new);

    // Assemble the nonlinear matrix
    auto wf_nonlinear = wf_ustar * wf_reaction;
    assemble::WeakFormIntegratorQFree int_qf(
        mesh, cell_manager, std::tuple(&wf_nonlinear));
    la::SparseMatrix Mnl(dof_handler);
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      int_qf.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();
      const auto& I = int_qf.getIntegrals();
      Mnl.insertValues(&I(0, 0, 0), ii, ii, ndof);
    }
    Mnl.compress();

    stepper.step(Mnl, nl_reaction);  // Perform the time step

    // Export solution
    const std::string output_path = settings["Mesh information"]["output_path"];
    if constexpr (print_solution) {
      const la::Vector& u_h = stepper.getSolution();
      geometry::MeshExporter exporter(mesh);
      exporter.attachVertexData(
          "u_h",
          postprocessing::projectSolution(dof_handler, cell_manager, u_h));
      exporter.save(
          output_path + "/CubiceFisherKolmogorov3D_step_" +
          std::to_string(step) + ".vtu");
    }
  }

  // --- Get the solution at final time ---
  const la::Vector& u_h = stepper.getSolution();

  // Project exact solution at T
  la::Vector u_exact(dof_handler);
  {
    la::Vector rhs_exact_proj(dof_handler);
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integrator_simplexify.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id].data();
      const auto& rhsloc = integrator_simplexify.getRhsIntegrals();
      rhs_exact_proj.insertValues(&rhsloc(0, 1), ii, ndof);
    }
    rhs_exact_proj.compress();
    la::LinearSolver solver_mass(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver_mass.setOperators(Mprj);
    solver_mass.solve(rhs_exact_proj, u_exact);
  }

  // Compute errors in L2 and DG norms
  const auto errL2 =
      assemble::dg::computeError(dof_handler, u_h, u_exact, Mprj);
  const auto errDG = assemble::dg::computeError(dof_handler, u_h, u_exact, dGA);

  double h = 0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
  }

  return ProbInfo{.errL2 = errL2, .errDG = errDG, .h = h};
}

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);
  std::cout << "██╗   ██╗██╗   ██╗██╗     ██████╗ ███████╗███████╗\n"
               "██║   ██║██║   ██║██║     ██╔══██╗██╔════╝██╔════╝\n"
               "██║   ██║██║   ██║██║     ██████╔╝█████╗  ███████╗\n"
               "╚██╗ ██╔╝██║   ██║██║     ██╔═══╝ ██╔══╝  ╚════██║\n"
               " ╚████╔╝ ╚██████╔╝███████╗██║     ███████╗███████║\n"
               "  ╚═══╝   ╚═════╝ ╚══════╝╚═╝     ╚══════╝╚══════╝\n\n";

  std::cout << "Modified Fisher-Kolmogorov Equation Solver" << std::endl;
  std::cout << "Dimension: " << Dim << "D" << std::endl;

  const auto settings = parseCmdOptions(argc, argv);
  const index_t order = settings["Space-time discretization"]["order"];
  const index_t N_el = settings["Mesh information"]["N_elements"];

  // Generate meshes
  const auto meshes = getCartesianMeshes<Dim>(settings, false);

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> DG_errors(meshes.size());
  std::vector<double> h_vec(meshes.size());

  std::cout << "Solving with p=" << order << std::endl;

  for (std::size_t i = 0; i < meshes.size(); i++) {
    std::cout << "------------------------------------------------------"
              << std::endl;
    std::cout << "Solving on mesh number " << i + 1 << " with "
              << meshes[i].numCells() << " cells." << std::endl;
    std::cout << "------------------------------------------------------"
              << std::endl;
    const auto info = solveAndComputeError(settings, meshes[i], order);

    L2_errors[i] = info.errL2;
    DG_errors[i] = info.errDG;
    h_vec[i] = info.h;

    std::cout << "------------------------------------------------------"
              << std::endl;

    std::cout << "L2 Error for mesh number " << i + 1 << ": " << L2_errors[i]
              << std::endl;
    std::cout << "DG Error for mesh number " << i + 1 << ": " << DG_errors[i]
              << std::endl;
    std::cout << "Mesh size h for mesh number " << i + 1 << ": " << h_vec[i]
              << std::endl;
  }

  if constexpr (compute_convergence) {
    const auto L2_conv_orders = postprocessing::computeOrder(L2_errors, h_vec);
    const auto DG_conv_orders = postprocessing::computeOrder(DG_errors, h_vec);
    std::cout << "L2 convergence orders: " << L2_conv_orders << std::endl;
    std::cout << "DG convergence orders: " << DG_conv_orders << std::endl;

    // Save results to csv file
    {
      const std::string output_path =
          settings["Mesh information"]["output_path"];
      std::ofstream file(output_path + "/MFK_convergence_results.csv");
      file << "h,L2_error,DG_error\n";
      for (std::size_t i = 0; i < h_vec.size(); ++i) {
        file << h_vec[i] << "," << L2_errors[i] << "," << DG_errors[i]
             << "\n";
      }
      file.close();
    }
  }
  return 0;
}
