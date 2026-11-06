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

// Author: Nicola De March <nicola.demarch@polimi.it>

// DG assembly of the (modified) Fisher-Kolmogorov problem, identical in 2D
// and 3D (everything depends on 'dim' only).
//
// FE Space: Discontinuous Galerkin with modal Legendre basis on the bounding
// box. SIP-DG, the penalty ('penalty_type': diameter, kb, harmonic) is scaled
// by the largest eigenvalue of D. The boundary faces carry the Nitsche terms
// (Dirichlet data) or no terms at all (homogeneous Neumann data).
//
// Time integration: timeintegration::CrankNicolsonGeneralized,
//   M du/dt + A u + N(u*) u = g(u*) + F(t),
// with, according to 'modified_fk' (fk_physics.hpp):
//  - Fisher-Kolmogorov: the linear reaction alpha u implicit in A
//    (A = A_diff - alpha M), N(u*) = alpha u* u v, no g;
//  - modified Fisher-Kolmogorov: A = A_diff, N(u*) = alpha |u*| u v,
//    g(u*) = alpha |u*| v (the same equation for u >= 0).
// |u*| is evaluated at the quadrature nodes (fe::abs), not on the modal
// coefficients. u* is the Adams-Bashforth extrapolation
// 3/2 u^n - 1/2 u^{n-1}, or the Picard iterate (u^n + u^{n+1,k}) / 2 if
// 'picard_iterations' > 0. F collects the forcing term and the Dirichlet
// data.
//
// Every term is integrated with WeakFormIntegratorSimplexify; the linear
// operators are assembled only once, F(t_{n+1}), N(u*) and g(u*) in a single
// loop on the cells at every step. Their integrators keep each cell's
// simplexification and reference tables across the time steps.

#ifndef VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_FK_ASSEMBLY_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_FK_ASSEMBLY_HPP_

#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>

#include "examples/assembly/fisher-kolmogorov/fk_config.hpp"
#include "examples/assembly/fisher-kolmogorov/fk_physics.hpp"
#include "examples/assembly/fisher-kolmogorov/fk_settings.hpp"
#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/la/gamg.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/timeintegration/cranknicolson_generalized.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/pcout.hpp"

namespace fk_example {

using TimeStepperType = vulpes::timeintegration::CrankNicolsonGeneralized;
using CellManagerType =
    vulpes::assemble::CellManager<ParallelMeshType, FeSpaceType>;
using DofHandlerType = vulpes::dofs::DofHandler<ParallelMeshType>;

// FE space, cells and dofs of a mesh
struct DGContext {
  FeSpaceType fe_space;
  CellManagerType cell_manager;
  DofHandlerType dof_handler;

  DGContext(const ParallelMeshType& mesh, index_t order)
      : fe_space(order), cell_manager(mesh, fe_space), dof_handler(mesh) {
    dof_handler.distributeDofs(fe_space);
    // The dofs of every owned cell must lie in the local ownership range,
    // since FeExpressionFeProjection and projectSolutionSubmesh read the
    // local part of the vector only.
    dof_handler.renumberMpiSubdomainWise();
    dof_handler.finalize();
  }
};

// Bounding box, volume and mesh size, reduced over all the ranks
struct MeshInfo {
  VectorD bb_min;
  VectorD bb_max;
  double volume;
  double h;
};

inline MeshInfo computeMeshInfo(const ParallelMeshType& mesh, DGContext& ctx) {
  MeshInfo info{
      .bb_min = VectorD::Constant(std::numeric_limits<double>::max()),
      .bb_max = VectorD::Constant(std::numeric_limits<double>::lowest()),
      .volume = 0.0,
      .h = 0.0};
  for (index_t cell_id = 0; cell_id < mesh.nOwnedCells(); ++cell_id) {
    const auto& cell = ctx.cell_manager.getCell(cell_id);
    info.bb_min = info.bb_min.cwiseMin(cell.bbox().col(0));
    info.bb_max = info.bb_max.cwiseMax(cell.bbox().col(1));
    info.h = std::max(info.h, cell.diameter());
    info.volume += cell.measure();
  }
  MPI_Allreduce(
      MPI_IN_PLACE, info.bb_min.data(), dim, MPI_DOUBLE, MPI_MIN,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      MPI_IN_PLACE, info.bb_max.data(), dim, MPI_DOUBLE, MPI_MAX,
      MPI_COMM_WORLD);
  MPI_Allreduce(
      MPI_IN_PLACE, &info.volume, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &info.h, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return info;
}

// Number of cell bounding boxes (over all the ranks) containing pt
inline int countCellBoxesContaining(
    const ParallelMeshType& mesh, DGContext& ctx, const VectorD& pt) {
  int count = 0;
  for (index_t cell_id = 0; cell_id < mesh.nOwnedCells(); ++cell_id) {
    const auto& cell = ctx.cell_manager.getCell(cell_id);
    if ((pt.array() >= cell.bbox().col(0).array()).all() &&
        (pt.array() <= cell.bbox().col(1).array()).all()) {
      ++count;
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  return count;
}

// SIP penalty, all the variants are FeExpressionCellConstantNeedNeigh:
//  - diameter: gamma p^2 / h_K, max over the two cells of the face;
//  - kb:       gamma p^2 C_inv |F| / |K| with C_inv = |K| / K_b (Cangiani,
//              Dong, Georgoulis, Houston 2017), max over the two cells;
//  - harmonic: as kb, harmonic mean over the two cells.
// Note: the faces of an agglomerated cell are the fine faces, and K_b
// assumes convex cells.
inline auto createPenalty(
    const std::string& type, index_t order, double gamma) {
  namespace dg = vulpes::assemble::dg;
  if (type == "kb") {
    return dg::createPenaltyExpressionKb<dim>(order, gamma);
  }
  if (type == "harmonic") {
    return dg::createPenaltyExpressionHarmonic<dim>(order, gamma);
  }
  return dg::createPenaltyExpression<dim>(order, gamma);
}

namespace internal {

// Allocates on the heap the (possibly non-movable) object returned by make
template <typename Make>
auto makeShared(Make&& make) {
  using T = std::invoke_result_t<Make&>;
  return std::shared_ptr<T>(new T(make()));
}

}  // namespace internal

class FKAssembly {
 public:
  FKAssembly(
      const ParallelMeshType& mesh,
      DGContext& ctx,
      const FKPhysics& physics,
      const CommonSettings& s)
      : m_mesh(mesh),
        m_ctx(ctx),
        m_physics(physics),
        m_u(ctx.fe_space),
        m_v(ctx.fe_space),
        m_n(vulpes::fe::normal(ctx.fe_space)),
        m_half(0.5),
        m_alpha(physics.alpha()),
        m_D([D = physics.D()](const VectorD&) -> MatrixD { return D; }, 0),
        m_gamma(
            createPenalty(s.penalty_type, s.order, s.penalty * physics.dMax())),
        // Consistency and penalty terms on the boundary faces only for the
        // Dirichlet data (Nitsche), none for homogeneous Neumann data
        m_bc([dirichlet = physics.dirichletBoundary()](
                 const auto& fe_values, const auto&) {
          return fe_values.hasFaceNeigh() ? -0.5 : (dirichlet ? -1.0 : 0.0);
        }),
        m_penalty_faces([dirichlet = physics.dirichletBoundary()](
                            const auto& fe_values, const auto&) {
          return (fe_values.hasFaceNeigh() || dirichlet) ? 1.0 : 0.0;
        }),
        m_int_face_only([](const auto& fe_values, const auto&) {
          return fe_values.hasFaceNeigh() ? 1.0 : 0.0;
        }),
        m_u_exact(
            [this](const VectorD& pt) { return m_physics.uExact(pt, m_time); },
            s.order + 3),
        m_grad_exact(
            [this](const VectorD& pt) -> VectorD {
              return m_physics.gradExact(pt, m_time);
            },
            s.order + 2),
        m_u0(
            [this](const VectorD& pt) { return m_physics.u0(pt); },
            s.order + 3),
        m_force(
            [this](const VectorD& pt) { return m_physics.forcing(pt, m_time); },
            s.order + 3),
        m_one([](const VectorD&) { return 1.0; }, 0),
        // The dofs of a DG cell form a block (GAMG aggregates whole cells, its
        // point-block smoother inverts the cell blocks)
        m_A(ctx.dof_handler,
            vulpes::la::SparseMatrix::Plain,
            1,
            static_cast<PetscInt>(ctx.fe_space.getBasis().size())),
        m_M(ctx.dof_handler,
            vulpes::la::SparseMatrix::Plain,
            1,
            static_cast<PetscInt>(ctx.fe_space.getBasis().size())),
        m_rhs_u0(ctx.dof_handler),
        m_b_one(ctx.dof_handler),
        m_u_star(ctx.dof_handler),
        m_u_star_expr(m_u_star, ctx.fe_space, ctx.dof_handler) {
    setupTimeTerms();
  }
  FKAssembly(const FKAssembly&) = delete;
  FKAssembly& operator=(const FKAssembly&) = delete;

  // A: DG diffusion operator (minus the linear reaction alpha M for
  // Fisher-Kolmogorov), M: mass, b_i = int phi_i (so that int_Omega u_h =
  // b . u_h) and the rhs of the L2 projection of u0
  void assembleStatic() {
    namespace fe = vulpes::fe;
    namespace la = vulpes::la;

    auto wf_stiff = [&]() {
      if constexpr (modified_fk) {
        return fe::inner(m_D * fe::grad(m_u), fe::grad(m_v));
      } else {
        return fe::inner(m_D * fe::grad(m_u), fe::grad(m_v)) -
               m_alpha * m_u * m_v;
      }
    }();
    auto wf_mass = m_u * m_v;
    auto wf_u0 = m_u0 * m_v;
    auto wf_one = m_one * m_v;
    auto wf_IA = m_bc * fe::inner(m_n, m_D * fe::grad(m_u)) * m_v;
    auto wf_SA = m_penalty_faces * (m_gamma * m_u * m_v);
    auto wf_IAn =
        m_int_face_only *
        (m_half * fe::inner(m_n, m_D * fe::grad(m_u)) * fe::neigh(m_v));
    auto wf_SAn = m_int_face_only * ((-m_gamma) * m_u * fe::neigh(m_v));

    vulpes::assemble::WeakFormIntegratorSimplexify integrator(
        m_mesh, m_ctx.cell_manager,
        std::tuple(&wf_stiff, &wf_mass, &wf_u0, &wf_one),
        std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

    pcout << "Start assembly" << std::endl;
    MPI_Barrier(MPI_COMM_WORLD);
    const auto assembly_start = std::chrono::steady_clock::now();
    const auto& cell_to_dof = m_ctx.dof_handler.getCellToDof();
    const auto& dual_map = m_mesh.getDualMap();
    for (index_t cell_id = 0; cell_id < m_mesh.nOwnedCells(); ++cell_id) {
      integrator.integrate(cell_id);

      const auto ii = cell_to_dof[cell_id];

      m_A.insertValues(integrator.getIntegral(&wf_stiff), ii);
      m_A.insertValues(integrator.getIntegral(&wf_IA), ii);
      m_A.insertValues(integrator.getIntegral(&wf_IA), ii, la::RowMajor);
      m_A.insertValues(integrator.getIntegral(&wf_SA), ii);
      m_M.insertValues(integrator.getIntegral(&wf_mass), ii);

      m_rhs_u0.insertValues(integrator.getIntegral(&wf_u0), ii);
      m_b_one.insertValues(integrator.getIntegral(&wf_one), ii);

      const auto n_neighs = static_cast<index_t>(dual_map[cell_id].size());
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        const auto iin = cell_to_dof[dual_map[cell_id][ni]];
        m_A.insertValues(integrator.getIntegral(&wf_IAn, ni), iin, ii);
        m_A.insertValues(
            integrator.getIntegral(&wf_IAn, ni), ii, iin, la::RowMajor);
        m_A.insertValues(integrator.getIntegral(&wf_SAn, ni), iin, ii);
      }
    }
    pcout << "End assembly" << std::endl;
    m_A.compress();
    m_M.compress();
    m_rhs_u0.compress();
    m_b_one.compress();
    const double assembly_time = maxElapsedTime(assembly_start);
    pcout << "Assembly time (max over ranks): " << assembly_time << " s"
          << std::endl;
  }

  // L2 projection of u0. M is block diagonal, so block Jacobi is (almost) an
  // exact solver.
  void projectInitialCondition(vulpes::la::Vector& u0) const {
    using vulpes::la::LinearSolver;
    LinearSolver solver_mass(LinearSolver::CG, LinearSolver::BlockJacobi);
    solver_mass.setRelativeTolerance(1e-12);
    solver_mass.setOperators(m_M);
    solver_mass.solve(m_rhs_u0, u0);
  }

  double l2Error(const vulpes::la::Vector& uh, double t) {
    m_time = t;
    return vulpes::assemble::dg::computeL2Error(
        m_mesh, m_ctx.cell_manager, m_ctx.dof_handler, uh, m_u_exact);
  }

  double h1SemiError(const vulpes::la::Vector& uh, double t) {
    m_time = t;
    return vulpes::assemble::dg::computeH1SemiError(
        m_mesh, m_ctx.cell_manager, m_ctx.dof_handler, uh, m_grad_exact);
  }

  // ||u_exact(t)||_L2, as the error of the zero vector
  double l2NormExact(double t) {
    vulpes::la::Vector zero(m_ctx.dof_handler);
    zero.zero();
    return l2Error(zero, t);
  }

  // int_Omega u_h
  double integral(const vulpes::la::Vector& uh) const {
    return vulpes::la::dot(m_b_one, uh);
  }

  const vulpes::la::SparseMatrix& A() const { return m_A; }
  const vulpes::la::SparseMatrix& M() const { return m_M; }
  // F(t_{n+1}), N(u*) and g(u*), assembled by the time stepper at every step
  const TimeStepperType::AssembleFunc& timeTermsAssembler() const {
    return m_time_terms;
  }
  const DofHandlerType& dofHandler() const { return m_ctx.dof_handler; }
  // Coefficients of the constant function: near null space of the diffusion
  // operator, needed by GAMG
  vulpes::la::Vector constantCoefficients() const {
    return vulpes::la::constantModalCoefficients(
        m_ctx.cell_manager, m_ctx.dof_handler);
  }

 private:
  // Builds the AssembleFunc of the time stepper. The weak forms and their
  // integrators are used at every time step, so they are built once; the
  // integrators store pointers to the weak forms: both are kept alive on the
  // heap by the closure. Two integrators: the full one (F, N and g), used
  // when F is requested, and the one of N and g only, used by the Picard
  // iterations (an integrator computes every form it contains). The
  // integrators run at every step on the same cells: they keep their per-cell
  // geometry tables (setCellCache).
  void setupTimeTerms() {
    namespace fe = vulpes::fe;
    using internal::makeShared;

    // N(u*)
    auto wf_nl_matrix = makeShared([this] {
      if constexpr (modified_fk) {
        return m_alpha * fe::abs(m_u_star_expr) * m_u * m_v;
      } else {
        return m_alpha * m_u_star_expr * m_u * m_v;
      }
    });
    // g(u*), modified model only
    auto wf_nl_vector =
        makeShared([this] { return m_alpha * fe::abs(m_u_star_expr) * m_v; });
    // Forcing term
    auto wf_force = makeShared([this] { return m_force * m_v; });
    // Nitsche term of the Dirichlet datum u_exact(t) (boundary faces only)
    auto wf_dirichlet = makeShared([this] {
      return fe::skip<dim>(
          m_u_exact * (m_gamma * m_v - fe::inner(m_n, m_D * fe::grad(m_v))),
          [](const auto& fe_values, const auto&) {
            return !fe_values.hasFaceNeigh();
          });
    });

    const auto nl_forms = [&]() {
      if constexpr (modified_fk) {
        return std::tuple(wf_nl_matrix.get(), wf_nl_vector.get());
      } else {
        return std::tuple(wf_nl_matrix.get());
      }
    }();

    // force_forms: the forcing term, if any; face_forms: the Dirichlet data,
    // if any
    const auto make = [&](auto force_forms, auto face_forms) {
      constexpr bool with_forcing =
          std::tuple_size_v<decltype(force_forms)> > 0;
      constexpr bool with_dirichlet =
          std::tuple_size_v<decltype(face_forms)> > 0;
      auto full = makeShared([&] {
        return vulpes::assemble::WeakFormIntegratorSimplexify(
            m_mesh, m_ctx.cell_manager, std::tuple_cat(nl_forms, force_forms),
            face_forms);
      });
      auto nl_only = makeShared([&] {
        return vulpes::assemble::WeakFormIntegratorSimplexify(
            m_mesh, m_ctx.cell_manager, nl_forms);
      });
      full->setCellCache(true);
      nl_only->setCellCache(true);
      const auto& cell_to_dof = m_ctx.dof_handler.getCellToDof();

      m_time_terms = [this, &cell_to_dof, full, nl_only, wf_nl_matrix,
                      wf_nl_vector, wf_force, wf_dirichlet](
                         double t_force, double,
                         const vulpes::la::Vector& u_star,
                         const TimeStepperType::Terms& terms) {
        m_time = t_force;
        m_u_star.copy(u_star);
        const auto assemble_cells = [&](auto& integrator) {
          for (index_t cell_id = 0; cell_id < m_mesh.nOwnedCells(); ++cell_id) {
            integrator.integrate(cell_id);
            const auto ii = cell_to_dof[cell_id];
            if (terms.nl_matrix) {
              terms.nl_matrix->insertValues(
                  integrator.getIntegral(wf_nl_matrix.get()), ii);
              if constexpr (modified_fk) {
                terms.nl_vector->insertValues(
                    integrator.getIntegral(wf_nl_vector.get()), ii);
              }
            }
            if (terms.force) {
              if constexpr (with_forcing) {
                terms.force->insertValues(
                    integrator.getIntegral(wf_force.get()), ii);
              }
              if constexpr (with_dirichlet) {
                terms.force->insertValues(
                    integrator.getIntegral(wf_dirichlet.get()), ii);
              }
            }
          }
        };
        if (terms.force) {
          assemble_cells(*full);
        } else {
          assemble_cells(*nl_only);
        }
      };
    };

    const bool forcing = m_physics.hasForcing();
    const bool dirichlet = m_physics.dirichletBoundary();
    if (forcing && dirichlet) {
      make(std::tuple(wf_force.get()), std::tuple(wf_dirichlet.get()));
    } else if (dirichlet) {
      make(std::tuple<>{}, std::tuple(wf_dirichlet.get()));
    } else if (forcing) {
      make(std::tuple(wf_force.get()), std::tuple<>{});
    } else {
      make(std::tuple<>{}, std::tuple<>{});
    }
  }

  using PenaltyType = decltype(createPenalty("", 1, 1.0));

  const ParallelMeshType& m_mesh;
  DGContext& m_ctx;
  const FKPhysics& m_physics;
  // Time at which the exact solution and the forcing term are evaluated
  double m_time = 0.0;

  // FE expressions shared by the weak forms (the weak forms store references
  // to them)
  vulpes::fe::TrialFunction<FeSpaceType> m_u;
  vulpes::fe::TestFunction<FeSpaceType> m_v;
  vulpes::fe::FeExpressionFaceNormal<dim> m_n;
  vulpes::fe::FeExpressionConstant<dim> m_half;
  vulpes::fe::FeExpressionConstant<dim> m_alpha;
  vulpes::fe::FeExpressionFunctionWrapperTensor<dim> m_D;
  PenaltyType m_gamma;
  vulpes::fe::FeExpressionCellConstantNeedNeigh<dim> m_bc;
  vulpes::fe::FeExpressionCellConstantNeedNeigh<dim> m_penalty_faces;
  vulpes::fe::FeExpressionCellConstantNeedNeigh<dim> m_int_face_only;
  vulpes::fe::FeExpressionFunctionWrapper<dim> m_u_exact;
  vulpes::fe::FeExpressionFunctionWrapper<dim, dim> m_grad_exact;
  vulpes::fe::FeExpressionFunctionWrapper<dim> m_u0;
  vulpes::fe::FeExpressionFunctionWrapper<dim> m_force;
  vulpes::fe::FeExpressionFunctionWrapper<dim> m_one;

  vulpes::la::SparseMatrix m_A;
  vulpes::la::SparseMatrix m_M;
  vulpes::la::Vector m_rhs_u0;
  vulpes::la::Vector m_b_one;

  // Linearisation point u*, read by the nonlinear weak forms
  vulpes::la::Vector m_u_star;
  vulpes::fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType>
      m_u_star_expr;

  TimeStepperType::AssembleFunc m_time_terms;
};

// Crank-Nicolson time stepper (see the comment at the beginning of the file)
class FKTimeStepper {
 public:
  FKTimeStepper(
      const FKAssembly& assembly,
      const CommonSettings& s,
      const vulpes::la::Vector& u0)
      : m_stepper(
            s.time_step,
            0.0,
            s.final_time,
            assembly.A(),
            assembly.M(),
            u0,
            assembly.timeTermsAssembler(),
            /*nonlinear=*/true) {
    m_stepper.setSolverType(
        solverType(s.solver), precondType(s.preconditioner));
    m_stepper.getSolver().setRelativeTolerance(s.rtol);
    m_stepper.getSolver().setMaxIterations(s.max_iterations);
    // The solution of the previous step is a good initial guess
    if (s.solver != "preonly") {
      m_stepper.getSolver().setInitialGuessNonzero(true);
    }
    m_stepper.setPicard(s.picard_iterations, s.picard_tol);
    if (s.preconditioner == "gamg") {
      m_stepper.getSolver().setOptionsGAMG(s.gamg);
      m_stepper.setNearNullSpace(assembly.constantCoefficients());
    }
    m_stepper.setLinearPreconditioner(s.linear_preconditioner);
  }

  void step() { m_stepper.step(); }

  const vulpes::la::Vector& solution() const { return m_stepper.getSolution(); }
  double time() const { return m_stepper.time(); }
  index_t lastPicardIterations() const {
    return static_cast<index_t>(m_stepper.lastPicardIterations());
  }

 private:
  TimeStepperType m_stepper;
};

// Number of time steps of [0, final_time]
inline index_t nTimeSteps(const CommonSettings& s) {
  return static_cast<index_t>(std::llround(s.final_time / s.time_step));
}

}  // namespace fk_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_FK_ASSEMBLY_HPP_
