#ifndef VULPES_EXAMPLES_ASSEMBLY_ADVECTION_DG_ASSEMBLY_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_ADVECTION_DG_ASSEMBLY_HPP_

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <tuple>
#include <type_traits>

#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "examples/assembly/advection/advection_physics.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

namespace advection_example {

using index_t = int32_t;
using MeshType = vulpes::geometry::Mesh2D<real_t, index_t>;
using FeSpaceType = vulpes::fe::FeSpaceModalLegendreDQ<dim>;
using CellManagerType = vulpes::assemble::CellManager<MeshType, FeSpaceType>;
using DofHandlerType = vulpes::dofs::DofHandler<MeshType>;

// Container for DG objects that are shared across assembly and diagnostics.
struct DGContext {
  FeSpaceType fe_space;
  CellManagerType cell_manager;
  DofHandlerType dof_handler;

  explicit DGContext(const MeshType& mesh, std::size_t order)
      : fe_space(order), cell_manager(mesh, fe_space), dof_handler(mesh) {
    dof_handler.distributeDofs(fe_space);
  }
};

class DGAssembly {
 public:
  DGAssembly(
      const MeshType& mesh,
      const AdvectionPhysics& physics,
      std::size_t polynomial_order)
      : m_mesh(mesh),
        m_context(mesh, polynomial_order),
        m_velocity_x(physics.velocityX()),
        m_velocity_y(physics.velocityY()),
        m_mass(m_context.dof_handler),
        m_advection(m_context.dof_handler) {}

  void assembleSystem() {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    fe::TrialFunction u(m_context.fe_space);
    fe::TestFunction v(m_context.fe_space);

    auto wf_mass = u * v;

    fe::FeExpressionFunctionWrapper<dim, dim> velocity(
        [this](const auto& /*pt*/) {
          Eigen::Vector<real_t, dim> vel;
          vel << m_velocity_x, m_velocity_y;
          return vel;
        },
        0);

    // RK4 integrator uses: M du/dt = A*u - F(t)
    // For u_t + c.grad(u) = 0 with F=0, we have: du/dt = M^{-1}*A*u = -c.grad(u)
    // Standard DG weak form gives A such that A*u represents discrete -c.grad operator
    auto wf_advec_cell = - u * fe::inner(velocity, fe::grad(v));
    // Brezzi, Marini, Suli (2004) "Discontinuous Galerkin methods for first-order hyperbolic problems"
    // Upwind flux: 0.5 * (|velocity·n| + velocity·n)
    // Split into diagonal and neighbor coupling terms
    auto upwind =
        assemble::dg::createUpwindFlux<dim>(m_velocity_x, m_velocity_y);
    auto wf_advec_face_diag = upwind * u * v;
    
    // TODO(KNOWN ISSUE - Modal Basis Orientation on Polytopic Meshes):
    // Modal Legendre basis on bbox coordinates has sign inconsistency at interfaces.
    // Higher-order modes (p>=1) evaluate to opposite signs at shared faces due to
    // different bbox centers (e.g., mode1 ≈ +1 at right edge, -1 at left edge).
    // This causes instability for P1+ advection. Workaround: use P0 or nodal basis.
    auto wf_advec_face_neigh = -(upwind * u * fe::neigh(v));

    assemble::WeakFormIntegratorQFree int_qfree_mass(
        m_mesh, m_context.cell_manager, std::tuple(&wf_mass));
    assemble::WeakFormIntegratorSimplexify int_smplx_advec(
        m_mesh, m_context.cell_manager, std::tuple(&wf_advec_cell),
        std::tuple(&wf_advec_face_diag, &wf_advec_face_neigh));

    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();
    const bool debug_upwind_case =
      (m_mesh.numCells() == 9) &&
      (std::abs(m_velocity_x - 1.0) < 1e-14) &&
      (std::abs(m_velocity_y) < 1e-14);
    const bool debug_termwise_p1 =
      debug_upwind_case && (m_context.fe_space.getBasis().size() == 3);

    if (debug_upwind_case) {
      std::cout << "\n[DEBUG-UPWIND] Enabled for 3x3 periodic check"
          << std::endl;
      std::cout << "[DEBUG-UPWIND] Expect upwind=max(c.n,0), c=(1,0)"
          << std::endl;
      std::cout << "[DEBUG-UPWIND] Local basis size: "
          << m_context.fe_space.getBasis().size() << std::endl;
      if (debug_termwise_p1) {
        std::cout << "[DEBUG-UPWIND] P1 term-by-term matrix dump enabled"
          << std::endl;
      }
    }

    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_qfree_mass.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];
      m_mass.insertValues(int_qfree_mass.getIntegral(&wf_mass), ii, ii);
    }
    m_mass.compress();

    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx_advec.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];

      // Cell volume integral
      const auto cell_integral = int_smplx_advec.getIntegral(&wf_advec_cell);
      m_advection.insertValues(cell_integral, ii, ii);

      // Diagonal face contribution: upwind * u * v (accumulated over all faces)
      const auto face_diag_integral =
          int_smplx_advec.getIntegral(&wf_advec_face_diag);
      m_advection.insertValues(face_diag_integral, ii, ii);

      if (debug_upwind_case) {
        const auto& cell = *m_context.cell_manager.getCells()[cell_id];
        const auto& bbox = cell.bbox();
        std::cout << "\n[DEBUG-UPWIND] cell " << cell_id
                  << " dof=" << ii[0]
                  << " vol=" << cell_integral(0, 0)
                  << " diag_faces_sum=" << face_diag_integral(0, 0)
                  << "\n  bbox: [" << bbox(0,0) << "," << bbox(0,1) << "] x ["
                  << bbox(1,0) << "," << bbox(1,1) << "]"
                  << "\n  bbox_dx=" << (bbox(0,1) - bbox(0,0))
                  << " bbox_dy=" << (bbox(1,1) - bbox(1,0))
                  << std::endl;
      }

      if (debug_termwise_p1) {
        std::cout << "[DEBUG-UPWIND][P1] cell " << cell_id
                  << " dofs=[" << ii[0] << ", " << ii[1] << ", " << ii[2]
                  << "]" << std::endl;
        std::cout << "[DEBUG-UPWIND][P1] cell_term(3x3):\n"
                  << cell_integral << std::endl;
        std::cout << "[DEBUG-UPWIND][P1] face_diag_sum_term(3x3):\n"
                  << face_diag_integral << std::endl;
        std::cout << "[DEBUG-UPWIND][P1] self_block(cell+diag)(3x3):\n"
                  << (cell_integral + face_diag_integral) << std::endl;
      }

      // Assemble neighbor coupling contributions (per face)
      const auto n_neighs = m_mesh.getDualMap()[cell_id].size();
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        const auto neigh_cell_id = m_mesh.getDualMap()[cell_id][ni];
        const auto iin = cell_to_dof[neigh_cell_id];
        
        // Neighbor coupling: -upwind * u * neigh(v) (per-face integral)
        // Matrix position: (row=test, col=trial) = (neighbor_dof, current_dof)
        // = (iin, ii)
        const auto face_neigh_integral =
            int_smplx_advec.getIntegral(&wf_advec_face_neigh, ni);
        m_advection.insertValues(face_neigh_integral, iin, ii);

        if (debug_upwind_case) {
          const auto& cell = *m_context.cell_manager.getCells()[cell_id];
          const auto normal = cell.normals().col(ni);
          const real_t vel_dot_n =
              m_velocity_x * normal(0) + m_velocity_y * normal(1);
          const real_t upwind_coeff =
              0.5 * (std::abs(vel_dot_n) + vel_dot_n);
          std::cout << "  face " << ni << " -> neigh_cell " << neigh_cell_id
                    << " n=(" << normal(0) << "," << normal(1) << ")"
                    << " c.n=" << vel_dot_n
                    << " upwind=" << upwind_coeff
                    << " neigh_term=" << face_neigh_integral(0, 0)
                    << " insert(row=" << iin[0] << ", col=" << ii[0]
                    << ")"
                    << std::endl;
        }

        if (debug_termwise_p1) {
          std::cout << "[DEBUG-UPWIND][P1] neigh_block face " << ni
                    << " map(row iin, col ii)=([" << iin[0] << ", " << iin[1]
                    << ", " << iin[2] << "], [" << ii[0] << ", " << ii[1]
                    << ", " << ii[2] << "])\n"
                    << face_neigh_integral << std::endl;
        }
      }
    }
    m_advection.compress();

    if (debug_upwind_case) {
      fe::FeExpressionConstant<dim> const_one_expr(1.0);
      vulpes::la::Vector u_const = projectExpression(const_one_expr);
      vulpes::la::Vector a_times_one(m_context.dof_handler);
      m_advection.vmult(u_const, a_times_one);
      a_times_one.compress();

      std::cout << "\n[DEBUG-UPWIND] A*u_const conservation check" << std::endl;
      std::cout << "[DEBUG-UPWIND] (u_const is FE projection of 1)" << std::endl;
      std::cout << "[DEBUG-UPWIND] ||A*u_const||_2   = "
            << a_times_one.norm(NORM_2)
                << std::endl;
      std::cout << "[DEBUG-UPWIND] ||A*u_const||_inf = "
            << a_times_one.norm(NORM_INFINITY)
                << std::endl;
      std::cout << "[DEBUG-UPWIND] sum(A*u_const)    = " << a_times_one.sum()
                << std::endl;

      std::vector<PetscScalar> local_values;
      a_times_one.getLocalValues(local_values);
      const auto own_range = a_times_one.getOwnershipRange();
      for (PetscInt k = 0; k < static_cast<PetscInt>(local_values.size()); ++k) {
        std::cout << "[DEBUG-UPWIND] (A*u_const)[" << own_range[0] + k
                  << "] = " << local_values[k] << std::endl;
      }

      if (debug_termwise_p1) {
        std::cout << "\n[DEBUG-UPWIND][P1] Modal energy diagnostics" << std::endl;
        for (PetscInt mode = 0; mode < 3; ++mode) {
          vulpes::la::Vector x_mode(m_context.dof_handler);
          x_mode.zero();
          for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
            const auto dof_ids = cell_to_dof[cell_id];
            x_mode.setValue(dof_ids[mode], 1.0);
          }
          x_mode.compress();

          vulpes::la::Vector ax_mode(m_context.dof_handler);
          m_advection.vmult(x_mode, ax_mode);
          ax_mode.compress();

          const double xAx = vulpes::la::dot(x_mode, ax_mode);
          const double sum_ax = ax_mode.sum();
          std::cout << "[DEBUG-UPWIND][P1] mode " << mode
                    << ": x^T A x = " << xAx
                    << ", sum(Ax) = " << sum_ax
                    << ", ||Ax||_2 = " << ax_mode.norm(NORM_2)
                    << std::endl;
        }
      }
    }
  }

  template <typename Expression>
  vulpes::la::Vector projectExpression(const Expression& expr) {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    fe::TestFunction v(m_context.fe_space);
    auto wf_projection = expr * v;

    assemble::WeakFormIntegratorSimplexify int_smplx_projection(
        m_mesh, m_context.cell_manager, std::tuple(&wf_projection),
        std::tuple());

    vulpes::la::Vector rhs(m_context.dof_handler);
    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx_projection.integrate(cell_id);
      rhs.insertValues(int_smplx_projection.getIntegral(&wf_projection),
                       m_context.dof_handler.getCellToDof()[cell_id]);
    }
    rhs.compress();

    vulpes::la::Vector projected(m_context.dof_handler);
    vulpes::la::LinearSolver solver(
        vulpes::la::LinearSolver::PrecondOnly, vulpes::la::LinearSolver::LU);
    solver.setOperators(m_mass);
    solver.solve(rhs, projected);
    return projected;
  }

  real_t computeMeshDiameter() const {
    real_t h = 0.0;
    for (const auto& cell : m_context.cell_manager.getCells()) {
      h = std::max(h, cell->diameter());
    }
    return h;
  }

  real_t computeMinMeshDiameter() const {
    real_t h_min = std::numeric_limits<real_t>::max();
    for (const auto& cell : m_context.cell_manager.getCells()) {
      h_min = std::min(h_min, cell->diameter());
    }
    return h_min;
  }

  // Diagnostics for a single solution snapshot
  struct Diagnostic {
    real_t time;
    real_t l2_norm;
    real_t mass;
    real_t mass_ratio;
    real_t decay_percent;
  };

  Diagnostic computeDiagnostics(
      const vulpes::la::Vector& u,
      real_t time,
      const Diagnostic* initial = nullptr) const {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    Diagnostic diag;
    diag.time = time;

    // L2 norm: sqrt(u^T * M * u)
    vulpes::la::Vector M_u(m_context.dof_handler);
    m_mass.vmult(u, M_u);
    diag.l2_norm = std::sqrt(vulpes::la::dot(u, M_u));

    // Mass: integral of u
    using FeSpaceRef = std::remove_cvref_t<decltype(m_context.fe_space)>;
    using DofHandlerRef = std::remove_cvref_t<decltype(m_context.dof_handler)>;
    fe::FeExpressionFeProjection<dim, FeSpaceRef, DofHandlerRef> u_expr(
        u, m_context.fe_space, m_context.dof_handler);
    
    // Need non-const cell manager for integration (API limitation)
    auto& cell_manager_nonconst = 
        const_cast<CellManagerType&>(m_context.cell_manager);
    diag.mass = 
        assemble::dg::integrateFeExpression(m_mesh, cell_manager_nonconst, u_expr);

    if (initial) {
      diag.mass_ratio = (std::abs(initial->mass) > 1e-14) 
          ? diag.mass / initial->mass 
          : 1.0;
      diag.decay_percent = (initial->l2_norm > 1e-14)
          ? 100.0 * (1.0 - diag.l2_norm / initial->l2_norm)
          : 0.0;
    } else {
      diag.mass_ratio = 1.0;
      diag.decay_percent = 0.0;
    }

    return diag;
  }

  void printDiagnostics(const std::vector<Diagnostic>& diagnostics) const {
    std::cout << "\n=== Solution Diagnostics ===" << std::endl;
    std::cout << std::setw(12) << "Time" << std::setw(15) << "L2 Norm"
              << std::setw(15) << "Mass (Int.)" << std::setw(15) << "Mass Ratio"
              << std::setw(15) << "% L2 Decay" << std::endl;
    std::cout << std::string(75, '-') << std::endl;

    for (const auto& diag : diagnostics) {
      std::cout << std::scientific << std::setprecision(3) 
                << std::setw(12) << diag.time 
                << std::setw(15) << diag.l2_norm 
                << std::setw(15) << diag.mass
                << std::setw(15) << diag.mass_ratio 
                << std::setw(15) << diag.decay_percent
                << std::endl;
    }
    std::cout << std::endl;
  }

  // Error computation structure
  struct ErrorMetrics {
    real_t errL2;
    real_t errL2_integral;
    real_t errDG;
  };

  template <typename Expression>
  ErrorMetrics computeErrors(
      const vulpes::la::Vector& u_computed,
      const vulpes::la::Vector& u_exact_projected,
      const Expression& u_exact_expr) const {
    namespace assemble = vulpes::assemble;

    ErrorMetrics errors;
    
    errors.errL2 = assemble::dg::computeError(
        m_context.dof_handler, u_computed, u_exact_projected, m_mass);
    
    // Need non-const cell manager for integration (API limitation)
    auto& cell_manager_nonconst = 
        const_cast<CellManagerType&>(m_context.cell_manager);
    errors.errL2_integral = assemble::dg::computeL2Error(
        m_mesh, cell_manager_nonconst, m_context.dof_handler, 
        u_computed, u_exact_expr);
    
    errors.errDG = assemble::dg::computeError(
        m_context.dof_handler, u_computed, u_exact_projected, m_advection);

    return errors;
  }

  DGContext& getContext() { return m_context; }
  const DGContext& getContext() const { return m_context; }
  vulpes::la::SparseMatrix& massMatrix() { return m_mass; }
  vulpes::la::SparseMatrix& advectionMatrix() { return m_advection; }
  const vulpes::la::SparseMatrix& massMatrix() const { return m_mass; }
  const vulpes::la::SparseMatrix& advectionMatrix() const {
    return m_advection;
  }

 private:
  const MeshType& m_mesh;
  DGContext m_context;
  real_t m_velocity_x;
  real_t m_velocity_y;
  vulpes::la::SparseMatrix m_mass;
  vulpes::la::SparseMatrix m_advection;
};

}  // namespace advection_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_ADVECTION_DG_ASSEMBLY_HPP_
