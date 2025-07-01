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
// Francesco Carlo Genito <francescocarlo.genito@mail.polimi.it>

#ifndef VULPES_HEAT_THETAMETHODSOLVER_HPP
#define VULPES_HEAT_THETAMETHODSOLVER_HPP

#include <memory>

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

namespace vulpes {
namespace timeintegration {

// NOTE:
//    - non c'e` documentazione (ma per ora va bene cosi` si mette piu` avanti)
// 4. il time-stepper implementato cosi` ha due grossi problemi
//    4.2 poca generalizzazione. l'idea del time-stepper e` generica ed e` un
//    ottimo
//        punto dove usare il polymorphismo (dinamico o statico, in questo caso
//        forse meglio dinamico). Invece, questa classe non si presta a
//        cambiamenti e generalizzazioni. Un'idea puo` essere
//        - una classe base astratta TimeStepper
//          che risolve il problema Mu' + Au = F
//        - classe figlia RungeKuttaStepper (comprende il theta method)
//          -> genera automaticamente il butcher table dato un enum
//        - classe figlia BdfStepper

class ThetaMethodSolver {
 public:
  using real_t = PetscScalar;
  ThetaMethodSolver(
      real_t dt,
      real_t theta,
      real_t t0,
      real_t T,
      const la::SparseMatrix& M,
      const la::SparseMatrix& A,
      const la::SparseMatrix& Mprj,
      const la::Vector& u0,
      const la::Vector& F_old,
      const la::Vector& F_new);

  void initialize();  // Forcing at t=0
  void step();        // Advance one time step
  void setForcing(const la::Vector& F);
  auto& getSolver() { return m_solver; }
  void setSolver(
      la::LinearSolver::Type solver_type,
      la::LinearSolver::PrecondType pc_type);
  const la::Vector& getSolution() const;

 private:
  real_t m_t0;
  real_t m_dt;
  real_t m_theta;
  real_t m_T;
  real_t m_time;  // Current time

  const la::SparseMatrix& m_M;
  const la::SparseMatrix& m_A;

  la::SparseMatrix m_LHS;
  la::SparseMatrix m_RHS;
  la::Vector m_uold;
  la::Vector m_uh;
  la::Vector m_Fold;
  la::Vector m_Fnew;
  la::Vector m_rhs;
  la::LinearSolver m_solver;

  void assembleStaticSystem();
};

}  // namespace timeintegration
}  // namespace vulpes

#endif  // VULPES_HEAT_THETAMETHODSOLVER_HPP
