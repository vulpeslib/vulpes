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

// Authors: Francesco Carlo Genito <francescocarlo.genito@mail.polimi.it>,
//          Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>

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

template <std::size_t Dim, typename real_t, typename index_t>
class ThetaMethodSolver {
 public:
  using ForcingFunction =
      std::function<fe::FeExpressionFunctionWrapper<Dim>(real_t)>;

  ThetaMethodSolver(
      real_t dt,
      real_t theta,
      real_t t0,
      real_t T,
      bool is_error,
      fe::FeSpaceModalLegendreDQ<Dim>& fe_space,
      const geometry::Mesh2D<real_t, index_t>& mesh,
      std::shared_ptr<const la::SparseMatrix> M,
      std::shared_ptr<const la::SparseMatrix> A,
      std::shared_ptr<const la::SparseMatrix> Mprj,
      ForcingFunction forcing_function);

  void setInitialCondition(const la::Vector& u0);
  void initialize();  // Forcing at t=0
  void step();        // Advance one time step

  const la::Vector& getSolution() const;
  double getIntegratedError() const;

 private:
  real_t m_t0;
  real_t m_dt;
  real_t m_theta;
  real_t m_T;
  real_t m_time;  // Current time
  bool m_iserror;

  fe::FeSpaceModalLegendreDQ<Dim>& m_fespace;
  const geometry::Mesh2D<real_t, index_t>& m_mesh;
  dofs::DofHandler<geometry::Mesh2D<real_t, index_t>> m_dofhandler;
  assemble::CellManager<
      geometry::Mesh2D<real_t, index_t>,
      fe::FeSpaceModalLegendreDQ<Dim>>
      m_cellmanager;

  std::shared_ptr<const la::SparseMatrix> m_M;
  std::shared_ptr<const la::SparseMatrix> m_A;
  std::shared_ptr<const la::SparseMatrix> m_Mprj;

  la::SparseMatrix m_LHS;
  la::SparseMatrix m_RHS;
  la::Vector m_uold;
  la::Vector m_uh;
  la::Vector m_Fnew;
  double m_interror;

  ForcingFunction m_forcingfunction;

  void assembleStaticSystem();
  void computeForcingTerm(la::Vector& F);
  void computeError();
};

}  // namespace timeintegration
}  // namespace vulpes

#endif  // VULPES_HEAT_THETAMETHODSOLVER_HPP
