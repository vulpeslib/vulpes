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

// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Francesco Carlo Genito <francescocarlo.genito@mail.polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>
// Author: Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

#ifndef VULPES_TIMEINTEGRATION_LEAPFROG_HPP_
#define VULPES_TIMEINTEGRATION_LEAPFROG_HPP_

#include <memory>

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/pcout.hpp"
#include "vulpes/utils/profiler.hpp"

namespace vulpes {
namespace timeintegration {

class LeapfrogSolver {
 public:
  // Setup types
  using real_t = PetscScalar;
  using ForceFunc = std::function<void(real_t, la::Vector&)>;

  // Constructor
  LeapfrogSolver(
      real_t time_step,
      real_t initial_time,
      real_t final_time,
      const la::SparseMatrix& lin_op,
      const la::SparseMatrix& mass,
      const la::Vector& u0,
      const la::Vector& v0,
      const ForceFunc& force_func);

  // Public functions
  void step();
  auto& getSolver() { return m_solver; }
  const la::Vector& getSolution() const { return m_u; };
  la::Vector getVelocity() {
    la::Vector m_v(m_w);
    m_solver.solve(m_w, m_v);
    return m_v;
  }
  real_t time() const { return m_time; }
  real_t finalTime() const { return m_final_time; }

 private:
  void assembleStaticSystem();

  // Time discretization parameters
  real_t m_intial_time;
  real_t m_time_step;
  real_t m_final_time;
  real_t m_time;
  PetscInt m_iter = 0;

  // Mass matrix and operator matrix
  const la::SparseMatrix& m_mass;
  const la::SparseMatrix& m_lin_op;

  // Matrices on the right and left hand side of the system
  la::SparseMatrix m_LHS;
  la::SparseMatrix m_RHS;

  // Iterations for u
  la::Vector m_u_old;
  la::Vector m_u;

  // Iterations for w (= M v)
  la::Vector m_w;

  // Pointers to the prevoius vectors. Used for efficient swapping
  la::Vector* m_f_old = nullptr;
  la::Vector* m_f_new = nullptr;

  // Iterations for the forcing term
  la::Vector m_f_1;
  la::Vector m_f_2;

  // Ax = b
  la::Vector m_rhs_u;
  la::LinearSolver m_solver;

  const ForceFunc m_force_func;
};

}  // namespace timeintegration
}  // namespace vulpes

#endif  // VULPES_TIMEINTEGRATION_LEAPFROG_HPP_
