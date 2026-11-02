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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_LA_LINEAR_SOLVER_HPP_
#define VULPES_LA_LINEAR_SOLVER_HPP_

#include <petscmat.h>
#include <petscsys.h>

#include "vulpes/la/boomer_amg.hpp"
#include "vulpes/la/gamg.hpp"
#include "vulpes/la/petsc_utils.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace la {

/**
 * @brief A linear solver class wrapping PETSc KSP solvers
 *
 * This class provides an interface to set up and solve linear systems
 * using various Krylov subspace methods and preconditioners available in PETSc.
 * Default tolerances: relative 1e-8, absolute 1e-10, at most 1000 iterations.
 * KSPSetFromOptions is not called, so -ksp_* command-line options are ignored.
 */
class LinearSolver {
 public:
  /**
   * @brief Enumeration of available solver types
   */
  enum Type {
    CG,          // Conjugate Gradient
    GMRES,       // Generalized Minimal Residual
    BiCGStab,    // Biconjugate Gradient Stabilized
    MINRES,      // Minimal Residual
    PrecondOnly  // Apply only preconditioner
  };

  /**
   * @brief Enumeration of available preconditioner types
   */
  enum PrecondType {
    NoPrecond,
    Jacobi,
    SOR,  // Successive Over-Relaxation
    ASM,  // Additive Schwarz Method
    BlockJacobi,
    BoomerAMG,  // HYPRE BoomerAMG
    EuclidILU,  // HYPRE ILU preconditioner
    LU,         // Direct LU factorization
    Cholesky,   // Direct Cholesky factorization
    SuperLU,    // SuperLU_DIST direct solver
    MUMPS,      // MUMPS direct solver
    GAMG        // PETSc smoothed aggregation AMG
  };

  /**
   * @brief Construct a LinearSolver with specified solver and preconditioner
   * types
   *
   * @param solver_type The type of the linear solver
   * @param pc_type The type of the preconditioner
   */
  explicit LinearSolver(Type solver_type = CG, PrecondType pc_type = Jacobi);

  LinearSolver(const LinearSolver&) = delete;
  LinearSolver& operator=(const LinearSolver&) = delete;

  /**
   * @brief Set the type of the linear solver
   * @param solver_type The type of the linear solver
   */
  void setType(Type solver_type);
  /// @brief Set the type of the preconditioner
  void setPreconditioner(PrecondType pc_type);
  /// @brief Set the solver tolerances
  /// @param rtol Relative tolerance
  /// @param abstol Absolute tolerance
  /// @param dtol Divergence tolerance
  /// @param maxits Maximum iterations
  void setTolerances(
      PetscReal rtol, PetscReal abstol, PetscReal dtol, PetscInt maxits);
  /// @brief Set the relative tolerance
  void setRelativeTolerance(PetscReal rtol);
  /// @brief Set the absolute tolerance
  void setAbsoluteTolerance(PetscReal abstol);
  /// @brief Set the maximum iterations
  void setMaxIterations(PetscInt maxits);
  /// @brief Set the initial guess to nonzero
  void setInitialGuessNonzero(bool nonzero);
  /// @brief Set the GMRES restart parameter
  void setGMRESRestart(PetscInt restart);
  /// @brief Set the SOR parameters
  void setSORParameters(
      PetscReal omega, PetscInt iterations = 1, PetscReal rtol = 0.0);
  /// @brief Set options for the BoomerAMG preconditioner
  void setOptionsBoomerAMG(DataBoomerAMG data);
  /// @brief Set options for the GAMG preconditioner
  void setOptionsGAMG(const DataGAMG& data);
  /// @brief Set the system matrix
  void setOperators(const SparseMatrix& A);
  /// @brief Set the system matrix and preconditioner matrix
  void setOperators(const SparseMatrix& A, const SparseMatrix& P);
  /// @brief Solve the linear system Ax = b
  /// @param b The right-hand side vector
  /// @param x The solution vector
  void solve(const Vector& b, Vector& x);
  /// @brief Apply the preconditioner only, x = P^{-1} b: the result of
  /// solve() for type PrecondOnly, without its collective convergence check.
  /// Aborts if this rank's preconditioner failed (e.g. a zero pivot).
  void applyPreconditioner(const Vector& b, Vector& x);
  /// @brief Get the number of iterations taken by the solver
  PetscInt getIterationCount();
  /// @brief Set the norm type for convergence testing
  void setNormType(KSPNormType type);
  /// @brief Get the residual norm after the solve
  PetscReal getResidualNorm();

  /// @brief Get the convergence reason
  KSPConvergedReason getConvergenceReason();
  /// @brief Get the preconditioner
  PC getPC();
  /// @brief Get the KSP object
  const auto& getKSP() const { return m_ksp; }
  /// @brief Print convergence information
  void printConvergenceInfo();

  ~LinearSolver();

 protected:
  void init(Type solver_type = CG, PrecondType pc_type = Jacobi);
  /// @brief Set up the KSP, applying the solver specific level smoother
  void setUp();

  KSP m_ksp;
  /// Use point-block Jacobi on the GAMG levels, see DataGAMG
  bool m_point_block_smoother = false;
};

}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_LINEAR_SOLVER_HPP_
