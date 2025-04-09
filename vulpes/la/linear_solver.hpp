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

#ifndef VULPES_LA_LINEAR_SOLVER_HPP_
#define VULPES_LA_LINEAR_SOLVER_HPP_

#include <petscmat.h>
#include <petscsys.h>

#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/la/petsc_utils.hpp"


namespace vulpes {
namespace la {

class LinearSolver {
 public:
  enum Type {
    CG,        // Conjugate Gradient
    GMRES,     // Generalized Minimal Residual
    BiCGStab,  // Biconjugate Gradient Stabilized
    MINRES,    // Minimal Residual
    PrecondOnly    // Apply only preconditioner
  };

  enum PrecondType {
    NoPrecond,
    Jacobi,
    SOR,          // Successive Over-Relaxation
    ASM,          // Additive Schwarz Method
    BlockJacobi,
    BoomerAMG,    // HYPRE BoomerAMG
    EuclidILU,    // HYPRE ILU preconditioner
    LU,           // Direct LU factorization
    Cholesky,     // Direct Cholesky factorization
    SuperLU,      // SuperLU_DIST direct solver
    MUMPS         // MUMPS direct solver
  };

  LinearSolver(Type solver_type = CG, PrecondType pc_type = Jacobi);
  void init(Type solver_type = CG, PrecondType pc_type = Jacobi);
  void setType(Type solver_type);
  void setPreconditioner(PrecondType pc_type);
  void setTolerances(
      PetscReal rtol, PetscReal abstol, PetscReal dtol, PetscInt maxits);
  void setRelativeTolerance(PetscReal rtol);
  void setAbsoluteTolerance(PetscReal abstol);
  void setMaxIterations(PetscInt maxits);
  void setInitialGuessNonzero(bool nonzero);
  void setGMRESRestart(PetscInt restart);
  void setSORParameters(
      PetscReal omega, PetscInt iterations = 1, PetscReal rtol = 0.0);
  void setHYPREAMGOptions(
      PetscInt maxLevels = 25,
      PetscReal strongThreshold = 0.25,
      PetscInt maxIter = 1,
      PetscReal tolerance = 0.0);
  void setOperators(const SparseMatrix& A);
  void setOperators(const SparseMatrix& A, const SparseMatrix& P);
  void solve(const Vector& b, Vector& x);
  PetscInt getIterationCount();
  PetscReal getResidualNorm();
  KSPConvergedReason getConvergenceReason();
  PC getPC();
  const auto& getKSP() const { return m_ksp; }
  void printConvergenceInfo();

  ~LinearSolver();

 protected:
  KSP m_ksp;
};

}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_LINEAR_SOLVER_HPP_
