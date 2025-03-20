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

#include "vulpes/la/linear_solver.hpp"

#include <iostream>

#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace la {

LinearSolver::LinearSolver(Type solver_type, PrecondType pc_type) {
  init(solver_type, pc_type);
}

void LinearSolver::init(Type solver_type, PrecondType pc_type) {
  PetscCallAbortWorld(KSPCreate(PETSC_COMM_WORLD, &m_ksp));

  setType(solver_type);
  // if the solver is not direct
  if (solver_type < LU) {
    setPreconditioner(pc_type);
  } else {
    assert(pc_type == None);
    if (pc_type != None) {
      std::cout << "WARNING: setting preconditioner with direct method solver. "
                   "Will likely produce unwanted results!"
                << std::endl;
    }
  }

  // Set default options
  PetscCallAbortWorld(
      KSPSetTolerances(m_ksp, 1e-8, 1e-10, PETSC_DEFAULT, 1000));
  PetscCallAbortWorld(KSPSetInitialGuessNonzero(m_ksp, PETSC_FALSE));
}

void LinearSolver::setType(Type solver_type) {
  switch (solver_type) {
    case CG:
      PetscCallAbortWorld(KSPSetType(m_ksp, KSPCG));
      break;
    case GMRES:
      PetscCallAbortWorld(KSPSetType(m_ksp, KSPGMRES));
      // Default GMRES options
      PetscCallAbortWorld(KSPGMRESSetRestart(m_ksp, 30));
      break;
    case BiCGStab:
      PetscCallAbortWorld(KSPSetType(m_ksp, KSPBCGS));
      break;
    case MINRES:
      PetscCallAbortWorld(KSPSetType(m_ksp, KSPMINRES));
      break;
    case LU:
      PetscCallAbortWorld(KSPSetType(m_ksp, KSPPREONLY));
      PC pc;
      PetscCallAbortWorld(KSPGetPC(m_ksp, &pc));
      PetscCallAbortWorld(PCSetType(pc, PCLU));
      break;
    case Cholesky:
      PetscCallAbortWorld(KSPSetType(m_ksp, KSPPREONLY));
      PC pc_chol;
      PetscCallAbortWorld(KSPGetPC(m_ksp, &pc_chol));
      PetscCallAbortWorld(PCSetType(pc_chol, PCCHOLESKY));
      break;
    case SuperLU:
      PetscCallAbortWorld(KSPSetType(m_ksp, KSPPREONLY));
      PC pc_superlu;
      PetscCallAbortWorld(KSPGetPC(m_ksp, &pc_superlu));
      PetscCallAbortWorld(PCSetType(pc_superlu, PCLU));
#if !defined(PETSC_HAVE_SUPERLU_DIST)
      SETERRQ(
          PETSC_COMM_WORLD, PETSC_ERR_SUP, "This solver requires SUPERLU_DIST");
#else
      PetscCallAbortWorld(
          PCFactorSetMatSolverType(pc_superlu, MATSOLVERSUPERLU_DIST));
#endif
      break;
    case MUMPS:
      PetscCallAbortWorld(KSPSetType(m_ksp, KSPPREONLY));
      PC pc_mumps;
      PetscCallAbortWorld(KSPGetPC(m_ksp, &pc_mumps));
      PetscCallAbortWorld(PCSetType(pc_mumps, PCLU));
#if !defined(PETSC_HAVE_MUMPS)
      SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_SUP, "This solver requires MUMPS");
#else
      PetscCallAbortWorld(PCFactorSetMatSolverType(pc_mumps, MATSOLVERMUMPS));
#endif
      break;
    default:
      assert(false && "Unhandled solver enum value");
      PetscCallAbortWorld(KSPSetType(m_ksp, KSPGMRES));
      break;
  }
}

void LinearSolver::setPreconditioner(PrecondType pc_type) {
  PC pc;
  PetscCallAbortWorld(KSPGetPC(m_ksp, &pc));

  switch (pc_type) {
    case None:
      PetscCallAbortWorld(PCSetType(pc, PCNONE));
      break;
    case Jacobi:
      PetscCallAbortWorld(PCSetType(pc, PCJACOBI));
      break;
    case SOR:
      PetscCallAbortWorld(PCSetType(pc, PCSOR));
      break;
    case ASM:
      PetscCallAbortWorld(PCSetType(pc, PCASM));
      break;
    case BlockJacobi:
      PetscCallAbortWorld(PCSetType(pc, PCBJACOBI));
      break;
    case BoomerAMG:
#if !defined(PETSC_HAVE_HYPRE)
      SETERRQ(
          PETSC_COMM_WORLD, PETSC_ERR_SUP,
          "This preconditioner requires HYPRE");
#else
      PetscCallAbortWorld(PCSetType(pc, PCHYPRE));
      PetscCallAbortWorld(PCHYPRESetType(pc, "boomeramg"));
#endif
      break;
    case EuclidILU:
#if !defined(PETSC_HAVE_HYPRE)
      SETERRQ(
          PETSC_COMM_WORLD, PETSC_ERR_SUP,
          "This preconditioner requires HYPRE");
#else
      PetscCallAbortWorld(PCSetType(pc, PCHYPRE));
      PetscCallAbortWorld(PCHYPRESetType(pc, "euclid"));
#endif
      break;
    default:
      assert(false && "Unhandled preconditioner enum value");
      PetscCallAbortWorld(PCSetType(pc, PCNONE));
      break;
  }
}

void LinearSolver::setTolerances(
    PetscReal rtol, PetscReal abstol, PetscReal dtol, PetscInt maxits) {
  PetscCallAbortWorld(KSPSetTolerances(m_ksp, rtol, abstol, dtol, maxits));
}

void LinearSolver::setRelativeTolerance(PetscReal rtol) {
  PetscReal current_atol, current_dtol;
  PetscInt current_maxits;
  PetscCallAbortWorld(KSPGetTolerances(
      m_ksp, NULL, &current_atol, &current_dtol, &current_maxits));
  PetscCallAbortWorld(KSPSetTolerances(
      m_ksp, rtol, current_atol, current_dtol, current_maxits));
}

void LinearSolver::setAbsoluteTolerance(PetscReal abstol) {
  PetscReal current_rtol, current_dtol;
  PetscInt current_maxits;
  PetscCallAbortWorld(KSPGetTolerances(
      m_ksp, &current_rtol, NULL, &current_dtol, &current_maxits));
  PetscCallAbortWorld(KSPSetTolerances(
      m_ksp, current_rtol, abstol, current_dtol, current_maxits));
}

void LinearSolver::setMaxIterations(PetscInt maxits) {
  PetscReal current_rtol, current_atol, current_dtol;
  PetscCallAbortWorld(KSPGetTolerances(
      m_ksp, &current_rtol, &current_atol, &current_dtol, NULL));
  PetscCallAbortWorld(KSPSetTolerances(
      m_ksp, current_rtol, current_atol, current_dtol, maxits));
}

void LinearSolver::setInitialGuessNonzero(bool nonzero) {
  PetscCallAbortWorld(
      KSPSetInitialGuessNonzero(m_ksp, nonzero ? PETSC_TRUE : PETSC_FALSE));
}

void LinearSolver::setGMRESRestart(PetscInt restart) {
  PetscCallAbortWorld(KSPGMRESSetRestart(m_ksp, restart));
}

void LinearSolver::setSORParameters(
    PetscReal omega, PetscInt iterations, PetscReal rtol) {
  PC pc;
  PetscCallAbortWorld(KSPGetPC(m_ksp, &pc));
  PetscCallAbortWorld(PCSORSetOmega(pc, omega));
  PetscCallAbortWorld(PCSORSetIterations(pc, iterations, rtol));
}

void LinearSolver::setHYPREAMGOptions(
    PetscInt maxLevels,
    PetscReal strongThreshold,
    PetscInt maxIter,
    PetscReal tolerance) {
#if !defined(PETSC_HAVE_HYPRE)
  SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_SUP, "This method requires HYPRE");
#else
  PC pc;
  PetscCallAbortWorld(KSPGetPC(m_ksp, &pc));
  // PetscCallAbortWorld(PCHYPREBoomerAMGSetMaxLevels(pc, maxLevels));
  // PetscCallAbortWorld(PCHYPREBoomerAMGSetStrongThreshold(pc,
  // strongThreshold)); PetscCallAbortWorld(PCHYPREBoomerAMGSetMaxIter(pc,
  // maxIter)); PetscCallAbortWorld(PCHYPREBoomerAMGSetTol(pc, tolerance));
#endif
}

void LinearSolver::setOperators(const SparseMatrix& A) {
  PetscCallAbortWorld(
      KSPSetOperators(m_ksp, A.getPetscMatrix(), A.getPetscMatrix()));
  PetscCallAbortWorld(KSPSetUp(m_ksp));
}

void LinearSolver::setOperators(const SparseMatrix& A, const SparseMatrix& P) {
  PetscCallAbortWorld(
      KSPSetOperators(m_ksp, A.getPetscMatrix(), P.getPetscMatrix()));
  PetscCallAbortWorld(KSPSetUp(m_ksp));
}

void LinearSolver::solve(const Vector& b, Vector& x) {
  PetscCallAbortWorld(KSPSolve(m_ksp, b.getPetscVector(), x.getPetscVector()));
}

PetscInt LinearSolver::getIterationCount() {
  PetscInt its;
  PetscCallAbortWorld(KSPGetIterationNumber(m_ksp, &its));
  return its;
}

PetscReal LinearSolver::getResidualNorm() {
  PetscReal norm;
  PetscCallAbortWorld(KSPGetResidualNorm(m_ksp, &norm));
  return norm;
}

KSPConvergedReason LinearSolver::getConvergenceReason() {
  KSPConvergedReason reason;
  PetscCallAbortWorld(KSPGetConvergedReason(m_ksp, &reason));
  return reason;
}

PC LinearSolver::getPC() {
  PC pc;
  PetscCallAbortWorld(KSPGetPC(m_ksp, &pc));
  return pc;
}

void LinearSolver::printConvergenceInfo() {
  PetscInt its;
  PetscCallAbortWorld(KSPGetIterationNumber(m_ksp, &its));

  KSPConvergedReason reason;
  PetscCallAbortWorld(KSPGetConvergedReason(m_ksp, &reason));

  PetscReal norm;
  PetscCallAbortWorld(KSPGetResidualNorm(m_ksp, &norm));

  std::cout << "Solver converged in " << its
            << " iterations with residual norm " << norm
            << " (reason: " << reason << ")" << std::endl;
}

LinearSolver::~LinearSolver() {
  PetscCallAbortWorld(KSPDestroy(&m_ksp));
}

}  // namespace la
}  // namespace vulpes
