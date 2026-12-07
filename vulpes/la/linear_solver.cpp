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

#include "vulpes/la/linear_solver.hpp"

#include <cassert>
#include <iostream>
#include <string>

#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/pcout.hpp"

namespace vulpes {
namespace la {

LinearSolver::LinearSolver(Type solver_type, PrecondType pc_type) {
  init(solver_type, pc_type);
}

void LinearSolver::init(Type solver_type, PrecondType pc_type) {
  PetscCallAbortWorld(KSPCreate(PETSC_COMM_WORLD, &m_ksp));

  setType(solver_type);
  setPreconditioner(pc_type);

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
    case PrecondOnly:
      PetscCallAbortWorld(KSPSetType(m_ksp, KSPPREONLY));
      break;
    default:
      PetscCheckAbort(
          false, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
          "Unhandled LinearSolver type");
  }
}

void LinearSolver::setPreconditioner(PrecondType pc_type) {
  PC pc;
  PetscCallAbortWorld(KSPGetPC(m_ksp, &pc));

  switch (pc_type) {
    case NoPrecond:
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
      PetscCheckAbort(
          false, PETSC_COMM_WORLD, PETSC_ERR_SUP,
          "This preconditioner requires HYPRE");
#else
      PetscCallAbortWorld(PCSetType(pc, PCHYPRE));
      PetscCallAbortWorld(PCHYPRESetType(pc, "boomeramg"));
#endif
      break;
    case EuclidILU:
#if !defined(PETSC_HAVE_HYPRE)
      PetscCheckAbort(
          false, PETSC_COMM_WORLD, PETSC_ERR_SUP,
          "This preconditioner requires HYPRE");
#else
      PetscCallAbortWorld(PCSetType(pc, PCHYPRE));
      PetscCallAbortWorld(PCHYPRESetType(pc, "euclid"));
#endif
      break;
    case LU:
      PetscCallAbortWorld(PCSetType(pc, PCLU));
      break;
    case Cholesky:
      PetscCallAbortWorld(PCSetType(pc, PCCHOLESKY));
      break;
    case SuperLU:
      PetscCallAbortWorld(PCSetType(pc, PCLU));
#if !defined(PETSC_HAVE_SUPERLU_DIST)
      PetscCheckAbort(
          false, PETSC_COMM_WORLD, PETSC_ERR_SUP,
          "This solver requires SUPERLU_DIST");
#else
      PetscCallAbortWorld(PCFactorSetMatSolverType(pc, MATSOLVERSUPERLU_DIST));
#endif
      break;
    case MUMPS:
      PetscCallAbortWorld(PCSetType(pc, PCLU));
#if !defined(PETSC_HAVE_MUMPS)
      PetscCheckAbort(
          false, PETSC_COMM_WORLD, PETSC_ERR_SUP, "This solver requires MUMPS");
#else
      PetscCallAbortWorld(PCFactorSetMatSolverType(pc, MATSOLVERMUMPS));
#endif
      break;
    case GAMG:
      PetscCallAbortWorld(PCSetType(pc, PCGAMG));
      break;
    default:
      PetscCheckAbort(
          false, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
          "Unhandled LinearSolver preconditioner type");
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

void LinearSolver::setOperators(const SparseMatrix& A) {
  PetscCallAbortWorld(
      KSPSetOperators(m_ksp, A.getPetscMatrix(), A.getPetscMatrix()));
  setUp();
}

void LinearSolver::setOperators(const SparseMatrix& A, const SparseMatrix& P) {
  PetscCallAbortWorld(
      KSPSetOperators(m_ksp, A.getPetscMatrix(), P.getPetscMatrix()));
  setUp();
}

void LinearSolver::setUp() {
  // The GAMG level smoothers are created and read their options in KSPSetUp.
  // The point-block smoother is set in the global options database only for
  // the duration of the setup of this solver, so that it does not leak into
  // the other solvers. An option given by the user takes precedence.
  PetscBool user_set = PETSC_FALSE;
  PetscCallAbortWorld(
      PetscOptionsHasName(nullptr, nullptr, "-mg_levels_pc_type", &user_set));
  const bool set_smoother = m_point_block_smoother && !user_set;
  if (set_smoother) {
    setPETScOptionValue("-mg_levels_pc_type", "pbjacobi");
  }
  PetscCallAbortWorld(KSPSetUp(m_ksp));
  if (set_smoother) {
    PetscCallAbortWorld(PetscOptionsClearValue(nullptr, "-mg_levels_pc_type"));
  }
}

void LinearSolver::solve(const Vector& b, Vector& x) {
  PetscCallAbortWorld(KSPSolve(m_ksp, b.getPetscVector(), x.getPetscVector()));
}

void LinearSolver::applyPreconditioner(const Vector& b, Vector& x) {
  PC pc = getPC();
  PetscCallAbortWorld(PCApply(pc, b.getPetscVector(), x.getPetscVector()));
  // local check: a failed set-up (e.g. a zero pivot) is not reported by PCApply
  PCFailedReason reason;
  PetscCallAbortWorld(PCGetFailedReason(pc, &reason));
  PetscCheckAbort(
      reason == PC_NOERROR, PETSC_COMM_WORLD, PETSC_ERR_CONV_FAILED,
      "preconditioner failed, PCFailedReason %d", static_cast<int>(reason));
}

PetscInt LinearSolver::getIterationCount() {
  PetscInt its;
  PetscCallAbortWorld(KSPGetIterationNumber(m_ksp, &its));
  return its;
}

void LinearSolver::setNormType(KSPNormType type) {
  PetscCallAbortWorld(KSPSetNormType(m_ksp, type));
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

  pcout << "Solver converged in " << its << " iterations with residual norm "
        << norm << " (reason: " << KSPConvergedReasons[reason] << ")"
        << std::endl;
}

LinearSolver::~LinearSolver() {
  PetscCallAbortWorld(KSPDestroy(&m_ksp));
}

namespace internal {
/**
 * Converts the enums for the different relaxation types to the respective
 * strings for PETSc.
 */
std::string to_string(DataBoomerAMG::RelaxationType relaxation_type) {
  std::string string_type;
  switch (relaxation_type) {
    case DataBoomerAMG::RelaxationType::Jacobi:
      string_type = "jacobi";
      break;
    case DataBoomerAMG::RelaxationType::sequentialGaussSeidel:
      string_type = "sequential-gauss-seidel";
      break;
    case DataBoomerAMG::RelaxationType::seqboundaryGaussSeidel:
      string_type = "seqboundary-gauss-seidel";
      break;
    case DataBoomerAMG::RelaxationType::SORJacobi:
      string_type = "sor/jacobi";
      break;
    case DataBoomerAMG::RelaxationType::backwardSORJacobi:
      string_type = "backward-sor/jacobi";
      break;
    case DataBoomerAMG::RelaxationType::symmetricSORJacobi:
      string_type = "symmetric-sor/jacobi";
      break;
    case DataBoomerAMG::RelaxationType::l1scaledSORJacobi:
      string_type = "l1scaled-sor/jacobi";
      break;
    case DataBoomerAMG::RelaxationType::GaussianElimination:
      string_type = "gaussian-elimination";
      break;
    case DataBoomerAMG::RelaxationType::l1GaussSeidel:
      string_type = "l1-gauss-seidel";
      break;
    case DataBoomerAMG::RelaxationType::backwardl1GaussSeidel:
      string_type = "backward-l1-gauss-seidel";
      break;
    case DataBoomerAMG::RelaxationType::CG:
      string_type = "cg";
      break;
    case DataBoomerAMG::RelaxationType::Chebyshev:
      string_type = "chebyshev";
      break;
    case DataBoomerAMG::RelaxationType::FCFJacobi:
      string_type = "fcf-jacobi";
      break;
    case DataBoomerAMG::RelaxationType::l1scaledJacobi:
      string_type = "l1scaled-jacobi";
      break;
    default:
      PetscCheckAbort(
          false, PETSC_COMM_WORLD, PETSC_ERR_SUP,
          "Unsupported BoomerAMG relaxation type");
  }
  return string_type;
}
}  // namespace internal

void LinearSolver::setOptionsBoomerAMG(DataBoomerAMG additional_data) {
#if !defined(PETSC_HAVE_HYPRE)
  PetscCheckAbort(
      false, PETSC_COMM_WORLD, PETSC_ERR_SUP, "This method requires HYPRE");
#else
  PC pc;
  PetscCallAbortWorld(KSPGetPC(m_ksp, &pc));
  PetscCallAbortWorld(PCSetType(pc, const_cast<char*>(PCHYPRE)));
  PetscCallAbortWorld(PCHYPRESetType(pc, "boomeramg"));

  if (additional_data.output_details) {
    setPETScOptionValue("-pc_hypre_boomeramg_print_statistics", "1");
  }

  setPETScOptionValue(
      "-pc_hypre_boomeramg_agg_nl",
      std::to_string(additional_data.aggressive_coarsening_num_levels));

  setPETScOptionValue(
      "-pc_hypre_boomeramg_max_row_sum",
      std::to_string(additional_data.max_row_sum));

  setPETScOptionValue(
      "-pc_hypre_boomeramg_strong_threshold",
      std::to_string(additional_data.strong_threshold));

  // change to symmetric SOR/Jacobi when using a symmetric operator for
  // backward compatibility
  if (additional_data.relaxation_type_up ==
          DataBoomerAMG::RelaxationType::SORJacobi &&
      additional_data.symmetric_operator) {
    additional_data.relaxation_type_up =
        DataBoomerAMG::RelaxationType::symmetricSORJacobi;
  }

  if (additional_data.relaxation_type_down ==
          DataBoomerAMG::RelaxationType::SORJacobi &&
      additional_data.symmetric_operator) {
    additional_data.relaxation_type_down =
        DataBoomerAMG::RelaxationType::symmetricSORJacobi;
  }

  if (additional_data.relaxation_type_coarse ==
          DataBoomerAMG::RelaxationType::SORJacobi &&
      additional_data.symmetric_operator) {
    additional_data.relaxation_type_coarse =
        DataBoomerAMG::RelaxationType::symmetricSORJacobi;
  }

  auto relaxation_type_is_symmetric =
      [](DataBoomerAMG::RelaxationType relaxation_type) {
        return relaxation_type == DataBoomerAMG::RelaxationType::Jacobi ||
               relaxation_type ==
                   DataBoomerAMG::RelaxationType::symmetricSORJacobi ||
               relaxation_type ==
                   DataBoomerAMG::RelaxationType::GaussianElimination ||
               relaxation_type ==
                   DataBoomerAMG::RelaxationType::l1scaledJacobi ||
               relaxation_type == DataBoomerAMG::RelaxationType::CG ||
               relaxation_type == DataBoomerAMG::RelaxationType::Chebyshev;
      };

  PetscCheckAbort(
      !additional_data.symmetric_operator ||
          relaxation_type_is_symmetric(additional_data.relaxation_type_up),
      PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP,
      "Use a symmetric smoother for relaxation_type_up");

  PetscCheckAbort(
      !additional_data.symmetric_operator ||
          relaxation_type_is_symmetric(additional_data.relaxation_type_down),
      PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP,
      "Use a symmetric smoother for relaxation_type_down");

  PetscCheckAbort(
      !additional_data.symmetric_operator ||
          relaxation_type_is_symmetric(additional_data.relaxation_type_coarse),
      PETSC_COMM_WORLD, PETSC_ERR_ARG_INCOMP,
      "Use a symmetric smoother for relaxation_type_coarse");

  setPETScOptionValue(
      "-pc_hypre_boomeramg_relax_type_up",
      internal::to_string(additional_data.relaxation_type_up));
  setPETScOptionValue(
      "-pc_hypre_boomeramg_relax_type_down",
      internal::to_string(additional_data.relaxation_type_down));
  setPETScOptionValue(
      "-pc_hypre_boomeramg_relax_type_coarse",
      internal::to_string(additional_data.relaxation_type_coarse));
  setPETScOptionValue(
      "-pc_hypre_boomeramg_grid_sweeps_coarse",
      std::to_string(additional_data.n_sweeps_coarse));

  setPETScOptionValue(
      "-pc_hypre_boomeramg_tol", std::to_string(additional_data.tol));
  setPETScOptionValue(
      "-pc_hypre_boomeramg_max_iter", std::to_string(additional_data.max_iter));

  if (additional_data.w_cycle) {
    setPETScOptionValue("-pc_hypre_boomeramg_cycle_type", "W");
  }

  PetscCallAbortWorld(PCSetFromOptions(pc));
#endif
}

void LinearSolver::setOptionsGAMG(const DataGAMG& data) {
  PC pc;
  PetscCallAbortWorld(KSPGetPC(m_ksp, &pc));
  PetscCallAbortWorld(PCSetType(pc, PCGAMG));
  // the level smoother is applied in setUp(), when the levels are created
  m_point_block_smoother = data.point_block_smoother;
  // read the user options first, so that the values below are kept
  PetscCallAbortWorld(PCSetFromOptions(pc));
  PetscCallAbortWorld(PCGAMGSetType(pc, PCGAMGAGG));
  PetscReal threshold = data.threshold;
  PetscCallAbortWorld(PCGAMGSetThreshold(pc, &threshold, 1));
  PetscCallAbortWorld(
      PCGAMGSetNSmooths(pc, static_cast<PetscInt>(data.n_smooths)));
  PetscCallAbortWorld(PCGAMGSetAggressiveLevels(
      pc, static_cast<PetscInt>(data.aggressive_levels)));
  PetscCallAbortWorld(
      PCGAMGSetCoarseEqLim(pc, static_cast<PetscInt>(data.coarse_eq_limit)));
  PetscCallAbortWorld(PCGAMGSetReuseInterpolation(
      pc, data.reuse_interpolation ? PETSC_TRUE : PETSC_FALSE));
}

}  // namespace la
}  // namespace vulpes
