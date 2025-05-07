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

#include <petscksp.h>
#include <petscmat.h>

#include <iostream>
#include <vector>

#include <Eigen/Dense>

// 1. nested mat
// 2. block mat
// 3. standard mat

// 1. GMRES
// 2. LU

// 2D/3D (2x2 vs 3x3 blocks)
// block size (i.e. order)
// number of elements
// number of procs
constexpr int dim = 3;

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
// Other necessary includes like PETSc and Eigen headers

int test_nested(int glob_ne, int order) {
  // Start total timing
  auto start_total = std::chrono::high_resolution_clock::now();

  // Timing variables (in ms)
  double t_mat_create = 0, t_mat_duplicate = 0, t_mat_fill = 0;
  double t_mat_assembly = 0, t_nested_matrix = 0, t_vec_creation = 0;
  double t_gmres = 0, t_lu = 0;

  auto t0 = std::chrono::high_resolution_clock::now();
  // Initial setup and matrix creation
  PetscMPIInt rank, size;
  PetscCall(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
  PetscCall(MPI_Comm_size(PETSC_COMM_WORLD, &size));
  if (glob_ne % size) {
    std::cout << "size not compatible with ne" << std::endl;
    std::exit(-1);
  }
  const int cell_dof = std::pow(order + 1, dim);
  const int loc_ne = glob_ne / size;
  const int glob_dof = glob_ne * cell_dof;
  const int loc_dof = loc_ne * cell_dof;

  /* Create submatrix A11 */
  Mat submats[dim * dim];
  Mat& A11 = submats[0];
  PetscCall(MatCreate(PETSC_COMM_WORLD, &A11));
  PetscCall(MatSetSizes(A11, loc_dof, loc_dof, glob_dof, glob_dof));
  PetscCall(MatSetType(A11, MATAIJ));
  PetscCall(MatMPIAIJSetPreallocation(A11, cell_dof, NULL, 0, NULL));
  PetscCall(MatSetUp(A11));
  auto t1 = std::chrono::high_resolution_clock::now();
  t_mat_create = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Duplicate A11 to create the remaining submatrices */
  t0 = std::chrono::high_resolution_clock::now();
  for (int i = 1; i < dim * dim; ++i) {
    PetscCall(MatDuplicate(submats[0], MAT_DO_NOT_COPY_VALUES, &submats[i]));
  }
  t1 = std::chrono::high_resolution_clock::now();
  t_mat_duplicate = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Fill each submatrix with dummy values. */
  t0 = std::chrono::high_resolution_clock::now();
  for (int cid_loc = 0; cid_loc < loc_ne; ++cid_loc) {
    const int cid = cid_loc + rank * loc_ne;
    Eigen::MatrixXd locA = Eigen::MatrixXd::Random(cell_dof, cell_dof);
    std::vector<int> idxs;
    for (int j = cid * cell_dof; j < (cid + 1) * cell_dof; ++j) {
      idxs.push_back(j);
    }
    for (int i = 0; i < dim * dim; ++i) {
      PetscCall(MatSetValues(
          submats[i], cell_dof, idxs.data(), cell_dof, idxs.data(), locA.data(),
          ADD_VALUES));
    }
  }
  t1 = std::chrono::high_resolution_clock::now();
  t_mat_fill = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Assemble the submatrices */
  t0 = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < dim * dim; ++i) {
    PetscCall(MatAssemblyBegin(submats[i], MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(submats[i], MAT_FINAL_ASSEMBLY));
  }
  t1 = std::chrono::high_resolution_clock::now();
  t_mat_assembly = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Create the nested (block) matrix. */
  t0 = std::chrono::high_resolution_clock::now();
  Mat A;
  {
    PetscCall(
        MatCreateNest(PETSC_COMM_WORLD, dim, NULL, dim, NULL, submats, &A));
    PetscCall(MatSetUp(A));
  }
  t1 = std::chrono::high_resolution_clock::now();
  t_nested_matrix = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* View the nested matrix to see its block structure */
  PetscCall(MatView(A, PETSC_VIEWER_STDOUT_WORLD));

  /* Create solution and RHS vectors */
  t0 = std::chrono::high_resolution_clock::now();
  Vec x, b;
  PetscCall(MatCreateVecs(A, &x, &b));
  t1 = std::chrono::high_resolution_clock::now();
  t_vec_creation = std::chrono::duration<double, std::milli>(t1 - t0).count();

  PetscCall(VecSetRandom(b, NULL));
  PetscCall(VecSet(x, 0.0));

  /***********************
   * Solve with GMRES   *
   ***********************/
  t0 = std::chrono::high_resolution_clock::now();
  KSP ksp;
  PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetType(ksp, KSPGMRES));
  PetscCall(KSPSetTolerances(ksp, 1e-5, PETSC_DEFAULT, PETSC_DEFAULT, 200));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(KSPDestroy(&ksp));
  t1 = std::chrono::high_resolution_clock::now();
  t_gmres = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Reinitialize x to zero if needed for LU solve */
  PetscCall(VecSet(x, 0.0));

  /***********************
   * Solve with LU      *
   ***********************/
  t0 = std::chrono::high_resolution_clock::now();
  PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetType(ksp, KSPPREONLY));
  PC pc;
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCSetType(pc, PCLU));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(KSPDestroy(&ksp));
  t1 = std::chrono::high_resolution_clock::now();
  t_lu = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Clean up solvers and vectors */
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(MatDestroy(&A));
  for (int i = 0; i < dim * dim; ++i) {
    PetscCall(MatDestroy(&submats[i]));
  }

  auto end_total = std::chrono::high_resolution_clock::now();
  double t_total =
      std::chrono::duration<double, std::milli>(end_total - start_total)
          .count();

  // Print a timing summary table (only from rank 0)
  if (rank == 0) {
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\nTiming Summary (ms):\n";
    std::cout << "----------------------------------------\n";
    std::cout << std::setw(25) << "Operation" << std::setw(15) << "Time (ms)"
              << "\n";
    std::cout << "----------------------------------------\n";
    std::cout << std::setw(25) << "Matrix Creation" << std::setw(15)
              << t_mat_create << "\n";
    std::cout << std::setw(25) << "Matrix Duplication" << std::setw(15)
              << t_mat_duplicate << "\n";
    std::cout << std::setw(25) << "Matrix Fill" << std::setw(15) << t_mat_fill
              << "\n";
    std::cout << std::setw(25) << "Matrix Assembly" << std::setw(15)
              << t_mat_assembly << "\n";
    std::cout << std::setw(25) << "Nested Matrix Creation" << std::setw(15)
              << t_nested_matrix << "\n";
    std::cout << std::setw(25) << "Vector Creation" << std::setw(15)
              << t_vec_creation << "\n";
    std::cout << std::setw(25) << "GMRES Solve" << std::setw(15) << t_gmres
              << "\n";
    std::cout << std::setw(25) << "LU Solve" << std::setw(15) << t_lu << "\n";
    std::cout << "----------------------------------------\n";
    std::cout << std::setw(25) << "Total" << std::setw(15) << t_total << "\n";
  }
  return 0;
}

int test_manual(int glob_ne, int order) {
  // Start total timing
  auto start_total = std::chrono::high_resolution_clock::now();

  // Timing variables (in ms)
  double t_mat_create = 0, t_mat_duplicate = 0, t_mat_fill = 0;
  double t_mat_assembly = 0, t_nested_matrix = 0, t_vec_creation = 0;
  double t_gmres = 0, t_lu = 0;

  auto t0 = std::chrono::high_resolution_clock::now();
  // Initial setup and matrix creation
  PetscMPIInt rank, size;
  PetscCall(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
  PetscCall(MPI_Comm_size(PETSC_COMM_WORLD, &size));
  if (glob_ne % size) {
    std::cout << "size not compatible with ne" << std::endl;
    std::exit(-1);
  }
  const int cell_dof = std::pow(order + 1, dim);
  const int loc_ne = glob_ne / size;
  const int glob_dof = glob_ne * cell_dof;
  const int loc_dof = loc_ne * cell_dof;

  /* Create submatrix A11 */
  Mat A;
  PetscCall(MatCreate(PETSC_COMM_WORLD, &A));
  PetscCall(MatSetSizes(
      A, loc_dof * dim, loc_dof * dim, glob_dof * dim, glob_dof * dim));
  PetscCall(MatSetType(A, MATAIJ));
  PetscCall(
      MatMPIAIJSetPreallocation(A, cell_dof, NULL, (dim - 1) * cell_dof, NULL));
  PetscCall(MatSetUp(A));
  auto t1 = std::chrono::high_resolution_clock::now();
  t_mat_create = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Fill each submatrix with dummy values. */
  t0 = std::chrono::high_resolution_clock::now();
  for (int cid_loc = 0; cid_loc < loc_ne; ++cid_loc) {
    const int cid = cid_loc + rank * loc_ne;
    Eigen::MatrixXd locA = Eigen::MatrixXd::Random(cell_dof, cell_dof);
    for (int i = 0; i < dim; ++i) {
      for (int j = 0; j < dim; ++j) {
        std::vector<int> idxsi, idxsj;
        int offset_i = i * cell_dof * glob_ne;
        int offset_j = j * cell_dof * glob_ne;
        for (int k = cid * cell_dof; k < (cid + 1) * cell_dof; ++k) {
          idxsi.push_back(k + offset_i);
          idxsj.push_back(k + offset_j);
        }
        PetscCall(MatSetValues(
            A, cell_dof, idxsi.data(), cell_dof, idxsj.data(), locA.data(),
            ADD_VALUES));
      }
    }
  }
  t1 = std::chrono::high_resolution_clock::now();
  t_mat_fill = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Assemble the submatrices */
  t0 = std::chrono::high_resolution_clock::now();
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  t1 = std::chrono::high_resolution_clock::now();
  t_mat_assembly = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Create solution and RHS vectors */
  t0 = std::chrono::high_resolution_clock::now();
  Vec x, b;
  PetscCall(MatCreateVecs(A, &x, &b));
  t1 = std::chrono::high_resolution_clock::now();
  t_vec_creation = std::chrono::duration<double, std::milli>(t1 - t0).count();

  PetscCall(VecSetRandom(b, NULL));
  PetscCall(VecSet(x, 0.0));

  /***********************
   * Solve with GMRES   *
   ***********************/
  t0 = std::chrono::high_resolution_clock::now();
  KSP ksp;
  PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetType(ksp, KSPGMRES));
  PetscCall(KSPSetTolerances(ksp, 1e-5, PETSC_DEFAULT, PETSC_DEFAULT, 200));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(KSPDestroy(&ksp));
  t1 = std::chrono::high_resolution_clock::now();
  t_gmres = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Reinitialize x to zero if needed for LU solve */
  PetscCall(VecSet(x, 0.0));

  /***********************
   * Solve with LU      *
   ***********************/
  t0 = std::chrono::high_resolution_clock::now();
  PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetType(ksp, KSPPREONLY));
  PC pc;
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCSetType(pc, PCLU));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(KSPDestroy(&ksp));
  t1 = std::chrono::high_resolution_clock::now();
  t_lu = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Clean up solvers and vectors */
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(MatDestroy(&A));

  auto end_total = std::chrono::high_resolution_clock::now();
  double t_total =
      std::chrono::duration<double, std::milli>(end_total - start_total)
          .count();

  // Print a timing summary table (only from rank 0)
  if (rank == 0) {
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\nTiming Summary (ms):\n";
    std::cout << "----------------------------------------\n";
    std::cout << std::setw(25) << "Operation" << std::setw(15) << "Time (ms)"
              << "\n";
    std::cout << "----------------------------------------\n";
    std::cout << std::setw(25) << "Matrix Creation" << std::setw(15)
              << t_mat_create << "\n";
    std::cout << std::setw(25) << "Matrix Duplication" << std::setw(15)
              << t_mat_duplicate << "\n";
    std::cout << std::setw(25) << "Matrix Fill" << std::setw(15) << t_mat_fill
              << "\n";
    std::cout << std::setw(25) << "Matrix Assembly" << std::setw(15)
              << t_mat_assembly << "\n";
    std::cout << std::setw(25) << "Nested Matrix Creation" << std::setw(15)
              << t_nested_matrix << "\n";
    std::cout << std::setw(25) << "Vector Creation" << std::setw(15)
              << t_vec_creation << "\n";
    std::cout << std::setw(25) << "GMRES Solve" << std::setw(15) << t_gmres
              << "\n";
    std::cout << std::setw(25) << "LU Solve" << std::setw(15) << t_lu << "\n";
    std::cout << "----------------------------------------\n";
    std::cout << std::setw(25) << "Total" << std::setw(15) << t_total << "\n";
  }
  return 0;
}

int test_block(int glob_ne, int order) {
  // Start total timing
  auto start_total = std::chrono::high_resolution_clock::now();

  // Timing variables (in ms)
  double t_mat_create = 0, t_mat_fill = 0, t_mat_assembly = 0;
  double t_vec_creation = 0, t_gmres = 0, t_lu = 0;

  PetscMPIInt rank, size;
  auto t0 = std::chrono::high_resolution_clock::now();
  PetscCall(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
  PetscCall(MPI_Comm_size(PETSC_COMM_WORLD, &size));
  if (glob_ne % size) {
    std::cout << "size not compatible with ne" << std::endl;
    std::exit(-1);
  }
  const int cell_dof = std::pow(order + 1, dim);
  const int loc_ne = glob_ne / size;
  const int glob_dof = glob_ne * cell_dof;
  const int loc_dof = loc_ne * cell_dof;

  // In the block matrix, the block size is cell_dof.
  // The matrix has (glob_ne * dim) block rows and columns.
  auto t1 = std::chrono::high_resolution_clock::now();
  t_mat_create = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Create PETSc block matrix A */
  t0 = std::chrono::high_resolution_clock::now();
  Mat A;
  PetscCall(MatCreate(PETSC_COMM_WORLD, &A));
  PetscCall(MatSetBlockSize(A, dim));
  // Set matrix sizes in terms of blocks. There are glob_ne*dim blocks globally.
  PetscCall(MatSetSizes(
      A, loc_dof * dim, loc_dof * dim, glob_dof * dim, glob_dof * dim));
  PetscCall(MatSetType(A, MATAIJ));
  // Preallocate a few block-nonzeros per block row. Adjust as needed.
  PetscCall(MatMPIAIJSetPreallocation(
      A, cell_dof * dim, NULL, (dim - 1) * cell_dof * dim, NULL));
  PetscCall(MatSetUp(A));
  t1 = std::chrono::high_resolution_clock::now();
  t_mat_create += std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Create one random block matrix (the cell contribution)
     of size (dim * cell_dof) x (dim * cell_dof) */

  /* Insert block contributions for each local cell.
     For each cell we compute the corresponding block row and column indices.
     These indices are in terms of blocks (not individual rows), and they run
     from cid*dim to cid*dim+dim-1. */
  t0 = std::chrono::high_resolution_clock::now();
  for (int cid_loc = 0; cid_loc < loc_ne; ++cid_loc) {
    Eigen::MatrixXd blockA =
        Eigen::MatrixXd::Random(dim * cell_dof, dim * cell_dof);
    const int cid = cid_loc + rank * loc_ne;
    std::vector<PetscInt> idxs;
    for (int k = cid * cell_dof; k < (cid + 1) * cell_dof; ++k) {
      idxs.push_back(k);
    }
    // Insert the entire block for this cell using blocked insertion.
    PetscCall(MatSetValuesBlocked(
        A, cell_dof, idxs.data(), cell_dof, idxs.data(), blockA.data(),
        ADD_VALUES));
  }
  t1 = std::chrono::high_resolution_clock::now();
  t_mat_fill = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Assemble the matrix */
  t0 = std::chrono::high_resolution_clock::now();
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  t1 = std::chrono::high_resolution_clock::now();
  t_mat_assembly = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Optionally view the assembled matrix */
  // PetscCall(PetscViewerPushFormat(PETSC_VIEWER_STDOUT_WORLD,
  // PETSC_VIEWER_ASCII_MATLAB)); PetscCall(MatView(A,
  // PETSC_VIEWER_STDOUT_WORLD));

  /* Create solution and RHS vectors */
  t0 = std::chrono::high_resolution_clock::now();
  Vec x, b;
  PetscCall(MatCreateVecs(A, &x, &b));
  t1 = std::chrono::high_resolution_clock::now();
  t_vec_creation = std::chrono::duration<double, std::milli>(t1 - t0).count();

  PetscCall(VecSetRandom(b, NULL));
  PetscCall(VecSet(x, 0.0));

  /***********************
   * Solve with GMRES   *
   ***********************/
  t0 = std::chrono::high_resolution_clock::now();
  KSP ksp;
  PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetType(ksp, KSPGMRES));
  PetscCall(KSPSetTolerances(ksp, 1e-5, PETSC_DEFAULT, PETSC_DEFAULT, 200));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(KSPDestroy(&ksp));
  t1 = std::chrono::high_resolution_clock::now();
  t_gmres = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Reinitialize x to zero for the LU solve */
  PetscCall(VecSet(x, 0.0));

  /***********************
   * Solve with LU      *
   ***********************/
  t0 = std::chrono::high_resolution_clock::now();
  PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetType(ksp, KSPPREONLY));
  PC pc;
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCSetType(pc, PCLU));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(KSPDestroy(&ksp));
  t1 = std::chrono::high_resolution_clock::now();
  t_lu = std::chrono::duration<double, std::milli>(t1 - t0).count();

  /* Clean up solvers and vectors */
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(MatDestroy(&A));

  auto end_total = std::chrono::high_resolution_clock::now();
  double t_total =
      std::chrono::duration<double, std::milli>(end_total - start_total)
          .count();

  // Print a timing summary table (only from rank 0)
  if (rank == 0) {
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\nTiming Summary (ms):\n";
    std::cout << "----------------------------------------\n";
    std::cout << std::setw(25) << "Operation" << std::setw(15) << "Time (ms)"
              << "\n";
    std::cout << "----------------------------------------\n";
    std::cout << std::setw(25) << "Matrix Creation" << std::setw(15)
              << t_mat_create << "\n";
    std::cout << std::setw(25) << "Matrix Fill" << std::setw(15) << t_mat_fill
              << "\n";
    std::cout << std::setw(25) << "Matrix Assembly" << std::setw(15)
              << t_mat_assembly << "\n";
    std::cout << std::setw(25) << "Vector Creation" << std::setw(15)
              << t_vec_creation << "\n";
    std::cout << std::setw(25) << "GMRES Solve" << std::setw(15) << t_gmres
              << "\n";
    std::cout << std::setw(25) << "LU Solve" << std::setw(15) << t_lu << "\n";
    std::cout << "----------------------------------------\n";
    std::cout << std::setw(25) << "Total" << std::setw(15) << t_total << "\n";
  }
  return 0;
}

int main(int argc, char** argv) {
  // params
  const int glob_ne = 64;
  const int order = 4;

  // init
  PetscCall(PetscInitialize(&argc, &argv, NULL, "Example"));

  test_nested(glob_ne, order);
  test_manual(glob_ne, order);
  test_block(glob_ne, order);
  PetscCall(PetscFinalize());
  return 0;
}
