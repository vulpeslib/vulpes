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

#include <gtest/gtest.h>

#include <filesystem>
#include <iostream>
#include <string>

#include <unsupported/Eigen/SparseExtra>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/io.hpp"

namespace vulpes {

inline void loadMatrixFromFile(la::SparseMatrix& result, const std::string& filename) {
  Mat temp_mat;
  PetscViewer viewer;

  // 1. Usa il viewer binario (fondamentale per MatLoad)
  PetscCallAbortWorld(PetscViewerBinaryOpen(PETSC_COMM_WORLD, filename.c_str(), FILE_MODE_READ, &viewer));

  // 2. Carica la matrice (MatLoad chiama internamente MatAssemblyBegin/End su temp_mat)
  PetscCallAbortWorld(MatCreate(PETSC_COMM_WORLD, &temp_mat));
  PetscCallAbortWorld(MatLoad(temp_mat, viewer));
  PetscCallAbortWorld(PetscViewerDestroy(&viewer));

  // 3. Ottieni la matrice interna
  Mat internal_mat = result.getPetscMatrix();

  // 4. CORREZIONE: Assicurati che internal_mat sia assemblata prima di MatCopy
  // Anche se è vuota o nuova, PETSc deve sapere che la fase di inserimento è chiusa
  PetscCallAbortWorld(MatAssemblyBegin(internal_mat, MAT_FINAL_ASSEMBLY));
  PetscCallAbortWorld(MatAssemblyEnd(internal_mat, MAT_FINAL_ASSEMBLY));

  // 5. Copia i dati
  // Se result e temp_mat hanno block size differenti, PETSc lo gestirà grazie a .info
  PetscCallAbortWorld(MatCopy(temp_mat, internal_mat, DIFFERENT_NONZERO_PATTERN));

  // 6. Pulizia
  PetscCallAbortWorld(MatDestroy(&temp_mat));
}

inline void loadVectorFromFile(la::Vector& result, const std::string& filename) {
  Vec temp_vec;
  PetscViewer viewer;

  // 1. Usa il viewer binario (fondamentale per VecLoad)
  PetscCallAbortWorld(PetscViewerBinaryOpen(PETSC_COMM_WORLD, filename.c_str(), FILE_MODE_READ, &viewer));

  // 2. Carica il vettore (VecLoad chiama internamente VecAssemblyBegin/End su temp_vec)
  PetscCallAbortWorld(VecCreate(PETSC_COMM_WORLD, &temp_vec));
  PetscCallAbortWorld(VecLoad(temp_vec, viewer));
  PetscCallAbortWorld(PetscViewerDestroy(&viewer));

  // 3. Ottieni il vettore interno
  Vec internal_vec = result.getPetscVector();

  // 4. CORREZIONE: Assicurati che internal_vec sia assemblato prima di VecCopy
  // Anche se è vuoto o nuovo, PETSc deve sapere che la fase di inserimento è chiusa
  PetscCallAbortWorld(VecAssemblyBegin(internal_vec));
  PetscCallAbortWorld(VecAssemblyEnd(internal_vec));

  // 5. Copia i dati
  PetscCallAbortWorld(VecCopy(temp_vec, internal_vec));

  // 6. Pulizia
  PetscCallAbortWorld(VecDestroy(&temp_vec));
}



// Helper function to compare two sparse matrices with tolerance
inline bool compareSparseMatrices(
    const la::SparseMatrix& mat1,
    const la::SparseMatrix& mat2,
    double tolerance = 1e-12) {
  auto size1 = mat1.getSize();
  auto size2 = mat2.getSize();
  
  if (size1[0] != size2[0] || size1[1] != size2[1]) {
    std::cout << "Matrix sizes do not match: (" << size1[0] << "," << size1[1]
              << ") vs (" << size2[0] << "," << size2[1] << ")" << std::endl;
    return false;
  }
  
  // Create difference matrix: diff = mat1 - mat2
  Mat diff;
  PetscCallAbortWorld(MatDuplicate(mat1.getPetscMatrix(), MAT_COPY_VALUES, &diff));
  PetscCallAbortWorld(MatAXPY(diff, -1.0, mat2.getPetscMatrix(), DIFFERENT_NONZERO_PATTERN));
  
  // Compute norms for comparison
  PetscReal norm_diff, norm_ref;
  PetscCallAbortWorld(MatNorm(diff, NORM_FROBENIUS, &norm_diff));
  PetscCallAbortWorld(MatNorm(mat2.getPetscMatrix(), NORM_FROBENIUS, &norm_ref));
  
  bool result = norm_diff < tolerance * (norm_ref + 1.0);
  
  if (!result) {
    std::cout << "Matrix comparison failed: ||diff||=" << norm_diff
              << ", ||ref||=" << norm_ref
              << ", tolerance=" << tolerance << std::endl;
  }
  
  PetscCallAbortWorld(MatDestroy(&diff));
  return result;
}

// Compare vectors
inline bool compareVectors(
    const la::Vector& vec1,
    const la::Vector& vec2,
    double tolerance = 1e-12) {
  auto size1 = vec1.getSize();
  auto size2 = vec2.getSize();
  
  if (size1 != size2) {
    std::cout << "Vector sizes do not match: " << size1 << " vs " << size2 << std::endl;
    return false;
  }
  
  // Create difference vector: diff = vec1 - vec2
  Vec diff;
  PetscCallAbortWorld(VecDuplicate(vec1.getPetscVector(), &diff));
  PetscCallAbortWorld(VecCopy(vec1.getPetscVector(), diff));
  PetscCallAbortWorld(VecAXPY(diff, -1.0, vec2.getPetscVector()));
  
  // Compute norms for comparison
  PetscReal norm_diff, norm_ref;
  PetscCallAbortWorld(VecNorm(diff, NORM_2, &norm_diff));
  PetscCallAbortWorld(VecNorm(vec2.getPetscVector(), NORM_2, &norm_ref));
  
  bool result = norm_diff < tolerance * (norm_ref + 1.0);
  
  if (!result) {
    std::cout << "Vector comparison failed: ||diff||=" << norm_diff
              << ", ||ref||=" << norm_ref
              << ", tolerance=" << tolerance << std::endl;
  }
  
  PetscCallAbortWorld(VecDestroy(&diff));
  return result;
}


/* TEST(AssembleTest, Test2D_DG_Local) {
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  const int32_t order = 2;
  //
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";
  std::cout << "path" << path << std::endl;
  //
  const auto mesh =
      geometry::mesh2d::read<real_t, index_t>(path + "mesh/Mesh_P_20.vtk");
  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> gamma(10.0);
  fe::FeExpressionFunctionWrapper<Dim> force(
      [](const auto& pt) { return 10.0 * (pt[0] * pt[1]); });
  auto n = fe::normal(fe_space);
  auto stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto mass = u * v;
  auto wf_F = force * v;
  auto wf_IA = fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = gamma * u * fe::neigh(v);
  auto wf_F_bnd = force * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });

  dofs::DofHandler dof_handler(mesh);
  assemble::CellManager cell_manager(mesh, fe_space);

  assemble::WeakFormIntegratorSimplexify int_simplexify(
      mesh, cell_manager, std::tuple(&stiff, &mass, &wf_F),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));


  const auto mat_path = path + "/Mat_for_test_laplacian/";
//   const auto Aloc = io::readCSVToEigenMatrix(mat_path + "A_loc.txt");
//   const auto Mloc = io::readCSVToEigenMatrix(mat_path + "Mprj_loc.txt");
//   const auto rhsloc = io::readCSVToEigenMatrix(mat_path + "F_loc.txt");
//   const auto IAloc = io::readCSVToEigenMatrix(mat_path + "IA_loc_self.txt");
//   const auto SAloc = io::readCSVToEigenMatrix(mat_path + "SA_loc_self.txt");
//   const auto rhslocF = io::readCSVToEigenMatrix(mat_path + "F_loc_bnd.txt");

  const auto ndof_loc = (order + 1) * (order + 2) / 2;
  // recover the Matlab permutation
  const auto P = internal::computePermutationMatrix(order);

  std::cout << std::setprecision(17) << std::scientific;
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_simplexify.integrate(cell_id);
    //int_qfree.integrate(cell_id);
    // ////////////////////////////////////////////////////////////
    // Volume integrals
    // ////////////////////////////////////////////////////////////
    const auto& I = int_simplexify.getIntegrals();
    //const auto& Iqfree = int_qfree.getIntegrals();

    
    
    // Eigen::Map<const Eigen::MatrixXd> A(&I(0, 0, 0), ndof_loc, ndof_loc);
    // Eigen::Map<const Eigen::MatrixXd> Aref(
    //     &Aloc(0, cell_id * ndof_loc), ndof_loc, ndof_loc);
    // internal::compare(A, Aref, 1e-13);

    // Eigen::Map<const Eigen::MatrixXd> M(&I(0, 0, 1), ndof_loc, ndof_loc);
    // Eigen::Map<const Eigen::MatrixXd> Mqfree(
    //     &Iqfree(0, 0, 1), ndof_loc, ndof_loc);
    // Eigen::Map<const Eigen::MatrixXd> Mref(
    //     &Mloc(0, cell_id * ndof_loc), ndof_loc, ndof_loc);
    // EXPECT_NEAR((M - Mqfree).cwiseAbs().maxCoeff(), 0.0, 1e-15);
    // internal::compare(M, Mref, 1e-15);

    // const auto& rhs = int_simplexify.getRhsIntegrals();
    // const auto errrhs = (P.transpose() * rhs.col(0)) - rhsloc.col(cell_id);
    // EXPECT_NEAR(errrhs.cwiseAbs().maxCoeff(), 0.0, 3e-16);



    // ////////////////////////////////////////////////////////////
    // Face integrals
    // ////////////////////////////////////////////////////////////

    // const auto& IF = int_simplexify.getFaceIntegrals();
    // const auto& IFqfree = int_qfree.getFaceIntegrals();
    // Eigen::Map<const Eigen::MatrixXd> IA(&IF(0, 0, 0), ndof_loc, ndof_loc);
    // Eigen::Map<const Eigen::MatrixXd> IAqfree(
    //     &IFqfree(0, 0, 0), ndof_loc, ndof_loc);
    // Eigen::Map<const Eigen::MatrixXd> IAref(
    //     &IAloc(0, cell_id * ndof_loc), ndof_loc, ndof_loc);
    // EXPECT_NEAR((IA - IAqfree).cwiseAbs().maxCoeff(), 0.0, 1e-14);
    // internal::compare(IA, IAref, 1e-13);

    // Eigen::Map<const Eigen::MatrixXd> SA(&IF(0, 0, 1), ndof_loc, ndof_loc);
    // Eigen::Map<const Eigen::MatrixXd> SAqfree(
    //     &IFqfree(0, 0, 1), ndof_loc, ndof_loc);
    // Eigen::Map<const Eigen::MatrixXd> SAref(
    //     &SAloc(0, cell_id * ndof_loc), ndof_loc, ndof_loc);
    // EXPECT_NEAR((SA - SAqfree).cwiseAbs().maxCoeff(), 0.0, 1e-14);
    // internal::compare(SA, SAref, 1e-13);

    // const auto& rhsF = int_simplexify.getRhsFaceIntegrals();
    // const auto errrhsF = (P.transpose() * rhsF.col(0)) - rhslocF.col(cell_id);
    // EXPECT_NEAR(errrhsF.cwiseAbs().maxCoeff(), 0.0, 4e-14);



    // ////////////////////////////////////////////////////////////
    // Face integrals neighbor
    // ////////////////////////////////////////////////////////////

    const auto& IFn = int_simplexify.getFaceIntegralsNeigh();
    //const auto& IFn_qfree = int_qfree.getFaceIntegralsNeigh();
    const auto cell_id_str = std::to_string(cell_id);
    const auto IAnloc =
        io::readCSVToEigenMatrix(mat_path + "IAn_loc_" + cell_id_str + ".txt");
    const auto SAnloc =
        io::readCSVToEigenMatrix(mat_path + "SAn_loc_" + cell_id_str + ".txt");
    for (index_t ni = 0; ni < mesh.getDualMap()[cell_id].size(); ++ni) {
      Eigen::Map<const Eigen::MatrixXd> IAn(
          &IFn(0, 0, 2, ni), ndof_loc, ndof_loc);
      Eigen::Map<const Eigen::MatrixXd> IAnref(
          &IAnloc(0, ni * ndof_loc), ndof_loc, ndof_loc);
      internal::compare(IAn, IAnref, 1e-13);
      //
      Eigen::Map<const Eigen::MatrixXd> SAn(
          &IFn(0, 0, 3, ni), ndof_loc, ndof_loc);
      Eigen::Map<const Eigen::MatrixXd> SAnref(
          &SAnloc(0, ni * ndof_loc), ndof_loc, ndof_loc);
      internal::compare(SAn, SAnref, 1e-13);
    }
  }
} */

TEST(AssembleTest, Test2D_DG_Global) {
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  //
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";
  std::cout << "path" << path << std::endl;
  const auto mesh =
      geometry::mesh2d::read<real_t, index_t>(path + "mesh/Mesh_P_20.vtk");

  const index_t order = 2;
  //const auto P = internal::computePermutationMatrix(order);

  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<Dim>(order, 10.0);

  fe::FeExpressionCellConstant<Dim> bc([](const auto& fe_values, const auto&) {
    return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
  });
  fe::FeExpressionFunctionWrapper<Dim> force(
      [](const auto& pt) {
        return 8.0 * M_PI * M_PI * std::sin(2 * M_PI * pt[0]) *
               std::sin(2 * M_PI * pt[1]);
      },
      order + 2);

  fe::FeExpressionFunctionWrapper<Dim> u_exact_expr(
      [](const auto& pt) {
        return std::sin(2 * M_PI * pt[0]) * std::sin(2 * M_PI * pt[1]);
      },
      order);

  auto n = fe::normal(fe_space);
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_mass = u * v;
  auto wf_F = force * v;
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  auto wf_F_bnd = u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  assemble::CellManager cell_manager(mesh, fe_space);

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));



  la::SparseMatrix A(dof_handler), IA(dof_handler), SA(dof_handler),
   IAn(dof_handler), SAn(dof_handler),Mprj(dof_handler);

  la::Vector rhs(dof_handler);
  const Eigen::Index ndof = fe_space.getBasis().size();

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    // Integrate all weak-form terms on the current cell.
    int_smplx.integrate(cell_id);

    // Map local DOFs (cell-based DG) to global indices.
    const auto ii = dof_handler.getCellToDof()[cell_id].data();

    A.insertValues(int_smplx.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    Mprj.insertValues(int_smplx.getIntegral(&wf_mass).data(), ii, ii, ndof);

    IA.insertValues(int_smplx.getIntegral(&wf_IA).data(), ii, ii, ndof);

    SA.insertValues(
        int_smplx.getIntegral(&wf_SA).data(), ii, ii, ndof);

    rhs.insertValues(int_smplx.getIntegral(&wf_F).data(), ii, ndof);

    // Reference solution and constant projection RHSs
    //  (for error computation and non trivial kernel purposes)

    // Boundary contribution
    rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet).data(), ii, ndof);


    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      // Assemble neighbor coupling blocks across each face.
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      IAn.insertValues(int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof);
      SAn.insertValues(int_smplx.getIntegral(&wf_SAn, ni).data(), iin, ii, ndof);
    }
  }

  // Compress all matrices after assembly
    A.compress();
    rhs.compress();
    Mprj.compress();
    IA.compress();
    SA.compress();
    IAn.compress();
    SAn.compress();
    rhs.compress();

    // SA.print();
    // SAn.print();


    la::SparseMatrix A_ref(dof_handler);
    la::SparseMatrix M_ref(dof_handler);
    la::SparseMatrix IA_ref(dof_handler);
    la::SparseMatrix SA_ref(dof_handler);
    la::SparseMatrix IAn_ref(dof_handler);
    la::SparseMatrix SAn_ref(dof_handler);

    la::Vector rhs_ref(dof_handler);

    const std::string path_ref = "/workspaces/vulpes/test/data/laplacian/matrices2d/";

    loadMatrixFromFile(A_ref,  path_ref + "A_glob.dat");
    loadMatrixFromFile(M_ref,  path_ref + "M_glob.dat");
    loadMatrixFromFile(IA_ref, path_ref + "IA_glob.dat");
    loadMatrixFromFile(SA_ref, path_ref + "SA_glob.dat");
    loadMatrixFromFile(IAn_ref, path_ref + "IAn_glob.dat");
    loadMatrixFromFile(SAn_ref, path_ref + "SAn_glob.dat");

    loadVectorFromFile(rhs_ref, path_ref + "rhs_glob.dat");


    EXPECT_TRUE(compareSparseMatrices(A, A_ref));
    EXPECT_TRUE(compareSparseMatrices(Mprj, M_ref));
    EXPECT_TRUE(compareSparseMatrices(IA, IA_ref));
    EXPECT_TRUE(compareSparseMatrices(SA, SA_ref));
    EXPECT_TRUE(compareSparseMatrices(IAn,  IAn_ref));
    EXPECT_TRUE(compareSparseMatrices(SAn,  SAn_ref));

    EXPECT_TRUE(compareVectors(rhs, rhs_ref));
}

TEST(AssembleTest, Test3D_DG_Global) {
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 3;
  //
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";
  std::cout << "path" << path << std::endl;
  const auto mesh = geometry::mesh3d::readVTU<real_t, index_t>(
      path + "mesh/mesh_tet_48.vtu");

  const index_t order = 1;

  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<Dim>(order, 10.0);
  fe::FeExpressionCellConstantNeedNeigh<Dim> bc(
      [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
      });
  fe::FeExpressionFunctionWrapper<Dim> force(
      [](const auto& pt) {
        return 12.0 * M_PI * M_PI * std::sin(2 * M_PI * pt[0]) *
               std::sin(2 * M_PI * pt[1]) * std::sin(2 * M_PI * pt[2]);
      },
      order + 2);
  fe::FeExpressionFunctionWrapper<Dim> u_exact_expr(
      [](const auto& pt) {
        return std::sin(2 * M_PI * pt[0]) * std::sin(2 * M_PI * pt[1]) *
               std::sin(2 * M_PI * pt[2]);
      },
      order);
  auto n = fe::normal(fe_space);
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_mass = u * v;
  auto wf_F = force * v;
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  auto wf_F_bnd = u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });

  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));


la::SparseMatrix A(dof_handler), IA(dof_handler), SA(dof_handler),
   IAn(dof_handler), SAn(dof_handler),Mprj(dof_handler);

  la::Vector rhs(dof_handler);
  const Eigen::Index ndof = fe_space.getBasis().size();

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    // Integrate all weak-form terms on the current cell.
    int_smplx.integrate(cell_id);

    // Map local DOFs (cell-based DG) to global indices.
    const auto ii = dof_handler.getCellToDof()[cell_id].data();

    A.insertValues(int_smplx.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    Mprj.insertValues(int_smplx.getIntegral(&wf_mass).data(), ii, ii, ndof);

    IA.insertValues(int_smplx.getIntegral(&wf_IA).data(), ii, ii, ndof);

    SA.insertValues(
        int_smplx.getIntegral(&wf_SA).data(), ii, ii, ndof);

    rhs.insertValues(int_smplx.getIntegral(&wf_F).data(), ii, ndof);

    rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet).data(), ii, ndof);


    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      // Assemble neighbor coupling blocks across each face.
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      IAn.insertValues(int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof);
      SAn.insertValues(int_smplx.getIntegral(&wf_SAn, ni).data(), iin, ii, ndof);
    }
  }

  // Compress all matrices after assembly
    A.compress();
    rhs.compress();
    Mprj.compress();
    IA.compress();
    SA.compress();
    IAn.compress();
    SAn.compress();
    rhs.compress();



    la::SparseMatrix A_ref(dof_handler);
    la::SparseMatrix M_ref(dof_handler);
    la::SparseMatrix IA_ref(dof_handler);
    la::SparseMatrix SA_ref(dof_handler);
    la::SparseMatrix IAn_ref(dof_handler);
    la::SparseMatrix SAn_ref(dof_handler);

    la::Vector rhs_ref(dof_handler);

    const std::string path_ref = "/workspaces/vulpes/test/data/laplacian/matrices3d/";

    loadMatrixFromFile(A_ref,  path_ref + "A_glob.dat");
    loadMatrixFromFile(M_ref,  path_ref + "M_glob.dat");
    loadMatrixFromFile(IA_ref, path_ref + "IA_glob.dat");
    loadMatrixFromFile(SA_ref, path_ref + "SA_glob.dat");
    loadMatrixFromFile(IAn_ref, path_ref + "IAn_glob.dat");
    loadMatrixFromFile(SAn_ref, path_ref + "SAn_glob.dat");

    loadVectorFromFile(rhs_ref, path_ref + "rhs_glob.dat");


    EXPECT_TRUE(compareSparseMatrices(A, A_ref));
    EXPECT_TRUE(compareSparseMatrices(Mprj, M_ref));
    EXPECT_TRUE(compareSparseMatrices(IA, IA_ref));
    EXPECT_TRUE(compareSparseMatrices(SA, SA_ref));
    EXPECT_TRUE(compareSparseMatrices(IAn,  IAn_ref));
    EXPECT_TRUE(compareSparseMatrices(SAn,  SAn_ref));

    EXPECT_TRUE(compareVectors(rhs, rhs_ref));
}

}  // namespace vulpes


int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}