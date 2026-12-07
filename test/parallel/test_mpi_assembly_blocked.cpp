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

// Author: Francesco Rosnati <francesco.rosnati@polimi.it>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>

#include <Eigen/Dense>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}

namespace vulpes {

namespace {

// Unit square split into four squares of side 1/2. Cell IDs run first in y:
// 0=bottom-left, 1=top-left, 2=bottom-right, 3=top-right. The P1 basis is
// (1, sqrt(3)*xi, sqrt(3)*eta)/2. This is the exact integral of the neighbor
// test basis times the current trial basis on their shared face.
Eigen::Matrix3d analyticalFace(int cell, int neighbor) {
  const int dx = neighbor / 2 - cell / 2;
  const int dy = neighbor % 2 - cell % 2;
  const int normal = dx ? 1 : 2;
  const int tangent = dx ? 2 : 1;
  const double q = (dx ? dx : dy) * std::sqrt(3.0) / 8.0;
  Eigen::Matrix3d face = Eigen::Matrix3d::Zero();
  face(0, 0) = face(tangent, tangent) = 1.0 / 8.0;
  face(0, normal) = q;
  face(normal, 0) = -q;
  face(normal, normal) = -3.0 / 8.0;
  return face;
}

// Canonical vector index: 6*cell + 2*basis + component. No PETSc or numerical
// integration is used to construct either reference matrix.
Eigen::MatrixXd analyticalBlockedMatrix(bool replacement) {
  Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(24, 24);
  for (int cell = 0; cell < 4; ++cell) {
    if (!replacement) {
      for (int i = 0; i < 6; ++i) {
        expected(6 * cell + i, 6 * cell + i) = 1.0 / 16.0;
      }
    }
    for (int neighbor = 0; neighbor < 4; ++neighbor) {
      if (std::abs(neighbor / 2 - cell / 2) +
              std::abs(neighbor % 2 - cell % 2) !=
          1) {
        continue;
      }
      const auto face = analyticalFace(cell, neighbor);
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          // Component (0,1) is deliberately nonsymmetric. An actual row-major
          // buffer adds another 1/8 of the same face matrix in the ADD case.
          expected(6 * neighbor + 2 * i, 6 * cell + 2 * j + 1) +=
              (replacement ? 1.0 : 1.125) * face(i, j);
          if (!replacement) {
            // Reinterpret the column-major buffer as row-major: the entire
            // local matrix is transposed, including its component blocks.
            expected(6 * neighbor + 2 * j + 1, 6 * cell + 2 * i) +=
                0.375 * face(i, j);
            // Also exercise the usual transpose with swapped destination cells.
            expected(6 * cell + 2 * j + 1, 6 * neighbor + 2 * i) +=
                0.5 * face(i, j);
          }
        }
      }
    }
  }
  return expected;
}

TEST(MpiAssembleTest, AnalyticalTwoComponentDG_BlockedInsertion) {
  ASSERT_GE(mpi::size(), 1);
  ASSERT_LE(mpi::size(), 2);
  using Mesh = geometry::Mesh2D<double, PetscInt>;
  geometry::ParallelMesh<Mesh> mesh([] {
    return geometry::mesh2d::rectangle<double, PetscInt>(
        {0.0, 0.0}, {1.0, 1.0}, {2, 2}, false);
  });
  fe::FeSpaceModalLegendreDQ<2> space(1);
  fe::TrialFunction<decltype(space), 0, 2> u(space);
  fe::TestFunction<decltype(space), 0, 2> v(space);
  fe::FeExpressionFunctionWrapper<2> one([](const auto&) { return 1.0; }, 0);
  auto mass = fe::inner(u, v);
  auto face = fe::inner_block<0, 1>(one, u, fe::neigh(v));

  dofs::DofHandler dofs(mesh);
  dofs.distributeDofs(space);
  dofs.renumberMpiSubdomainWise();
  dofs.finalize();
  assemble::CellManager cells(mesh, space);
  assemble::WeakFormIntegratorSimplexify integrator(
      mesh, cells, std::tuple(&mass), std::tuple(&face));
  const PetscInt local_size =
      2 * (dofs.dofOffset()[mpi::rank() + 1] - dofs.dofOffset()[mpi::rank()]);
  la::SparseMatrix plain(local_size, 24);
  la::SparseMatrix block1(local_size, 24, la::SparseMatrix::Block);
  la::SparseMatrix block2(dofs, la::SparseMatrix::Block, 2);
  la::SparseMatrix replacement(dofs, la::SparseMatrix::Block, 2);

  std::array<int, 24> canonical{}, assigned{};
  // Remote multi-index inserts: ADD column-major / transpose / true row-major,
  // and INSERT column-major / true row-major, respectively.
  std::array<int, 5> remote_counts{};
  using RowMajorMatrix = Eigen::Matrix<
      PetscScalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

  for (PetscInt cell = 0; cell < mesh.nOwnedCells(); ++cell) {
    const auto ii = dofs.getCellToDof()[cell];
    const int original = mesh.localToGlobal(2)[cell];
    ASSERT_EQ(ii.size(), 3);
    for (int j = 0; j < 6; ++j) {
      const PetscInt idx = 2 * ii[j / 2] + j % 2;
      canonical[idx] = 6 * original + j;
      assigned[idx] = 1;
    }
    const auto scalar_indices = [](const auto& indices) {
      std::array<PetscInt, 6> expanded{};
      for (int j = 0; j < 6; ++j) {
        expanded[j] = 2 * indices[j / 2] + j % 2;
      }
      return expanded;
    };
    const auto insert = [&](const Eigen::MatrixXd& values, auto rows, auto cols,
                            la::DataLayout layout, bool diagonal = false) {
      const auto rr = scalar_indices(rows), cc = scalar_indices(cols);
      plain.insertValues(values.data(), rr.data(), cc.data(), 6, layout);
      block1.insertValuesBlocked(
          values.data(), rr.data(), cc.data(), 6, layout);
      if (diagonal) {
        block2.insertValuesBlocked(values, rows, layout);
      } else {
        block2.insertValuesBlocked(values, rows, cols, layout);
      }
    };

    integrator.integrate(cell);
    insert(integrator.getIntegral(&mass), ii, ii, la::ColumnMajor, true);
    for (PetscInt ni = 0;
         ni < static_cast<PetscInt>(mesh.getDualMap()[cell].size()); ++ni) {
      const auto neighbor = mesh.getDualMap()[cell][ni];
      const auto jj = dofs.getCellToDof()[neighbor];
      ASSERT_EQ(jj.size(), 3);
      const Eigen::MatrixXd F = integrator.getIntegral(&face, ni);
      insert(F, jj, ii, la::ColumnMajor);
      insert(0.375 * F, jj, ii, la::RowMajor);
      insert(0.5 * F, ii, jj, la::RowMajor);

      const RowMajorMatrix row_major = 0.125 * F;
      const auto rr = scalar_indices(jj), cc = scalar_indices(ii);
      plain.insertValues(
          row_major.data(), rr.data(), cc.data(), 6, la::RowMajor);
      block1.insertValuesBlocked(
          row_major.data(), rr.data(), cc.data(), 6, la::RowMajor);
      block2.insertValuesBlocked(
          row_major.data(), jj.data(), ii.data(), 3, la::RowMajor);

      // Each directed neighbor-cell block has a unique writer; separate the
      // INSERT matrix to avoid mixing INSERT_VALUES and ADD_VALUES or races.
      const bool column_major = original < mesh.localToGlobal(2)[neighbor];
      if (column_major) {
        replacement.insertValuesBlocked(
            F, jj, ii, la::ColumnMajor, INSERT_VALUES);
      } else {
        const RowMajorMatrix row_major_replace = F;
        replacement.insertValuesBlocked(
            row_major_replace.data(), jj.data(), ii.data(), 3, la::RowMajor,
            INSERT_VALUES);
      }
      const bool remote =
          jj[0] < static_cast<PetscInt>(dofs.dofOffset()[mpi::rank()]) ||
          jj[0] >= static_cast<PetscInt>(dofs.dofOffset()[mpi::rank() + 1]);
      if (remote) {
        ++remote_counts[0];
        ++remote_counts[1];
        ++remote_counts[2];
        ++remote_counts[column_major ? 3 : 4];
      }
    }
  }
  MPI_Allreduce(
      MPI_IN_PLACE, canonical.data(), 24, MPI_INT, MPI_SUM, PETSC_COMM_WORLD);
  MPI_Allreduce(
      MPI_IN_PLACE, assigned.data(), 24, MPI_INT, MPI_SUM, PETSC_COMM_WORLD);
  MPI_Allreduce(
      MPI_IN_PLACE, remote_counts.data(), 5, MPI_INT, MPI_SUM,
      PETSC_COMM_WORLD);
  auto ordered = canonical;
  std::sort(ordered.begin(), ordered.end());
  for (int i = 0; i < 24; ++i) {
    ASSERT_EQ(assigned[i], 1);
    ASSERT_EQ(ordered[i], i);
  }
  if (mpi::size() == 2) {
    for (std::size_t i = 0; i < remote_counts.size(); ++i) {
      EXPECT_GT(remote_counts[i], 0) << "Missing remote insertion case " << i;
    }
  }
  const auto expected_add = analyticalBlockedMatrix(false);
  const auto expected_insert = analyticalBlockedMatrix(true);
  for (auto* matrix : {&plain, &block1, &block2, &replacement}) {
    SCOPED_TRACE(
        matrix == &plain    ? "Plain ADD"
        : matrix == &block1 ? "Block(1) ADD"
        : matrix == &block2 ? "Block(2) ADD"
                            : "Block(2) INSERT");
    matrix->compress();
    const auto actual = matrix->toEigenDense();
    const auto& expected =
        matrix == &replacement ? expected_insert : expected_add;
    PetscInt first, end;
    PetscCallAbortWorld(
        MatGetOwnershipRange(matrix->getPetscMatrix(), &first, &end));
    for (PetscInt row = first; row < end; ++row) {
      for (PetscInt col = 0; col < 24; ++col) {
        EXPECT_NEAR(
            actual(row, col), expected(canonical[row], canonical[col]), 1e-12)
            << "native row/column " << row << "/" << col;
      }
    }
  }
}

}  // namespace

}  // namespace vulpes
