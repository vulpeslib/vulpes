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

// Author: Pedro Peixoto <ppeixoto@usp.br>

// Test for the general-purpose ghost-dof exchange mechanism:
// DofHandler::getGhostDofs()/ghostDofLocalIndex()/nOwnedDofs()/
// localGhostedIndex(), and la::Vector::createGhosted()/updateGhosts()/
// toLocalGhostedEigenVector().
//
// This is a general
// library feature (any MPI-parallel DG assembly that needs a genuine
// two-sided face read -- not just the antisymmetric own/neighbour insert
// pattern most weak forms already use safely -- needs this), so it is
// tested standalone against DofHandler + la::Vector directly.
//
// The check is deliberately simple and decisive: fill every rank's *owned*
// dof with a value that encodes its own global id (so any rank can verify
// any dof's expected value without communication), call updateGhosts(),
// and assert every ghost dof's value in the local-form view exactly
// matches what its true owner set.

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}

namespace vulpes {
namespace internal {

// Encodes a global dof id as a double with no round-off ambiguity for the
// dof counts this test uses (well under 2^53).
double dofMarker(PetscInt global_dof_id) {
  return static_cast<double>(global_dof_id);
}

template <typename FeSpaceType>
void runGhostVectorTest(
    const std::string& test_info, const FeSpaceType& fe_space) {
  using Mesh2D = geometry::Mesh2D<double, PetscInt>;
  geometry::ParallelMesh<Mesh2D> parallel_mesh([]() {
    return geometry::mesh2d::rectangle<double, PetscInt>(
        {0., 0.}, {2., 3.}, {10, 15}, /*simplex=*/true);
  });

  dofs::DofHandler<decltype(parallel_mesh)> dof_handler(parallel_mesh);
  dof_handler.distributeDofs(fe_space);
  dof_handler.finalize();

  auto vec = la::Vector::createGhosted(dof_handler);

  // Fill every dof this rank owns with a value encoding its own global id.
  const auto range = vec.getOwnershipRange();
  for (PetscInt g = range[0]; g < range[1]; ++g) {
    vec.setValue(g, dofMarker(g), INSERT_VALUES);
  }
  vec.compress();

  vec.updateGhosts();
  const auto local_form = vec.toLocalGhostedEigenVector();

  // Sanity check on the test setup itself: with >1 rank on a mesh this
  // size, ghost cells -- and therefore ghost dofs -- must actually exist,
  // or the rest of this test would pass vacuously. (A too-small mesh can
  // partition with zero edge cuts, silently testing nothing.) Deliberately
  // placed *after* every collective call above (createGhosted(), compress(),
  // updateGhosts()): gtest's ASSERT_* only returns from this function on the
  // rank where it fires, it does not abort the process, so gating a
  // collective call behind it would risk one rank returning early while its
  // siblings enter that same collective -- an MPI hang instead of a clean
  // test failure.
  if (mpi::size() > 1) {
    ASSERT_GT(dof_handler.getGhostDofs().size(), 0u)
        << "no ghost dofs found -- test setup produced a degenerate "
           "partition with no shared faces: "
        << test_info;
  }

  // Every owned dof must read back exactly what was written.
  const auto n_owned = dof_handler.nOwnedDofs();
  ASSERT_EQ(n_owned, range[1] - range[0]) << test_info;
  for (PetscInt g = range[0]; g < range[1]; ++g) {
    const auto local_idx = dof_handler.localGhostedIndex(g);
    ASSERT_GE(local_idx, 0) << test_info;
    ASSERT_LT(local_idx, n_owned) << test_info;
    EXPECT_DOUBLE_EQ(local_form[local_idx], dofMarker(g))
        << "owned dof " << g << " misread after updateGhosts(): " << test_info;
  }

  // Every ghost dof must read back exactly the value its true owner set --
  // not just "a" value, the *right* one, verified against the same
  // dofMarker() every rank uses independently.
  const auto& ghost_dofs = dof_handler.getGhostDofs();
  for (std::size_t i = 0; i < ghost_dofs.size(); ++i) {
    const auto g = ghost_dofs[i];
    // A ghost dof must not also be locally owned (buildGhostDofs()
    // excludes this case) -- check the invariant, not just the value.
    ASSERT_FALSE(g >= range[0] && g < range[1])
        << "ghost dof " << g << " is also locally owned: " << test_info;
    const auto local_idx = dof_handler.localGhostedIndex(g);
    // localGhostedIndex() adds the nOwnedDofs() offset that
    // ghostDofLocalIndex() (i's raw position within getGhostDofs()) does
    // not -- they are intentionally different by that offset, not equal.
    ASSERT_EQ(local_idx, n_owned + dof_handler.ghostDofLocalIndex(g))
        << test_info;
    ASSERT_EQ(dof_handler.ghostDofLocalIndex(g), static_cast<PetscInt>(i))
        << "ghost dof " << g
        << " should be at its getGhostDofs() position: " << test_info;
    ASSERT_GE(local_idx, n_owned) << test_info;
    ASSERT_LT(local_idx, n_owned + static_cast<PetscInt>(ghost_dofs.size()))
        << test_info;
    EXPECT_DOUBLE_EQ(local_form[local_idx], dofMarker(g))
        << "ghost dof " << g << " did not match its owner's value after "
        << "updateGhosts(): " << test_info;
  }
}

// Every rank adds 1 to each of its ghost entries; the owner then holds its
// own value plus one per rank that ghosts it, and updateGhosts brings the
// sums back to the ghosts. The ghost lists of all ranks give the counts.
template <typename FeSpaceType>
void runGhostAccumulateTest(const FeSpaceType& fe_space) {
  using Mesh2D = geometry::Mesh2D<double, PetscInt>;
  geometry::ParallelMesh<Mesh2D> parallel_mesh([]() {
    return geometry::mesh2d::rectangle<double, PetscInt>(
        {0., 0.}, {2., 3.}, {10, 15}, /*simplex=*/true);
  });
  dofs::DofHandler<decltype(parallel_mesh)> dof_handler(parallel_mesh);
  dof_handler.distributeDofs(fe_space);
  dof_handler.finalize();

  const auto& ghost_dofs = dof_handler.getGhostDofs();
  std::vector<int> sizes(mpi::size());
  int n_local = static_cast<int>(ghost_dofs.size());
  MPI_Allgather(&n_local, 1, MPI_INT, sizes.data(), 1, MPI_INT, MPI_COMM_WORLD);
  std::vector<int> offsets(mpi::size() + 1, 0);
  for (int r = 0; r < mpi::size(); ++r) {
    offsets[r + 1] = offsets[r] + sizes[r];
  }
  std::vector<PetscInt> all_ghosts(offsets.back());
  MPI_Allgatherv(
      ghost_dofs.data(), n_local, MPIU_INT, all_ghosts.data(), sizes.data(),
      offsets.data(), MPIU_INT, MPI_COMM_WORLD);
  const auto n_ghosting = [&all_ghosts](PetscInt g) {
    return static_cast<double>(
        std::count(all_ghosts.begin(), all_ghosts.end(), g));
  };

  auto vec = la::Vector::createGhosted(dof_handler);
  const auto range = vec.getOwnershipRange();
  for (PetscInt g = range[0]; g < range[1]; ++g) {
    vec.setValue(g, dofMarker(g), INSERT_VALUES);
  }
  vec.compress();

  const auto n_owned = dof_handler.nOwnedDofs();
  const auto state_before = vec.state();
  {
    auto view = vec.getLocalGhostedView();
    EXPECT_EQ(view.size(), n_owned + static_cast<PetscInt>(ghost_dofs.size()));
    view.tail(ghost_dofs.size()).setOnes();
    vec.restoreLocalGhostedView();
  }
  EXPECT_NE(vec.state(), state_before);

  vec.accumulateGhostsBegin();
  vec.accumulateGhostsEnd();
  vec.updateGhostsBegin();
  vec.updateGhostsEnd();
  const auto local_form = vec.toLocalGhostedEigenVector();
  for (PetscInt g = range[0]; g < range[1]; ++g) {
    EXPECT_EQ(
        local_form[dof_handler.localGhostedIndex(g)],
        dofMarker(g) + n_ghosting(g))
        << "owned dof " << g;
  }
  for (const auto g : ghost_dofs) {
    EXPECT_EQ(
        local_form[dof_handler.localGhostedIndex(g)],
        dofMarker(g) + n_ghosting(g))
        << "ghost dof " << g;
  }
  if (mpi::size() > 1) {
    EXPECT_GT(ghost_dofs.size(), 0u);
  }
}

}  // namespace internal

TEST(GhostVector, AccumulateAndUpdateGhosts) {
  internal::runGhostAccumulateTest(fe::FeSpaceModalLegendreDQ<2>(2));
}

TEST(GhostVector, ModalDG_P1) {
  internal::runGhostVectorTest("ModDQ-1", fe::FeSpaceModalLegendreDQ<2>(1));
}

TEST(GhostVector, ModalDG_P3) {
  internal::runGhostVectorTest("ModDQ-3", fe::FeSpaceModalLegendreDQ<2>(3));
}

}  // namespace vulpes
