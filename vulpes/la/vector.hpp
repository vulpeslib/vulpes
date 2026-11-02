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

// Author: Francesco Daniele <francesco.daniele@polimi.it>
// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_LA_VECTOR_HPP_
#define VULPES_LA_VECTOR_HPP_

#include <petscsys.h>
#include <petscvec.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/la/petsc_utils.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace la {

/**
 * @class Vector
 * @brief A wrapper around PETSc Vec for distributed vectors.
 */
class Vector {
  static_assert(std::is_same_v<double, PetscScalar>);

 public:
  /// @brief Construct a Vector from a DofHandler
  template <typename DofHandler>
  explicit Vector(const DofHandler& dof_handler, PetscInt block_size = 1) {
    static_assert(std::is_same_v<typename DofHandler::index_t, PetscInt>);
    init(dof_handler, block_size);
  }

  /// @brief Construct a Vector given local and global sizes
  explicit Vector(const std::pair<PetscInt, PetscInt>& sizes) {
    createVector();                             // Create the PETSc vector
    setVectorSizes(sizes.first, sizes.second);  // Set local and global sizes
    setupVector();                              // Finalize setup
  }

  /// @brief Tag selecting the ghost-aware constructor overload (see
  /// createGhosted()).
  struct GhostTag {};

  /// @brief Construct a ghost-aware Vector from a DofHandler: the local
  /// form additionally carries a padding segment for this rank's ghost
  /// dofs (DofHandler::getGhostDofs()), refreshed on demand by
  /// updateGhosts() and readable via toLocalGhostedEigenVector(). Prefer the
  /// createGhosted() factory over calling this directly.
  ///
  /// @note Unlike the plain DofHandler constructor above, this does not
  /// take a block_size -- only unblocked (block_size == 1) ghost vectors
  /// are supported for now.
  template <typename DofHandler>
  Vector(GhostTag, const DofHandler& dof_handler) {
    initGhosted(dof_handler);
  }

  /// @brief Construct a ghost-aware Vector from a DofHandler. See the
  /// GhostTag constructor above for what this enables.
  template <typename DofHandler>
  static Vector createGhosted(const DofHandler& dof_handler) {
    return Vector(GhostTag{}, dof_handler);
  }

  Vector& operator=(const Vector& other) = delete;

  /// @brief Copy constructor
  Vector(const Vector& other);

  /// @brief Initialize the vector based on a DofHandler
  template <typename DofHandler>
  void init(const DofHandler& dof_handler, PetscInt block_size) {
    createVector();
    if (block_size > 1) {
      PetscCallAbortWorld(VecSetBlockSize(m_petsc_vector, block_size));
    }
    const PetscInt n_glob = dof_handler.ndofsGlobal();
    PetscInt dof_begin = 0;
    PetscInt dof_end = n_glob;
    if constexpr (DofHandler::parallel) {
      dof_begin = dof_handler.dofOffset()[mpi::rank()];
      dof_end = dof_handler.dofOffset()[mpi::rank() + 1];
    }
    const PetscInt n_loc = dof_end - dof_begin;
    setVectorSizes(n_loc * block_size, n_glob * block_size);
    setupVector();
  }

  /// @brief Initialize a ghost-aware vector from a DofHandler (see the
  /// GhostTag constructor).
  template <typename DofHandler>
  void initGhosted(const DofHandler& dof_handler) {
    static_assert(std::is_same_v<typename DofHandler::index_t, PetscInt>);
    const auto& ghost_dofs = dof_handler.getGhostDofs();
    const PetscInt n_glob = dof_handler.ndofsGlobal();
    const PetscInt n_owned = dof_handler.nOwnedDofs();
    const PetscInt n_ghost = static_cast<PetscInt>(ghost_dofs.size());
    PetscCallAbortWorld(VecCreateGhost(
        PETSC_COMM_WORLD, n_owned, n_glob, n_ghost, ghost_dofs.data(),
        &m_petsc_vector));
    m_is_ghosted = true;
  }

  /// @brief Copy the contents of another vector
  void copy(const Vector& other);

  /// @brief Compress the vector (do intracommunication)
  void compress();
  /// @brief Print the vector to standard output
  void print() const;
  /// @brief Save the vector to a file
  void save(
      const std::string& filename,
      const std::string& vecname = "",
      PetscViewerFormat format = PETSC_VIEWER_ASCII_MATLAB) const;
  /// @brief Save the vector to a binary file
  void saveBinary(
      const std::string& filename, const std::string& vecname = "") const;

  /**
   * @brief Insert values into the vector at specified indices
   * @param values Pointer to the array of values to insert
   * @param indices Pointer to the array of indices where values should be
   * inserted
   * @param n_values Number of values to insert
   * @param mode Insertion mode (ADD_VALUES or INSERT_VALUES)
   */
  void insertValues(
      const PetscScalar* values,
      const PetscInt* indices,
      PetscInt n_values,
      InsertMode mode = ADD_VALUES);

  /**
   * @brief Insert blocked values into the vector at specified indices
   * @param values Pointer to the array of blocked values to insert (of size
   * block_size * n_values)
   * @param indices Pointer to the array of indices where blocked values should
   * be inserted
   * @param n_values Number of blocked values to insert
   * @param mode Insertion mode (ADD_VALUES or INSERT_VALUES)
   */
  void insertValuesBlocked(
      const PetscScalar* values,
      const PetscInt* indices,
      PetscInt n_values,
      InsertMode mode = ADD_VALUES);

  /**
   * @brief Insert values from an Eigen matrix into the vector at specified
   * indices
   * @param loc_vec Eigen reference to the local vector values
   * @param idxs Indices where the values should be inserted
   * @param mode Insertion mode (ADD_VALUES or INSERT_VALUES)
   */
  void insertValues(
      const Eigen::Ref<const Eigen::MatrixXd>& loc_vec,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs,
      InsertMode mode = ADD_VALUES);

  /**
   * @brief Insert blocked values from an Eigen matrix into the vector at
   * specified indices
   * @param loc_vec Eigen reference to the local blocked vector values (should
   * be of size block_size times the size of idxs)
   * @param idxs Indices where the blocked values should be inserted
   * @param mode Insertion mode (ADD_VALUES or INSERT_VALUES)
   */
  void insertValuesBlocked(
      const Eigen::Ref<const Eigen::MatrixXd>& loc_vec,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs,
      InsertMode mode = ADD_VALUES);

  /// @brief Set a single value in the vector
  void setValue(
      PetscInt idx, PetscScalar value, InsertMode mode = INSERT_VALUES);
  /// @brief Get a single value from the vector
  PetscScalar getValue(PetscInt idx) const;

  /// @brief Get all local values of the vector
  void getLocalValues(std::vector<PetscScalar>& values) const;
  /// @brief Get the ownership range of the vector
  std::array<PetscInt, 2> getOwnershipRange() const;
  /// @brief Get the block size of the vector
  PetscInt getBlockSize() const;
  /// @brief Convert the locally-owned vector entries to an Eigen map (same as
  /// toLocalEigenMap())
  Eigen::Map<const Eigen::VectorXd> toEigenMap() const;
  /// @brief Convert the locally-owned vector entries to an Eigen map
  Eigen::Map<const Eigen::VectorXd> toLocalEigenMap() const;

  /// @brief Refresh the ghost padding of a ghost-aware Vector (see
  /// createGhosted()) from each ghost dof's owning rank. Collective; call
  /// after writing new values, before reading any ghost value via
  /// toLocalGhostedEigenVector(). Only valid on a Vector built via
  /// createGhosted().
  void updateGhosts();
  /// @brief updateGhosts() split in two, so that the exchanges of several
  /// vectors overlap: begin all of them, then end all of them.
  void updateGhostsBegin();
  void updateGhostsEnd();
  /// @brief Add the ghost entries of the local form (see
  /// getLocalGhostedView()) into the entries of their owning ranks, the
  /// reverse of updateGhosts(). Collective; split as updateGhostsBegin/End.
  /// The ghost entries keep their values: zero them before the next sum.
  void accumulateGhostsBegin();
  void accumulateGhostsEnd();
  /// @brief Writable view of the local form of a ghost-aware Vector (owned
  /// dofs, then ghost dofs, indexed by DofHandler::localGhostedIndex()).
  /// Valid until restoreLocalGhostedView(), which must be called before any
  /// other use of the Vector.
  Eigen::Map<Eigen::VectorXd> getLocalGhostedView();
  void restoreLocalGhostedView();

  /// @brief Local-form snapshot of a ghost-aware Vector (see
  /// createGhosted()): this rank's owned dofs first ([0, n_owned)), then
  /// its ghost dofs in DofHandler::getGhostDofs() order
  /// ([n_owned, n_owned + n_ghost)). Use
  /// DofHandler::localGhostedIndex(global_dof_id) to index into it rather
  /// than hand-rolling ownership-range arithmetic against a global dof id
  /// -- doing that by hand for a *ghost* dof is exactly the bug this class
  /// exists to remove (a global dof id belonging to another rank is not a
  /// valid index into toEigenMap()/toLocalEigenMap()). The ghost segment is
  /// only current immediately after updateGhosts(); nothing invalidates it
  /// automatically on a subsequent write. Only valid on a Vector built via
  /// createGhosted().
  ///
  /// @note Unlike toEigenMap()/toLocalEigenMap(), this returns an owned
  /// copy, not a zero-copy view: VecGhostGetLocalForm() hands out a
  /// separate PETSc object that must be properly restored, so a view tied
  /// to it can't be handed back the same way. See vector.cpp.
  Eigen::VectorXd toLocalGhostedEigenVector() const;
  /// @brief Get local and global sizes of the vector
  std::pair<PetscInt, PetscInt> getLocAndGlobSize() const;
  /// @brief Get the underlying PETSc vector (const version)
  const Vec& getPetscVector() const { return m_petsc_vector; }
  /// @brief Get the underlying PETSc vector (non-const version)
  Vec& getPetscVector() { return m_petsc_vector; }

  /// @brief Zero out the vector
  void zero();
  /// @brief Set all values in the vector to a constant
  void set(double value);
  /// @brief Scale the vector by a constant
  void scale(double value);
  /// @brief Compute the norm of the vector
  PetscScalar norm(NormType norm_type = NORM_2) const;
  /// @brief Add a vector in place (this += x)
  void add(const Vector& x) { addScaled(1.0, x); }
  /// @brief Add a vector in place (this += alpha x)
  void add(PetscScalar alpha, const Vector& x);
  /// @brief Add a vector in place (this = x + alpha this)
  void addScaled(PetscScalar alpha, const Vector& x);
  /// @brief Add a vector in place (this = alpha x + beta this)
  void addGeneric(PetscScalar alpha, PetscScalar beta, const Vector& x);
  /// @brief Add a vector in place (this = alpha x + y)
  void addCouple(PetscScalar alpha, const Vector& x, const Vector& y);
  /// @brief Add a vector in place (this = alpha x + beta y + gamma this)
  void addTriplet(
      PetscScalar alpha,
      PetscScalar beta,
      PetscScalar gamma,
      const Vector& x,
      const Vector& y);
  /// @brief Replaces each component of a vector by its p-th power
  void pow(PetscScalar power);
  /// @brief Replaces each component of a vector by its absolute value
  void abs();
  /// @brief Get the size of the vector
  PetscInt getSize() const;
  /// @brief Get the local size of the vector
  PetscInt getLocalSize() const;
  /// @brief Compute the sum of all elements in the vector
  PetscScalar sum() const;
  /// @brief Compute the Euclidean norm of the vector
  PetscScalar norm2() const;

  /// @brief Static method to compare two vectors with tolerance
  static bool compareVectors(
      const Vector& vec1, const Vector& vec2, double tolerance = 1e-12);

  ~Vector();

 protected:
  void createVector();
  void setVectorSizes(const PetscInt n_loc, const PetscInt n_glob);
  void setupVector();

  Vec m_petsc_vector;
  bool m_is_ghosted = false;
  // local form and its array while a getLocalGhostedView() is open
  Vec m_local_form = nullptr;
  PetscScalar* m_local_array = nullptr;
};

double dot(const Vector& a, const Vector& b);

}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_VECTOR_HPP_
