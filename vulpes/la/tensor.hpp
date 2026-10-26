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
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_LA_TENSOR_HPP_
#define VULPES_LA_TENSOR_HPP_

#include <petscsys.h>
#include <petscvec.h>
#include <petscviewerhdf5.h>

#include <map>
#include <string>
#include <utility>

#include <Eigen/Dense>

#include "vulpes/la/petsc_utils.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace la {

/**
 * @class Tensor
 * @brief Ultra-lightweight wrapper for PETSc Vec with Eigen mapping.
 * Loads only the data and maps it using externally provided cell IDs.
 * For now it considers only tensors which are stored in a flatten array.
 *
 * TODO: general form of tensor (N, Ni,Nj).
 *
 */
class Tensor {
  static_assert(
      std::is_same_v<double, PetscScalar>,
      "Tensor requires PetscScalar to be double");

 public:
  template <int Dim>
  using LocalMap =
      Eigen::Map<const Eigen::Matrix<double, Dim, Dim, Eigen::RowMajor>>;

  /**
   * @brief Construct a Tensor by loading data from HDF5. The class can manage
   * only cell constant tensors.
   * @param filename Path to the .h5 file.
   * @param dataset_name Internal HDF5 path (e.g., "/DTI/vector_0").
   * @note The tensor must be stored in a flatten way and the values must be
   * stored using the cell id order. The starting location in the flatten
   * version of the tensor inside the file for cell id \f$ i \f$ is given by \f$
   * i * Dim * Dim \f$.
   */
  explicit Tensor(const std::string& filename, const std::string& dataset_name)
      : m_vec_data(nullptr) {
    PetscCallAbortWorld(VecCreate(PETSC_COMM_WORLD, &m_vec_data));
    PetscCallAbortWorld(
        PetscObjectSetName((PetscObject)m_vec_data, dataset_name.c_str()));

    PetscViewer viewer;
    PetscCallAbortWorld(PetscViewerHDF5Open(
        PETSC_COMM_WORLD, filename.c_str(), FILE_MODE_READ, &viewer));
    PetscCallAbortWorld(VecLoad(m_vec_data, viewer));
    PetscCallAbortWorld(PetscViewerDestroy(&viewer));

    PetscCallAbortWorld(VecSetFromOptions(m_vec_data));
  }

  // Delete copy operations
  Tensor(const Tensor&) = delete;
  Tensor& operator=(const Tensor&) = delete;

  /**
   * @brief Get the tensor for a specific local cell id throw an Eigen Map.
   * @tparam Dim Spatial dimension (2 or 3).
   * @param local_index The local index of the cell (from 0 to n_local_cells -
   * 1).
   * @return An Eigen::Map pointing to the cell's tensor.
   */
  template <int Dim>
  LocalMap<Dim> getEigenMap(PetscInt local_index) const {
    const PetscInt components_per_cell = Dim * Dim;
    if (!m_raw_ptr) {
      PetscCallAbortWorld(VecGetArrayRead(m_vec_data, &m_raw_ptr));
    }
    // Calculate the memory offset for this specific local cell
    return LocalMap<Dim>(m_raw_ptr + (local_index * components_per_cell));
  }

  /**
   * @brief Get the evaluated tensor for a specific local cell id.
   * @tparam Dim Spatial dimension (2 or 3).
   * @tparam IndexT Type of the index (automatically converted to PetscInt).
   * @param local_index The local index of the cell.
   * @return The evaluated Eigen matrix as a dense matrix.
   */
  template <int Dim, typename IndexT>
  auto getEvaluation(IndexT local_index) const {
    return getEigenMap<Dim>(static_cast<PetscInt>(local_index)).eval();
  }

  ~Tensor() {
    if (m_vec_data) {
      if (m_raw_ptr) {
        PetscCallAbortWorld(VecRestoreArrayRead(m_vec_data, &m_raw_ptr));
      }
      PetscCallAbortWorld(VecDestroy(&m_vec_data));
    }
  }

 private:
  /// @brief Store the complete flat tensor in a PETsc vector.
  Vec m_vec_data;
  /// @brief Pointer to the PETSc data. Used to avoid multiple redefinition.
  mutable const PetscScalar* m_raw_ptr = nullptr;
};

}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_TENSOR_HPP_
