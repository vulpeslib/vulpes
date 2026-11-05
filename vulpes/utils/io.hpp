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

// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Francesco Daniele <francesco.daniele@polimi.it>
// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_UTILS_IO_HPP_
#define VULPES_UTILS_IO_HPP_

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace io {

/// @brief Load a PETSc matrix from a binary file and copy it into a
/// SparseMatrix
/// @param result The SparseMatrix to load the data into
/// @param filename The path to the binary file containing the matrix data

inline void loadMatrixFromFile(
    la::SparseMatrix& result, const std::string& filename) {
  Mat temp_mat;
  PetscViewer viewer;

  // 1. Use the binary viewer (required for MatLoad)
  PetscCallAbortWorld(PetscViewerBinaryOpen(
      PETSC_COMM_WORLD, filename.c_str(), FILE_MODE_READ, &viewer));

  // 2. Load the matrix (MatLoad internally calls MatAssemblyBegin/End on
  // temp_mat)
  PetscCallAbortWorld(MatCreate(PETSC_COMM_WORLD, &temp_mat));
  PetscCallAbortWorld(MatLoad(temp_mat, viewer));
  PetscCallAbortWorld(PetscViewerDestroy(&viewer));

  // 3. Get the internal matrix
  Mat internal_mat = result.getPetscMatrix();

  // 4. FIX: Make sure internal_mat is assembled before MatCopy
  // Even if it is empty or new, PETSc must know that the insertion phase is
  // closed
  PetscCallAbortWorld(MatAssemblyBegin(internal_mat, MAT_FINAL_ASSEMBLY));
  PetscCallAbortWorld(MatAssemblyEnd(internal_mat, MAT_FINAL_ASSEMBLY));

  // 5. Copy the data
  // If result and temp_mat have different block sizes, PETSc will handle it
  // via .info
  PetscCallAbortWorld(
      MatCopy(temp_mat, internal_mat, DIFFERENT_NONZERO_PATTERN));

  // 6. Cleanup
  PetscCallAbortWorld(MatDestroy(&temp_mat));
}

/// @brief Load a PETSc vector from a binary file and copy it into a Vector
/// @param result The Vector to load the data into
/// @param filename The path to the binary file containing the vector data

inline void loadVectorFromFile(
    la::Vector& result, const std::string& filename) {
  Vec temp_vec;
  PetscViewer viewer;

  // 1. Use the binary viewer (required for VecLoad)
  PetscCallAbortWorld(PetscViewerBinaryOpen(
      PETSC_COMM_WORLD, filename.c_str(), FILE_MODE_READ, &viewer));

  // 2. Load the vector (VecLoad internally calls VecAssemblyBegin/End on
  // temp_vec)
  PetscCallAbortWorld(VecCreate(PETSC_COMM_WORLD, &temp_vec));
  PetscCallAbortWorld(VecLoad(temp_vec, viewer));
  PetscCallAbortWorld(PetscViewerDestroy(&viewer));

  // 3. Get the internal vector
  Vec internal_vec = result.getPetscVector();

  // 4. FIX: Make sure internal_vec is assembled before VecCopy
  // Even if it is empty or new, PETSc must know that the insertion phase is
  // closed
  PetscCallAbortWorld(VecAssemblyBegin(internal_vec));
  PetscCallAbortWorld(VecAssemblyEnd(internal_vec));

  // 5. Copy the data
  PetscCallAbortWorld(VecCopy(temp_vec, internal_vec));

  // 6. Cleanup
  PetscCallAbortWorld(VecDestroy(&temp_vec));
}

/**
 * Reads a CSV file containing a dense matrix and returns an Eigen::MatrixXd.
 *
 * @param filename Path to the CSV file to read
 * @param delimiter Character that separates values in the CSV file (default is
 * comma)
 * @return Eigen::MatrixXd containing the data from the CSV file
 * @throws std::runtime_error if the file cannot be opened or has inconsistent
 * row lengths
 */
inline Eigen::MatrixXd readCSVToEigenMatrix(
    const std::string& filename, char delimiter = ',') {
  std::ifstream file(filename);
  if (!file.is_open()) {
    throw std::runtime_error("Could not open file: " + filename);
  }

  std::string line;
  std::vector<double> data;
  size_t numRows = 0;
  size_t numCols = 0;
  while (std::getline(file, line)) {
    std::stringstream ss(line);
    std::string cell;
    size_t colsInCurrentRow = 0;

    while (std::getline(ss, cell, delimiter)) {
      // Trim whitespace
      cell.erase(0, cell.find_first_not_of(" \t\r\n"));
      cell.erase(cell.find_last_not_of(" \t\r\n") + 1);

      // Convert to double and add to data
      try {
        data.push_back(std::stod(cell));
      } catch (const std::exception& e) {
        throw std::runtime_error(
            "Failed to convert value to double at row " +
            std::to_string(numRows + 1) + ", column " +
            std::to_string(colsInCurrentRow + 1) + ": " + cell);
      }

      colsInCurrentRow++;
    }

    // For the first row, establish the column count
    if (numRows == 0) {
      numCols = colsInCurrentRow;
    } else if (colsInCurrentRow != numCols) {
      // For subsequent rows, check column consistency
      throw std::runtime_error(
          "Inconsistent number of columns at row " +
          std::to_string(numRows + 1) + ": expected " +
          std::to_string(numCols) + " but got " +
          std::to_string(colsInCurrentRow));
    }

    numRows++;
  }

  return Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>(
      data.data(), numRows, numCols);
}

/**
 * Reads a CSV file containing a dense vector and returns an Eigen::VectorXd.
 *
 * @param filename Path to the CSV file to read
 * @param delimiter Character that separates values in the CSV file (default is
 * comma)
 * @return Eigen::VectorXd containing the data from the CSV file
 * @throws std::runtime_error if the file cannot be opened or contains invalid
 * data
 */
inline Eigen::VectorXd readCSVToEigenVector(
    const std::string& filename, char delimiter = ',') {
  std::ifstream file(filename);
  if (!file.is_open()) {
    throw std::runtime_error("Could not open file: " + filename);
  }

  std::string line;
  std::vector<double> data;
  size_t numRows = 0;
  while (std::getline(file, line)) {
    std::stringstream ss(line);
    std::string cell;
    size_t colInCurrentRow = 0;

    while (std::getline(ss, cell, delimiter)) {
      // Trim whitespace
      cell.erase(0, cell.find_first_not_of(" \t\r\n"));
      cell.erase(cell.find_last_not_of(" \t\r\n") + 1);

      // Convert to double and add to data
      try {
        data.push_back(std::stod(cell));
      } catch (const std::exception& e) {
        throw std::runtime_error(
            "Failed to convert value to double at row " +
            std::to_string(numRows + 1) + ", column " +
            std::to_string(colInCurrentRow + 1) + ": " + cell);
      }

      colInCurrentRow++;
    }
    numRows++;
  }

  file.close();

  if (data.empty()) {
    throw std::runtime_error("Empty file: " + filename);
  }

  return Eigen::VectorXd::Map(
      data.data(), static_cast<Eigen::Index>(data.size()));
}

}  // namespace io
}  // namespace vulpes

#endif  // VULPES_UTILS_IO_HPP_
