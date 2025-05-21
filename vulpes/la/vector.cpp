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

// Author: [Your Name]

#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace la {

void Vector::createVector() {
  PetscCallAbortWorld(VecCreate(PETSC_COMM_WORLD, &m_petsc_vector));
  PetscCallAbortWorld(VecSetType(m_petsc_vector, VECSTANDARD));
}

void Vector::setVectorSizes(const PetscInt n_loc, const PetscInt n_glob) {
  PetscCallAbortWorld(VecSetSizes(m_petsc_vector, n_loc, n_glob));
}

void Vector::setupVector() {
  PetscCallAbortWorld(VecSetUp(m_petsc_vector));
}

void Vector::compress() {
  PetscCallAbortWorld(VecAssemblyBegin(m_petsc_vector));
  PetscCallAbortWorld(VecAssemblyEnd(m_petsc_vector));
}

void Vector::print() const {
  PetscCallAbortWorld(VecView(m_petsc_vector, PETSC_VIEWER_STDOUT_WORLD));
}

void Vector::saveAsMatlab(
    const std::string& filename, const std::string& vecname) const {
  PetscViewer viewer;

  // Create a PETSc viewer for the specified file
  PetscCallAbortWorld(PetscViewerCreate(PETSC_COMM_WORLD, &viewer));
  PetscCallAbortWorld(PetscViewerSetType(viewer, PETSCVIEWERASCII));
  PetscCallAbortWorld(PetscViewerFileSetMode(viewer, FILE_MODE_WRITE));
  PetscCallAbortWorld(PetscViewerFileSetName(viewer, filename.c_str()));

  // Set the format to MATLAB
  PetscCallAbortWorld(PetscViewerPushFormat(viewer, PETSC_VIEWER_ASCII_MATLAB));

  if (!vecname.empty()) {
    // Set the variable name for the matrix in MATLAB
    PetscCallAbortWorld(
        PetscObjectSetName((PetscObject)m_petsc_vector, vecname.c_str()));
  }

  // Write the vector to the file
  PetscCallAbortWorld(VecView(m_petsc_vector, viewer));

  // Clean up
  PetscCallAbortWorld(PetscViewerPopFormat(viewer));
  PetscCallAbortWorld(PetscViewerDestroy(&viewer));
}

void Vector::insertValues(
    const PetscScalar* values,
    const PetscInt* indices,
    PetscInt n_values,
    InsertMode mode) {
  PetscCallAbortWorld(
      VecSetValues(m_petsc_vector, n_values, indices, values, mode));
}

void Vector::setValue(PetscInt idx, PetscScalar value, InsertMode mode) {
  PetscCallAbortWorld(VecSetValue(m_petsc_vector, idx, value, mode));
}

PetscScalar Vector::getValue(PetscInt idx) const {
  PetscScalar value;
  PetscCallAbortWorld(VecGetValues(m_petsc_vector, 1, &idx, &value));
  return value;
}

void Vector::getLocalValues(std::vector<PetscScalar>& values) const {
  PetscInt local_size;
  PetscCallAbortWorld(VecGetLocalSize(m_petsc_vector, &local_size));
  values.resize(local_size);

  PetscScalar* array;
  PetscCallAbortWorld(VecGetArray(m_petsc_vector, &array));
  for (PetscInt i = 0; i < local_size; ++i) {
    values[i] = array[i];
  }
  PetscCallAbortWorld(VecRestoreArray(m_petsc_vector, &array));
}

std::pair<PetscInt, PetscInt> Vector::getVectorSizes() const {
  PetscInt global_size, local_size;
  PetscCallAbortWorld(
      VecGetSize(m_petsc_vector, &global_size));  // Get global size
  PetscCallAbortWorld(
      VecGetLocalSize(m_petsc_vector, &local_size));  // Get local size
  return {local_size, global_size};                   // Return as a pair
}

Eigen::VectorXd Vector::toEigen() const {
  PetscInt size;
  PetscCallAbortWorld(VecGetSize(m_petsc_vector, &size));

  Eigen::VectorXd eigen_vec(size);
  eigen_vec.setZero();

  PetscInt low, high;
  PetscCallAbortWorld(VecGetOwnershipRange(m_petsc_vector, &low, &high));

  std::vector<PetscScalar> local_values(high - low);
  std::vector<PetscInt> indices(high - low);

  for (PetscInt i = low; i < high; ++i) {
    indices[i - low] = i;
  }

  PetscCallAbortWorld(VecGetValues(
      m_petsc_vector, high - low, indices.data(), local_values.data()));

  for (PetscInt i = 0; i < high - low; ++i) {
    eigen_vec(indices[i]) = local_values[i];
  }

  return eigen_vec;
}

void Vector::zero() {
  PetscCallAbortWorld(VecZeroEntries(m_petsc_vector));
}

PetscScalar Vector::norm(NormType norm_type) const {
  PetscScalar norm;
  PetscCallAbortWorld(VecNorm(m_petsc_vector, norm_type, &norm));
  return norm;
}

void Vector::add(PetscScalar alpha, const Vector& x) {
  PetscCallAbortWorld(VecAXPY(m_petsc_vector, alpha, x.getPetscVector()));
}

void Vector::addScaled(PetscScalar alpha, const Vector& x) {
  PetscCallAbortWorld(VecAYPX(m_petsc_vector, alpha, x.getPetscVector()));
}

void Vector::addGeneric(PetscScalar alpha, PetscScalar beta, const Vector& x) {
  PetscCallAbortWorld(
      VecAXPBY(m_petsc_vector, alpha, beta, x.getPetscVector()));
}

void Vector::addCouple(PetscScalar alpha, const Vector& x, const Vector& y) {
  PetscCallAbortWorld(
      VecWAXPY(m_petsc_vector, alpha, x.getPetscVector(), y.getPetscVector()));
}

void Vector::addTriplet(
    PetscScalar alpha,
    PetscScalar beta,
    PetscScalar gamma,
    const Vector& x,
    const Vector& y) {
  PetscCallAbortWorld(VecAXPBYPCZ(
      m_petsc_vector, alpha, beta, gamma, x.getPetscVector(),
      y.getPetscVector()));
}

void Vector::pow(PetscScalar power) {
  PetscCallAbortWorld(VecPow(m_petsc_vector, power));
}

PetscInt Vector::getSize() const {
  PetscInt size;
  PetscCallAbortWorld(VecGetSize(m_petsc_vector, &size));
  return size;
}

PetscInt Vector::getLocalSize() const {
  PetscInt local_size;
  PetscCallAbortWorld(VecGetLocalSize(m_petsc_vector, &local_size));
  return local_size;
}

PetscScalar Vector::sum() const {
  PetscScalar sum;
  PetscCallAbortWorld(VecSum(m_petsc_vector, &sum));
  return sum;
}

// Deep copy assignment operator
Vector& Vector::operator=(const Vector& other) {
  if (this != &other) {
    if (m_petsc_vector) {
      VecDestroy(&m_petsc_vector);
      m_petsc_vector = nullptr;
    }
    VecDuplicate(other.m_petsc_vector, &m_petsc_vector);
    VecCopy(other.m_petsc_vector, m_petsc_vector);
  }
  return *this;
}

// Deep copy copy constructor
Vector::Vector(const Vector& other) {
  VecDuplicate(other.m_petsc_vector, &m_petsc_vector);
  VecCopy(other.m_petsc_vector, m_petsc_vector);
}

Vector::~Vector() {
  PetscCallAbortWorld(VecDestroy(&m_petsc_vector));
}

}  // namespace la
}  // namespace vulpes
