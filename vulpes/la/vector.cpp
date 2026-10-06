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

#include "vulpes/la/vector.hpp"

// PETSc declares PetscObjectStateGet/Increase only in its private header
#include <petsc/private/petscimpl.h>

#include <iostream>
#include <string>
#include <utility>
#include <vector>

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

void Vector::save(
    const std::string& filename,
    const std::string& vecname,
    PetscViewerFormat format) const {
  PetscViewer viewer;

  // Create a PETSc viewer for the specified file
  PetscCallAbortWorld(PetscViewerCreate(PETSC_COMM_WORLD, &viewer));
  PetscCallAbortWorld(PetscViewerSetType(viewer, PETSCVIEWERASCII));
  PetscCallAbortWorld(PetscViewerFileSetMode(viewer, FILE_MODE_WRITE));
  PetscCallAbortWorld(PetscViewerFileSetName(viewer, filename.c_str()));

  PetscCallAbortWorld(PetscViewerPushFormat(viewer, format));

  if (!vecname.empty()) {
    PetscCallAbortWorld(
        PetscObjectSetName((PetscObject)m_petsc_vector, vecname.c_str()));
  }

  // Write the vector to the file
  PetscCallAbortWorld(VecView(m_petsc_vector, viewer));

  // Clean up
  PetscCallAbortWorld(PetscViewerPopFormat(viewer));
  PetscCallAbortWorld(PetscViewerDestroy(&viewer));
}

// Save to binary file
void Vector::saveBinary(
    const std::string& filename, const std::string& vecname) const {
  PetscViewer viewer;

  // Create a PETSc viewer for the specified file
  PetscCallAbortWorld(PetscViewerCreate(PETSC_COMM_WORLD, &viewer));
  PetscCallAbortWorld(PetscViewerSetType(viewer, PETSCVIEWERBINARY));
  PetscCallAbortWorld(PetscViewerFileSetMode(viewer, FILE_MODE_WRITE));
  PetscCallAbortWorld(PetscViewerFileSetName(viewer, filename.c_str()));

  if (!vecname.empty()) {
    PetscCallAbortWorld(
        PetscObjectSetName((PetscObject)m_petsc_vector, vecname.c_str()));
  }

  // Write the vector to the file in binary format
  PetscCallAbortWorld(VecView(m_petsc_vector, viewer));

  // Clean up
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

void Vector::insertValuesBlocked(
    const PetscScalar* values,
    const PetscInt* indices,
    PetscInt n_values,
    InsertMode mode) {
  PetscCallAbortWorld(
      VecSetValuesBlocked(m_petsc_vector, n_values, indices, values, mode));
}

void Vector::insertValues(
    const Eigen::Ref<const Eigen::MatrixXd>& loc_vec,
    const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs,
    InsertMode mode) {
  assert(loc_vec.cols() == 1);
  assert(loc_vec.innerStride() == 1);
  assert(loc_vec.size() == idxs.size());
  insertValues(loc_vec.data(), idxs.data(), idxs.size(), mode);
}

void Vector::insertValuesBlocked(
    const Eigen::Ref<const Eigen::MatrixXd>& loc_vec,
    const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs,
    InsertMode mode) {
  assert(loc_vec.cols() == 1);
  assert(loc_vec.innerStride() == 1);
  assert(loc_vec.size() / getBlockSize() == idxs.size());
  insertValuesBlocked(loc_vec.data(), idxs.data(), idxs.size(), mode);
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

Eigen::Map<const Eigen::VectorXd> Vector::toEigenMap() const {
  PetscInt size;
  PetscCallAbortWorld(VecGetSize(m_petsc_vector, &size));
  PetscScalar* x_array;
  PetscCallAbortWorld(VecGetArray(m_petsc_vector, &x_array));
  // TODO: Replace with an RAII view:
  // currently it does not call VecRestoreArray()
  return Eigen::Map<const Eigen::VectorXd>{x_array, size};
}

Eigen::Map<const Eigen::VectorXd> Vector::toLocalEigenMap() const {
  PetscInt local_size;
  PetscCallAbortWorld(VecGetLocalSize(m_petsc_vector, &local_size));
  const PetscScalar* x_array;
  PetscCallAbortWorld(VecGetArrayRead(m_petsc_vector, &x_array));
  // TODO: This follows the existing toEigenMap() zero-copy pattern.
  // Again it does not call VecRestoreArrayRead()
  return Eigen::Map<const Eigen::VectorXd>{x_array, local_size};
}

void Vector::updateGhosts() {
  assert(
      m_is_ghosted &&
      "updateGhosts() requires a Vector built via createGhosted()");
  PetscCallAbortWorld(
      VecGhostUpdateBegin(m_petsc_vector, INSERT_VALUES, SCATTER_FORWARD));
  PetscCallAbortWorld(
      VecGhostUpdateEnd(m_petsc_vector, INSERT_VALUES, SCATTER_FORWARD));
}

void Vector::updateGhostsBegin() {
  assert(m_is_ghosted && "updateGhostsBegin() requires createGhosted()");
  PetscCallAbortWorld(
      VecGhostUpdateBegin(m_petsc_vector, INSERT_VALUES, SCATTER_FORWARD));
}

void Vector::updateGhostsEnd() {
  assert(m_is_ghosted && "updateGhostsEnd() requires createGhosted()");
  PetscCallAbortWorld(
      VecGhostUpdateEnd(m_petsc_vector, INSERT_VALUES, SCATTER_FORWARD));
}

void Vector::accumulateGhostsBegin() {
  assert(m_is_ghosted && "accumulateGhostsBegin() requires createGhosted()");
  PetscCallAbortWorld(
      VecGhostUpdateBegin(m_petsc_vector, ADD_VALUES, SCATTER_REVERSE));
}

void Vector::accumulateGhostsEnd() {
  assert(m_is_ghosted && "accumulateGhostsEnd() requires createGhosted()");
  PetscCallAbortWorld(
      VecGhostUpdateEnd(m_petsc_vector, ADD_VALUES, SCATTER_REVERSE));
}

Eigen::Map<Eigen::VectorXd> Vector::getLocalGhostedView() {
  assert(m_is_ghosted && "getLocalGhostedView() requires createGhosted()");
  assert(!m_local_form && "getLocalGhostedView() already open");
  PetscCallAbortWorld(VecGhostGetLocalForm(m_petsc_vector, &m_local_form));
  PetscInt local_size;
  PetscCallAbortWorld(VecGetLocalSize(m_local_form, &local_size));
  PetscCallAbortWorld(VecGetArray(m_local_form, &m_local_array));
  return {m_local_array, local_size};
}

void Vector::restoreLocalGhostedView() {
  assert(m_local_form && "restoreLocalGhostedView() without a view");
  PetscCallAbortWorld(VecRestoreArray(m_local_form, &m_local_array));
  PetscCallAbortWorld(VecGhostRestoreLocalForm(m_petsc_vector, &m_local_form));
  // the values seen through the global vector changed with the local form
  PetscCallAbortWorld(
      PetscObjectStateIncrease(reinterpret_cast<PetscObject>(m_petsc_vector)));
  m_local_form = nullptr;
  m_local_array = nullptr;
}

Eigen::VectorXd Vector::toLocalGhostedEigenVector() const {
  // Deliberately NOT the same zero-copy-view pattern as toEigenMap()/
  // toLocalEigenMap() above: VecGhostGetLocalForm() hands out a separate,
  // reference-counted PETSc object (unlike those two, which read directly
  // off m_petsc_vector), and its documented contract requires a matching
  // VecGhostRestoreLocalForm(). Copying out is the simplest way to honour
  // that contract without tying the returned value's lifetime to a
  // PETSc handle the caller doesn't otherwise manage. Note this copies the
  // full local form (owned dofs + ghost padding), not just the ghost
  // segment -- use toLocalEigenMap() instead if ghosts aren't needed.
  assert(
      m_is_ghosted &&
      "toLocalGhostedEigenVector() requires a Vector built via "
      "createGhosted()");
  Vec local_form;
  PetscCallAbortWorld(VecGhostGetLocalForm(m_petsc_vector, &local_form));
  PetscInt local_size;
  PetscCallAbortWorld(VecGetLocalSize(local_form, &local_size));
  const PetscScalar* x_array;
  PetscCallAbortWorld(VecGetArrayRead(local_form, &x_array));
  Eigen::VectorXd result =
      Eigen::Map<const Eigen::VectorXd>{x_array, local_size};
  PetscCallAbortWorld(VecRestoreArrayRead(local_form, &x_array));
  PetscCallAbortWorld(VecGhostRestoreLocalForm(m_petsc_vector, &local_form));
  return result;
}

PetscObjectState Vector::state() const {
  PetscObjectState state;
  PetscCallAbortWorld(PetscObjectStateGet(
      reinterpret_cast<PetscObject>(m_petsc_vector), &state));
  return state;
}

std::pair<PetscInt, PetscInt> Vector::getLocAndGlobSize() const {
  PetscInt global_size, local_size;
  PetscCallAbortWorld(VecGetSize(m_petsc_vector, &global_size));
  PetscCallAbortWorld(VecGetLocalSize(m_petsc_vector, &local_size));
  return {local_size, global_size};
}

std::array<PetscInt, 2> Vector::getOwnershipRange() const {
  std::array<PetscInt, 2> ownership_range;
  PetscCallAbortWorld(VecGetOwnershipRange(
      m_petsc_vector, &ownership_range[0], &ownership_range[1]));
  return ownership_range;
}

PetscInt Vector::getBlockSize() const {
  PetscInt bs;
  PetscCallAbortWorld(VecGetBlockSize(m_petsc_vector, &bs));
  return bs;
}

void Vector::zero() {
  PetscCallAbortWorld(VecZeroEntries(m_petsc_vector));
}

void Vector::set(double value) {
  PetscCallAbortWorld(VecSet(m_petsc_vector, value));
}

void Vector::scale(double value) {
  PetscCallAbortWorld(VecScale(m_petsc_vector, value));
}

PetscScalar Vector::norm(NormType norm_type) const {
  PetscScalar norm;
  PetscCallAbortWorld(VecNorm(m_petsc_vector, norm_type, &norm));
  return norm;
}

void Vector::add(PetscScalar alpha, const Vector& x) {
  if (alpha == 0.0) {
    return;
  }
  PetscCallAbortWorld(VecAXPY(m_petsc_vector, alpha, x.getPetscVector()));
}

// Performs this = alpha * this + x
// VecAYPX(Vec y, PetscScalar alpha, Vec x)
// https://petsc.org/main/manualpages/Vec/VecAYPX/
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

void Vector::abs() {
  PetscCallAbortWorld(VecAbs(m_petsc_vector));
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

Vector::Vector(const Vector& other) : m_is_ghosted(other.m_is_ghosted) {
  PetscCallAbortWorld(VecDuplicate(other.m_petsc_vector, &m_petsc_vector));
  PetscCallAbortWorld(VecCopy(other.m_petsc_vector, m_petsc_vector));
}

Vector::~Vector() {
  PetscCallAbortWorld(VecDestroy(&m_petsc_vector));
}

void Vector::copy(const Vector& other) {
  PetscCallAbortWorld(VecCopy(other.m_petsc_vector, m_petsc_vector));
}

double dot(const Vector& a, const Vector& b) {
  double result;
  PetscCallAbortWorld(VecDot(a.getPetscVector(), b.getPetscVector(), &result));
  return result;
}

bool Vector::compareVectors(
    const Vector& vec1, const Vector& vec2, double tolerance) {
  auto size1 = vec1.getSize();
  auto size2 = vec2.getSize();

  if (size1 != size2) {
    std::cout << "Vector sizes do not match: " << size1 << " vs " << size2
              << std::endl;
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
              << ", ||ref||=" << norm_ref << ", tolerance=" << tolerance
              << std::endl;
  }

  PetscCallAbortWorld(VecDestroy(&diff));
  return result;
}

}  // namespace la
}  // namespace vulpes
