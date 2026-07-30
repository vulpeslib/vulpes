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

#ifndef VULPES_UTILS_THREADING_HPP_
#define VULPES_UTILS_THREADING_HPP_

/**
 * @file threading.hpp
 * @brief Thread configuration and runtime validation utilities.
 */

namespace vulpes {
namespace vutils {

/**
 * @brief Configure the VTK SMP thread budget.
 *
 * The thread budget is read from the `OMP_NUM_THREADS` environment variable.
 * The value must be a positive integer representable as an `int`.
 *
 * If `OMP_NUM_THREADS` is absent or invalid, Vulpes configures VTK to use one
 * thread per MPI process and emits a warning.
 *
 * @note Call this function after MPI initialization and before any VTK
 *       parallel operation.
 * @note This function configures VTK only. It does not configure PETSc,
 *       OpenMP, or the BLAS implementation.
 */
void configureVtkThreading();

/**
 * @brief Validate the active OpenBLAS thread count.
 *
 * The function compares the number of threads reported by OpenBLAS with the
 * requested thread budget:
 *
 * - `OPENBLAS_NUM_THREADS` is used when it contains a valid positive integer;
 * - otherwise, if `OPENBLAS_NUM_THREADS` is absent, a valid
 *   `OMP_NUM_THREADS` value is used as the expected budget;
 * - if `OPENBLAS_NUM_THREADS` is present but invalid, no expected OpenBLAS
 *   budget can be inferred.
 * - if neither `OPENBLAS_NUM_THREADS` nor `OMP_NUM_THREADS` is set, no
 *   expected budget can be inferred either; a stronger warning is emitted
 *   since OpenBLAS's actual thread count is then unpredictable and may
 *   silently oversubscribe the machine under MPI.
 *
 * OpenBLAS is inspected dynamically through `libopenblas.so.0` and
 * `openblas_get_num_threads()`. Diagnostic warnings are emitted if OpenBLAS
 * cannot be inspected or if its active thread count differs from the expected
 * value.
 *
 * @note Call this function after `PetscInitialize()`, when PETSc's BLAS
 *       backend is available in the process.
 * @note This function is diagnostic only. It does not modify the OpenBLAS
 *       thread count.
 * @note If PETSc uses another BLAS implementation, OpenBLAS validation is
 *       unavailable and a warning is emitted.
 */
void checkOpenBlasThreading();

}  // namespace vutils
}  // namespace vulpes

#endif  // VULPES_UTILS_THREADING_HPP_
