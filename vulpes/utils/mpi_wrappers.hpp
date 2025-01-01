// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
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

#ifndef VULPES_UTILS_MPI_WRAPPERS_HPP_
#define VULPES_UTILS_MPI_WRAPPERS_HPP_

#include <mpi.h>

#include <cassert>

namespace vulpes {
namespace mpi {
class MpiHandle {
 public:
  /// Singleton creation with Mpi::init(argc, argv).
  static void init(
      int& argc,
      char**& argv,
      int required = s_default_thread_required,
      int* provided = nullptr) {
    init(&argc, &argv, required, provided);
  }
  /// Singleton creation with Mpi::init().
  static void init(
      int* argc = nullptr,
      char*** argv = nullptr,
      int required = s_default_thread_required,
      int* provided = nullptr) {
    assert(!isInitialized() && "MPI already initialized!");
    if (required == MPI_THREAD_SINGLE) {
      const int mpi_err = MPI_Init(argc, argv);
      assert(!mpi_err && "error in MPI_Init()!");
      if (provided) {
        *provided = MPI_THREAD_SINGLE;
      }
    } else {
      int mpi_provided;
      const int mpi_err = MPI_Init_thread(argc, argv, required, &mpi_provided);
      assert(!mpi_err && "error in MPI_Init()!");
      if (provided) {
        *provided = mpi_provided;
      }
    }
    // The Mpi singleton object below needs to be created after MPI_Init() for
    // some MPI implementations.
    Singleton();
  }
  /// finalize MPI (if it has been initialized and not yet already finalized).
  static void finalize() {
    if (isInitialized() && !isFinalized()) {
      MPI_Finalize();
    }
  }
  /// Return true if MPI has been initialized.
  static bool isInitialized() {
    int mpi_is_initialized;
    const int mpi_err = MPI_Initialized(&mpi_is_initialized);
    return (mpi_err == MPI_SUCCESS) && mpi_is_initialized;
  }
  /// Return true if MPI has been finalized.
  static bool isFinalized() {
    int mpi_is_finalized;
    const int mpi_err = MPI_Finalized(&mpi_is_finalized);
    return (mpi_err == MPI_SUCCESS) && mpi_is_finalized;
  }
  /// Return the MPI rank in MPI_COMM_WORLD.
  static int rank() {
    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    return world_rank;
  }
  /// Return the size of MPI_COMM_WORLD.
  static int size() {
    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    return world_size;
  }
  /// Return true if the rank in MPI_COMM_WORLD is zero.
  static bool root() { return rank() == 0; }
  /// Default level of thread support for MPI_Init_thread.
  inline constexpr static int s_default_thread_required = MPI_THREAD_SINGLE;

 private:
  /// initialize the Mpi singleton.
  static MpiHandle& Singleton() {
    static MpiHandle mpi;
    return mpi;
  }
  /// finalize MPI.
  ~MpiHandle() { finalize(); }
  /// Prevent direct construction of objects of this class.
  MpiHandle() = default;
};

}  // namespace mpi
}  // namespace vulpes

#endif  // VULPES_UTILS_MPI_WRAPPERS_HPP_
