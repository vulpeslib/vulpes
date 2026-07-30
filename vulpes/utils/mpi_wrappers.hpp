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
// Author: Matteo Caldana <matteo.caldana@polimi.it>

#ifndef VULPES_UTILS_MPI_WRAPPERS_HPP_
#define VULPES_UTILS_MPI_WRAPPERS_HPP_

#include <mpi.h>
#include <petsc.h>

#include <cassert>
#include <iostream>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/utils/threading.hpp"

namespace vulpes {
namespace mpi {

static inline constexpr int s_default_tag = 0;

template <typename T>
MPI_Datatype getMpiType() {
  if constexpr (std::is_same_v<T, unsigned char>) {
    return MPI_UNSIGNED_CHAR;
  } else if constexpr (std::is_same_v<T, char>) {
    return MPI_CHAR;
  } else if constexpr (std::is_same_v<T, short>) {  // NOLINT(runtime/int)
    return MPI_SHORT;
  } else if constexpr (std::is_same_v<T, int>) {
    return MPI_INT;
  } else if constexpr (std::is_same_v<T, long>) {  // NOLINT(runtime/int)
    return MPI_LONG;
  } else if constexpr (std::is_same_v<T, long long>) {  // NOLINT(runtime/int)
    return MPI_LONG_LONG;
  } else if constexpr (std::is_same_v<
                           T, unsigned short>) {  // NOLINT(runtime/int)
    return MPI_UNSIGNED_SHORT;
  } else if constexpr (std::is_same_v<T, unsigned int>) {
    return MPI_UNSIGNED;
  } else if constexpr (std::is_same_v<
                           T, unsigned long>) {  // NOLINT(runtime/int)
    return MPI_UNSIGNED_LONG;
  } else if constexpr (std::is_same_v<
                           T, unsigned long long>) {  // NOLINT(runtime/int)
    return MPI_UNSIGNED_LONG_LONG;
  } else if constexpr (std::is_same_v<T, float>) {
    return MPI_FLOAT;
  } else if constexpr (std::is_same_v<T, double>) {
    return MPI_DOUBLE;
  } else if constexpr (std::is_same_v<T, long double>) {
    return MPI_LONG_DOUBLE;
  } else {
    static_assert(sizeof(T) * 0 && "Unknown conversion to MPI type.");
  }
}

/// Return true if MPI has been initialized.
inline static bool isInitialized() {
  int mpi_is_initialized;
  const int mpi_err = MPI_Initialized(&mpi_is_initialized);
  return (mpi_err == MPI_SUCCESS) && mpi_is_initialized;
}
/// Return true if PETSc has been initialized.
inline static bool isPetscInitialized() {
  PetscBool petsc_is_initialized;
  PetscCall(PetscInitialized(&petsc_is_initialized));
  return petsc_is_initialized;
}
/// Return true if MPI has been finalized.
inline static bool isFinalized() {
  int mpi_is_finalized;
  const int mpi_err = MPI_Finalized(&mpi_is_finalized);
  return (mpi_err == MPI_SUCCESS) && mpi_is_finalized;
}
/// Return true if PETSc has been finalized.
inline static bool isPetscFinalized() {
  PetscBool petsc_is_finalized;
  PetscCall(PetscFinalized(&petsc_is_finalized));
  return petsc_is_finalized;
}
/// Return the MPI rank in MPI_COMM_WORLD.
inline static int rank() {
  static int world_rank = -1;
  if (world_rank == -1) {
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  }
  return world_rank;
}
/// Return the size of MPI_COMM_WORLD.
inline static int size() {
  static int world_size = -1;
  if (world_size == -1) {
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  }
  return world_size;
}
/// Return true if the rank in MPI_COMM_WORLD is zero.
inline static bool root() {
  return rank() == 0;
}

///////////////////////////////////////////////////////////////////////////////
// send
///////////////////////////////////////////////////////////////////////////////

template <typename T>
void send(
    const T* data,
    int count,
    int destination,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  Profiler::startInterval("MPI-send");
  MPI_Send(
      data, count, getMpiType<T>(), destination, s_default_tag, communicator);
  Profiler::stopInterval("MPI-send");
}

template <typename T>
void send(
    const T& data, int destination, MPI_Comm communicator = MPI_COMM_WORLD) {
  Profiler::startInterval("MPI-send");
  MPI_Send(&data, 1, getMpiType<T>(), destination, s_default_tag, communicator);
  Profiler::stopInterval("MPI-send");
}

template <typename T>
void send(
    const std::vector<T>& data,
    int destination,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  const std::size_t count = data.size();
  Profiler::startInterval("MPI-send");
  MPI_Send(
      &count, 1, getMpiType<std::size_t>(), destination, s_default_tag,
      communicator);
  MPI_Send(
      data.data(), data.size(), getMpiType<T>(), destination, s_default_tag,
      communicator);
  Profiler::stopInterval("MPI-send");
}

template <typename T, std::size_t N>
void send(
    const std::vector<std::array<T, N>>& data,
    int destination,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  const std::size_t count = data.size();
  Profiler::startInterval("MPI-send");
  MPI_Send(
      &count, 1, getMpiType<std::size_t>(), destination, s_default_tag,
      communicator);
  if (count) {
    MPI_Send(
        data[0].data(), data.size() * N, getMpiType<T>(), destination,
        s_default_tag, communicator);
  }
  Profiler::stopInterval("MPI-send");
}

template <typename T, int N, int M, int Options>
void send(
    const std::vector<Eigen::Matrix<T, N, M, Options>>& data,
    int destination,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  static_assert(N > 0 && M > 0);
  const std::size_t count = data.size();
  Profiler::startInterval("MPI-send");
  MPI_Send(
      &count, 1, getMpiType<std::size_t>(), destination, s_default_tag,
      communicator);
  if (count) {
    MPI_Send(
        data[0].data(), data.size() * N, getMpiType<T>(), destination,
        s_default_tag, communicator);
  }
  Profiler::stopInterval("MPI-send");
}

template <
    typename DataType,
    typename IndexType,
    IndexType RowSize = IndexType(-1)>
void send(
    const datastructure::CrsMap<DataType, IndexType, RowSize>& map,
    int destination,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  send(map.data(), destination, communicator);
  send(map.indices(), destination, communicator);
}

///////////////////////////////////////////////////////////////////////////////
// recv
///////////////////////////////////////////////////////////////////////////////

template <typename T>
void recv(
    T* data,
    int count,
    int source,
    MPI_Comm communicator = MPI_COMM_WORLD,
    MPI_Status* status = MPI_STATUS_IGNORE) {
  Profiler::startInterval("MPI-recv");
  MPI_Recv(
      data, count, getMpiType<T>(), source, s_default_tag, communicator,
      status);
  Profiler::stopInterval("MPI-recv");
}

template <typename T>
T recv(
    int source,
    MPI_Comm communicator = MPI_COMM_WORLD,
    MPI_Status* status = MPI_STATUS_IGNORE) {
  T data;
  recv(&data, 1, source, communicator, status);
  return data;
}

template <typename T>
void recv(
    std::vector<T>& data,
    int source,
    MPI_Comm communicator = MPI_COMM_WORLD,
    MPI_Status* status = MPI_STATUS_IGNORE) {
  std::size_t count;
  Profiler::startInterval("MPI-recv");
  MPI_Recv(
      &count, 1, getMpiType<std::size_t>(), source, s_default_tag, communicator,
      status);
  data.resize(count);
  MPI_Recv(
      data.data(), count, getMpiType<T>(), source, s_default_tag, communicator,
      status);
  Profiler::stopInterval("MPI-recv");
}

template <typename T, std::size_t N>
void recv(
    std::vector<std::array<T, N>>& data,
    int source,
    MPI_Comm communicator = MPI_COMM_WORLD,
    MPI_Status* status = MPI_STATUS_IGNORE) {
  std::size_t count;
  Profiler::startInterval("MPI-recv");
  MPI_Recv(
      &count, 1, getMpiType<std::size_t>(), source, s_default_tag, communicator,
      status);
  data.resize(count);
  if (count) {
    MPI_Recv(
        data[0].data(), count * N, getMpiType<T>(), source, s_default_tag,
        communicator, status);
  }
  Profiler::stopInterval("MPI-recv");
}

template <typename T, int N, int M, int Options>
void recv(
    std::vector<Eigen::Matrix<T, N, M, Options>>& data,
    int source,
    MPI_Comm communicator = MPI_COMM_WORLD,
    MPI_Status* status = MPI_STATUS_IGNORE) {
  static_assert(N > 0 && M > 0);
  std::size_t count;
  Profiler::startInterval("MPI-recv");
  MPI_Recv(
      &count, 1, getMpiType<std::size_t>(), source, s_default_tag, communicator,
      status);
  data.resize(count);
  if (count) {
    MPI_Recv(
        data[0].data(), count * N, getMpiType<T>(), source, s_default_tag,
        communicator, status);
  }
  Profiler::stopInterval("MPI-recv");
}

template <
    typename DataType,
    typename IndexType,
    IndexType RowSize = IndexType(-1)>
void recv(
    datastructure::CrsMap<DataType, IndexType, RowSize>& map,
    int source,
    MPI_Comm communicator = MPI_COMM_WORLD,
    MPI_Status* status = MPI_STATUS_IGNORE) {
  Profiler::startInterval("MPI-recv");
  recv(map.data(), source, communicator, status);
  recv(map.indices(), source, communicator, status);
  Profiler::stopInterval("MPI-recv");
}

///////////////////////////////////////////////////////////////////////////////
// bcast
///////////////////////////////////////////////////////////////////////////////

template <typename T>
void bcast(
    T* data, int count, int root, MPI_Comm communicator = MPI_COMM_WORLD) {
  Profiler::startInterval("MPI-bcast");
  MPI_Bcast(data, count, getMpiType<T>(), root, communicator);
  Profiler::stopInterval("MPI-bcast");
}

template <typename T>
void bcast(T& data, int root, MPI_Comm communicator = MPI_COMM_WORLD) {
  bcast(&data, 1, root, communicator);
}

template <typename T>
void bcast(
    std::vector<T>& data, int root, MPI_Comm communicator = MPI_COMM_WORLD) {
  std::size_t count = 0;
  if (vulpes::mpi::root()) {
    count = data.size();
  }
  Profiler::startInterval("MPI-bcast");
  MPI_Bcast(&count, 1, getMpiType<std::size_t>(), root, communicator);
  data.resize(count);
  MPI_Bcast(data.data(), count, getMpiType<T>(), root, communicator);
  Profiler::stopInterval("MPI-bcast");
}

template <typename T, int N, int M, int Options>
void bcast(
    Eigen::Matrix<T, N, M, Options>& data,
    int root,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  std::size_t nrows = 0, ncols = 0;
  if (mpi::rank() == root) {
    nrows = data.rows();
    ncols = data.cols();
  }
  Profiler::startInterval("MPI-bcast");
  MPI_Bcast(&nrows, 1, getMpiType<std::size_t>(), root, communicator);
  MPI_Bcast(&ncols, 1, getMpiType<std::size_t>(), root, communicator);
  if (!(mpi::rank() == root)) {
    data.resize(nrows, ncols);
  }
  MPI_Bcast(data.data(), nrows * ncols, getMpiType<T>(), root, communicator);
  Profiler::stopInterval("MPI-bcast");
}

///////////////////////////////////////////////////////////////////////////////
// reduce
///////////////////////////////////////////////////////////////////////////////

template <typename T>
void reduce(
    const T* send_data,
    T* recv_data,
    int count,
    MPI_Op op,
    int root,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  Profiler::startInterval("MPI-reduce");
  MPI_Reduce(
      send_data, recv_data, count, getMpiType<T>(), op, root, communicator);
  Profiler::stopInterval("MPI-reduce");
}

template <typename T>
T reduce(
    const T& send_data,
    MPI_Op op,
    int root,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  T recv_data;
  Profiler::startInterval("MPI-reduce");
  MPI_Reduce(
      &send_data, &recv_data, 1, getMpiType<T>(), op, root, communicator);
  Profiler::stopInterval("MPI-reduce");
  return recv_data;
}

///////////////////////////////////////////////////////////////////////////////
// utils
///////////////////////////////////////////////////////////////////////////////

// assume everyone knows count
inline auto computeChuncks(int32_t count, int32_t stride = 1) {
  const int32_t comm_size = mpi::size();
  std::vector<int32_t> displacements(comm_size), counts(comm_size);

  const int32_t chunck_sz = count / comm_size;

  for (int32_t i = 0; i < comm_size; i++) {
    counts[i] = stride * (chunck_sz + (i < (count % comm_size)));
  }

  displacements[0] = 0;
  for (int32_t i = 1; i < comm_size; i++) {
    displacements[i] = displacements[i - 1] + counts[i - 1];
  }

  return std::pair{displacements, counts};
}

///////////////////////////////////////////////////////////////////////////////
// gather
///////////////////////////////////////////////////////////////////////////////

template <typename T>
void gather(
    const T* send_data,
    int send_count,
    T* recv_data,
    int recv_count,
    int root,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  Profiler::startInterval("MPI-gather");
  MPI_Gather(
      send_data, send_count, getMpiType<T>(), recv_data, recv_count,
      getMpiType<T>(), root, communicator);
  Profiler::stopInterval("MPI-gather");
}

template <typename T>
void gather(
    const std::vector<T>& send_data,
    std::vector<T>& recv_data,
    int root,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  int send_count = send_data.size();
  int recv_count = recv_data.size() / size();
  Profiler::startInterval("MPI-gather");
  MPI_Gather(
      send_data.data(), send_count, getMpiType<T>(), recv_data.data(),
      recv_count, getMpiType<T>(), root, communicator);
  Profiler::stopInterval("MPI-gather");
}

template <typename T>
void gatherv(
    const T* send_data,
    int send_count,
    T* recv_data,
    int* recv_count,
    int* displs,
    int root,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  Profiler::startInterval("MPI-gatherv");
  MPI_Gatherv(
      send_data, send_count, getMpiType<T>(), recv_data, recv_count, displs,
      getMpiType<T>(), root, communicator);
  Profiler::stopInterval("MPI-gatherv");
}

///////////////////////////////////////////////////////////////////////////////
// scatter
///////////////////////////////////////////////////////////////////////////////

template <typename T>
void scatter(
    const T* send_data,
    int send_count,
    T* recv_data,
    int recv_count,
    int root,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  Profiler::startInterval("MPI-scatter");
  MPI_Scatter(
      send_data, send_count, getMpiType<T>(), recv_data, recv_count,
      getMpiType<T>(), root, communicator);
  Profiler::stopInterval("MPI-scatter");
}

template <typename T>
void scatter(
    const std::vector<T>& send_data,
    std::vector<T>& recv_data,
    int root,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  int recv_count = recv_data.size();
  int send_count = send_data.size() / size();
  Profiler::startInterval("MPI-scatter");
  MPI_Scatter(
      send_data.data(), send_count, getMpiType<T>(), recv_data.data(),
      recv_count, getMpiType<T>(), root, communicator);
  Profiler::stopInterval("MPI-scatter");
}

template <typename T>
void scatterv(
    const T* send_data,
    int* send_counts,
    int* displacements,
    T* recv_data,
    int recv_count,
    int root,
    MPI_Comm mpi_comm = MPI_COMM_WORLD,
    MPI_Datatype send_t = getMpiType<T>(),
    MPI_Datatype recv_t = getMpiType<T>()) {
  Profiler::startInterval("MPI-scatterv");
  MPI_Scatterv(
      send_data, send_counts, displacements, send_t, recv_data, recv_count,
      recv_t, root, mpi_comm);
  Profiler::stopInterval("MPI-scatterv");
}

// all 2 all, v
// broadcast
// gather, v
// all gather, v
// reduce
// scatter, v
// all reduce

class MpiHandle {
 public:
  /// Singleton creation with Mpi::init(argc, argv).
  static int init(
      int& argc,
      char**& argv,
      int required = s_default_thread_required,
      int* provided = nullptr) {
    return init(&argc, &argv, required, provided);
  }
  /// Singleton creation with Mpi::init().
  static int init(
      int* argc = nullptr,
      char*** argv = nullptr,
      int required = s_default_thread_required,
      int* provided = nullptr) {
    assert(!isInitialized() && "MPI already initialized!");
    int mpi_res;
    if (required == MPI_THREAD_SINGLE) {
      mpi_res = MPI_Init(argc, argv);
    } else {
      mpi_res = MPI_Init_thread(argc, argv, required, provided);
    }
    if (mpi_res != MPI_SUCCESS) {
      std::cout << "Error during MPI_Init()!" << std::endl;
      std::exit(-1);
    }
    // Configure VTK before any VTK parallel operation.
    vutils::configureVtkThreading();
    // Initialize PETSc
    PetscCall(PetscInitialize(argc, argv, nullptr, nullptr));
    // PETSc has now loaded and initialized its BLAS backend.
    vutils::checkOpenBlasThreading();
    // initialize the Mpi singleton.
    singleton();
    return 0;
  }

 private:
  /// Default level of thread support for MPI_Init_thread.
  inline constexpr static int s_default_thread_required = MPI_THREAD_SINGLE;
  /// initialize the Mpi singleton.
  static MpiHandle& singleton() {
    static MpiHandle mpi;
    return mpi;
  }
  /// finalize MPI and PETSc.
  static int finalize() {
    if (isPetscInitialized() && !isPetscFinalized()) {
      PetscCall(PetscFinalize());
    }
    if (isInitialized() && !isFinalized()) {
      MPI_Finalize();
    }
    return 0;
  }
  /// finalize MPI.
  ~MpiHandle() { finalize(); }
  /// Prevent direct construction of objects of this class.
  MpiHandle() = default;
};

}  // namespace mpi
}  // namespace vulpes

#endif  // VULPES_UTILS_MPI_WRAPPERS_HPP_
