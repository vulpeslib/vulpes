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
// Author: Francesco Rosnati <francesco.rosnati@polimi.it>

#ifndef VULPES_UTILS_MPI_WRAPPERS_HPP_
#define VULPES_UTILS_MPI_WRAPPERS_HPP_

#include <mpi.h>
#include <petsc.h>

#include <cassert>
#include <iostream>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/utils/threading.hpp"

namespace vulpes {
namespace mpi {

/// Default MPI message tag used by all wrappers in this file.
static inline constexpr int s_default_tag = 0;

/**
 * @brief Map a C++ arithmetic type to its corresponding MPI_Datatype.
 * @tparam T Arithmetic type to map (must be one of the supported built-in
 *         integer/floating-point types).
 * @return The MPI_Datatype corresponding to `T`.
 */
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

/**
 * @brief Send `count` contiguous values of type T to a destination rank.
 * @tparam T Element type (must be supported by getMpiType).
 * @param data Pointer to the first element to send.
 * @param count Number of elements to send.
 * @param destination Rank of the receiving process.
 * @param communicator MPI communicator to use.
 */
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

/**
 * @brief Send a single value of type T to a destination rank.
 * @tparam T Value type (must be supported by getMpiType).
 * @param data The value to send.
 * @param destination Rank of the receiving process.
 * @param communicator MPI communicator to use.
 */
template <typename T>
void send(
    const T& data, int destination, MPI_Comm communicator = MPI_COMM_WORLD) {
  Profiler::startInterval("MPI-send");
  MPI_Send(&data, 1, getMpiType<T>(), destination, s_default_tag, communicator);
  Profiler::stopInterval("MPI-send");
}

/**
 * @brief Send a std::vector<T>, prefixed with its size.
 * @tparam T Element type (must be supported by getMpiType).
 * @param data The vector to send.
 * @param destination Rank of the receiving process.
 * @param communicator MPI communicator to use.
 */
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

/**
 * @brief Send a std::string, prefixed with its size.
 * @param data The string to send.
 * @param destination Rank of the receiving process.
 * @param communicator MPI communicator to use.
 */
inline void send(
    const std::string& data,
    int destination,
    MPI_Comm communicator = MPI_COMM_WORLD) {
  const std::size_t count = data.size();
  Profiler::startInterval("MPI-send");
  MPI_Send(
      &count, 1, getMpiType<std::size_t>(), destination, s_default_tag,
      communicator);
  MPI_Send(
      data.data(), count, getMpiType<char>(), destination, s_default_tag,
      communicator);
  Profiler::stopInterval("MPI-send");
}

/**
 * @brief Send a std::vector<std::array<T, N>>, prefixed with its size.
 * @tparam T Element type (must be supported by getMpiType).
 * @tparam N Length of each array.
 * @param data The vector of fixed-size arrays to send.
 * @param destination Rank of the receiving process.
 * @param communicator MPI communicator to use.
 */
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

/**
 * @brief Send a std::vector of fixed-size Eigen matrices, prefixed with its
 *        size.
 * @tparam T Scalar type of the matrices (must be supported by getMpiType).
 * @tparam N Compile-time number of rows.
 * @tparam M Compile-time number of columns.
 * @tparam Options Eigen storage options.
 * @param data The vector of matrices to send.
 * @param destination Rank of the receiving process.
 * @param communicator MPI communicator to use.
 */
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

/**
 * @brief Send a CrsMap by sending its data and indices in sequence.
 * @tparam DataType Element type stored in the map.
 * @tparam IndexType Index type used by the map.
 * @tparam RowSize Compile-time row size of the map (dynamic if `-1`).
 * @param map The CrsMap to send.
 * @param destination Rank of the receiving process.
 * @param communicator MPI communicator to use.
 */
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

/**
 * @brief Receive `count` contiguous values of type T from a source rank.
 * @tparam T Element type (must be supported by getMpiType).
 * @param data Pointer to the buffer to receive into (must hold `count`
 *        elements).
 * @param count Number of elements to receive.
 * @param source Rank of the sending process.
 * @param communicator MPI communicator to use.
 * @param status Optional MPI_Status to fill in.
 */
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

/**
 * @brief Receive a single value of type T from a source rank.
 * @tparam T Value type (must be supported by getMpiType).
 * @param source Rank of the sending process.
 * @param communicator MPI communicator to use.
 * @param status Optional MPI_Status to fill in.
 * @return The received value.
 */
template <typename T>
T recv(
    int source,
    MPI_Comm communicator = MPI_COMM_WORLD,
    MPI_Status* status = MPI_STATUS_IGNORE) {
  T data;
  recv(&data, 1, source, communicator, status);
  return data;
}

/**
 * @brief Receive a std::vector<T> previously sent with send(), resizing
 *        `data` to the transmitted size.
 * @tparam T Element type (must be supported by getMpiType).
 * @param data Vector to receive into; resized to match the sender's size.
 * @param source Rank of the sending process.
 * @param communicator MPI communicator to use.
 * @param status Optional MPI_Status to fill in.
 */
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

/**
 * @brief Receive a std::string previously sent with send(), resizing
 *        `data` to the transmitted size.
 * @param data String to receive into; resized to match the sender's size.
 * @param source Rank of the sending process.
 * @param communicator MPI communicator to use.
 * @param status Optional MPI_Status to fill in.
 */
inline void recv(
    std::string& data,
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
      data.data(), count, getMpiType<char>(), source, s_default_tag,
      communicator, status);
  Profiler::stopInterval("MPI-recv");
}

/**
 * @brief Receive a std::vector<std::array<T, N>> previously sent with
 *        send(), resizing `data` to the transmitted size.
 * @tparam T Element type (must be supported by getMpiType).
 * @tparam N Length of each array.
 * @param data Vector to receive into; resized to match the sender's size.
 * @param source Rank of the sending process.
 * @param communicator MPI communicator to use.
 * @param status Optional MPI_Status to fill in.
 */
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

/**
 * @brief Receive a std::vector of fixed-size Eigen matrices previously sent
 *        with send(), resizing `data` to the transmitted size.
 * @tparam T Scalar type of the matrices (must be supported by getMpiType).
 * @tparam N Compile-time number of rows.
 * @tparam M Compile-time number of columns.
 * @tparam Options Eigen storage options.
 * @param data Vector to receive into; resized to match the sender's size.
 * @param source Rank of the sending process.
 * @param communicator MPI communicator to use.
 * @param status Optional MPI_Status to fill in.
 */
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

/**
 * @brief Receive a CrsMap by receiving its data and indices in sequence.
 * @tparam DataType Element type stored in the map.
 * @tparam IndexType Index type used by the map.
 * @tparam RowSize Compile-time row size of the map (dynamic if `-1`).
 * @param map The CrsMap to receive into.
 * @param source Rank of the sending process.
 * @param communicator MPI communicator to use.
 * @param status Optional MPI_Status to fill in.
 */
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

/**
 * @brief Broadcast `count` contiguous values of type T from `root`.
 * @tparam T Element type (must be supported by getMpiType).
 * @param data Buffer to broadcast from (root) / into (other ranks).
 * @param count Number of elements to broadcast.
 * @param root Rank broadcasting the data.
 * @param communicator MPI communicator to use.
 */
template <typename T>
void bcast(
    T* data, int count, int root, MPI_Comm communicator = MPI_COMM_WORLD) {
  Profiler::startInterval("MPI-bcast");
  MPI_Bcast(data, count, getMpiType<T>(), root, communicator);
  Profiler::stopInterval("MPI-bcast");
}

/**
 * @brief Broadcast a single value of type T from `root`.
 * @tparam T Value type (must be supported by getMpiType).
 * @param data Value to broadcast from (root) / into (other ranks).
 * @param root Rank broadcasting the data.
 * @param communicator MPI communicator to use.
 */
template <typename T>
void bcast(T& data, int root, MPI_Comm communicator = MPI_COMM_WORLD) {
  bcast(&data, 1, root, communicator);
}

/**
 * @brief Broadcast a std::vector<T> from `root`, resizing `data` on the
 *        other ranks to match the root's size.
 * @tparam T Element type (must be supported by getMpiType).
 * @param data Vector to broadcast from (root) / resize and fill (other
 *        ranks).
 * @param root Rank broadcasting the data.
 * @param communicator MPI communicator to use.
 */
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

/**
 * @brief Broadcast a std::string from `root`, resizing `data` on the other
 *        ranks to match the root's size.
 * @param data String to broadcast from (root) / resize and fill (other ranks).
 * @param root Rank broadcasting the data.
 * @param communicator MPI communicator to use.
 */
inline void bcast(
    std::string& data, int root, MPI_Comm communicator = MPI_COMM_WORLD) {
  std::size_t count = data.size();

  Profiler::startInterval("MPI-bcast");

  MPI_Bcast(&count, 1, getMpiType<std::size_t>(), root, communicator);
  data.resize(count);
  MPI_Bcast(data.data(), count, getMpiType<char>(), root, communicator);

  Profiler::stopInterval("MPI-bcast");
}

/**
 * @brief Broadcast a dynamically-sized Eigen matrix from `root`, resizing
 *        `data` on the other ranks to match the root's shape.
 * @tparam T Scalar type of the matrix (must be supported by getMpiType).
 * @tparam N Compile-time number of rows.
 * @tparam M Compile-time number of columns.
 * @tparam Options Eigen storage options.
 * @param data Matrix to broadcast from (root) / resize and fill (other
 *        ranks).
 * @param root Rank broadcasting the data.
 * @param communicator MPI communicator to use.
 */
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

/**
 * @brief Reduce `count` contiguous values of type T onto `root`.
 * @tparam T Element type (must be supported by getMpiType).
 * @param send_data Buffer of values to reduce, one per process.
 * @param recv_data Buffer receiving the reduced result (valid on `root`
 *        only).
 * @param count Number of elements to reduce.
 * @param op MPI reduction operator (e.g. MPI_SUM).
 * @param root Rank receiving the reduced result.
 * @param communicator MPI communicator to use.
 */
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

/**
 * @brief Reduce a single value of type T onto `root`.
 * @tparam T Value type (must be supported by getMpiType).
 * @param send_data This process's contribution to the reduction.
 * @param op MPI reduction operator (e.g. MPI_SUM).
 * @param root Rank receiving the reduced result.
 * @param communicator MPI communicator to use.
 * @return The reduced result on `root`; unspecified on other ranks.
 */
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

/**
 * @brief Split `count` elements into near-equal contiguous chunks, one per
 *        rank in the current communicator.
 * @param count Total number of elements to split (assumed known identically
 *        by every rank).
 * @param stride Number of scalars per element (e.g. vector component
 *        count).
 * @return A pair {displacements, counts}, both of size `mpi::size()`,
 *         giving each rank's chunk offset and length (already multiplied by
 *         `stride`), suitable for MPI_*v calls.
 */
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

/**
 * @brief Gather `send_count` contiguous values of type T from every rank
 *        into `recv_data` on `root`.
 * @tparam T Element type (must be supported by getMpiType).
 * @param send_data This rank's contribution.
 * @param send_count Number of elements this rank sends.
 * @param recv_data Buffer receiving the concatenated results (valid on
 *        `root` only), must hold `send_count * mpi::size()` elements.
 * @param recv_count Number of elements to receive from each rank.
 * @param root Rank receiving the gathered data.
 * @param communicator MPI communicator to use.
 */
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

/**
 * @brief Gather a std::vector<T> of equal size from every rank into
 *        `recv_data` on `root`.
 * @tparam T Element type (must be supported by getMpiType).
 * @param send_data This rank's contribution.
 * @param recv_data Buffer receiving the concatenated results (valid on
 *        `root` only); its pre-existing size determines the per-rank chunk
 *        size (`recv_data.size() / mpi::size()`).
 * @param root Rank receiving the gathered data.
 * @param communicator MPI communicator to use.
 */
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

/**
 * @brief Gather variable-length contiguous values of type T from every rank
 *        into `recv_data` on `root`.
 * @tparam T Element type (must be supported by getMpiType).
 * @param send_data This rank's contribution.
 * @param send_count Number of elements this rank sends.
 * @param recv_data Buffer receiving the concatenated results (valid on
 *        `root` only).
 * @param recv_count Per-rank element counts (valid on `root` only).
 * @param displs Per-rank offsets into `recv_data` (valid on `root` only).
 * @param root Rank receiving the gathered data.
 * @param communicator MPI communicator to use.
 */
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

/**
 * @brief Scatter `recv_count` contiguous values of type T from `root` to
 *        every rank.
 * @tparam T Element type (must be supported by getMpiType).
 * @param send_data Buffer on `root` holding `recv_count * mpi::size()`
 *        elements to distribute (unused on other ranks).
 * @param send_count Number of elements `root` sends to each rank.
 * @param recv_data Buffer receiving this rank's chunk.
 * @param recv_count Number of elements this rank receives.
 * @param root Rank distributing the data.
 * @param communicator MPI communicator to use.
 */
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

/**
 * @brief Scatter a std::vector<T> from `root` into equal-size chunks on
 *        every rank.
 * @tparam T Element type (must be supported by getMpiType).
 * @param send_data Vector on `root` to distribute (unused on other ranks);
 *        its size must be a multiple of `mpi::size()`.
 * @param recv_data Buffer receiving this rank's chunk; its pre-existing
 *        size determines the chunk length.
 * @param root Rank distributing the data.
 * @param communicator MPI communicator to use.
 */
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

/**
 * @brief Scatter variable-length contiguous values of type T from `root` to
 *        every rank.
 * @tparam T Element type (must be supported by getMpiType).
 * @param send_data Buffer on `root` holding the data to distribute (unused
 *        on other ranks).
 * @param send_counts Per-rank element counts (valid on `root` only).
 * @param displacements Per-rank offsets into `send_data` (valid on `root`
 *        only).
 * @param recv_data Buffer receiving this rank's chunk.
 * @param recv_count Number of elements this rank receives.
 * @param root Rank distributing the data.
 * @param mpi_comm MPI communicator to use.
 * @param send_t MPI datatype of the sent elements.
 * @param recv_t MPI datatype of the received elements.
 */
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
