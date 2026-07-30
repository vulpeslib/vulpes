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

#include "vulpes/utils/threading.hpp"

#include <dlfcn.h>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include <vtkSMPTools.h>

#include "vulpes/utils/pcout.hpp"

namespace vulpes {
namespace vutils {

namespace {

struct ThreadSetting {
  int num_threads;
  bool is_set;
  bool is_valid;
};

bool parseThreadCount(const char* value_string, int& value) {
  char* end = nullptr;
  errno = 0;
  const int64_t parsed_value = std::strtoll(value_string, &end, 10);
  if (0 != errno || end == value_string || '\0' != *end || 0 >= parsed_value ||
      std::numeric_limits<int>::max() < parsed_value) {
    return false;
  }
  value = static_cast<int>(parsed_value);
  return true;
}

ThreadSetting readOmpThreadBudget(bool emit_warning) {
  const char* omp_num_threads = std::getenv("OMP_NUM_THREADS");
  if (nullptr == omp_num_threads) {
    if (emit_warning) {
      pcout.level(LogLevel::INFO)
          << "WARNING: OMP_NUM_THREADS is not set.\n"
             "  Set it before launching to choose the VTK/OpenMP thread "
             "budget, e.g.:\n"
             "    env OMP_NUM_THREADS=<N> ./<program>\n"
             "  or, in the current shell:\n"
             "    export OMP_NUM_THREADS=<N>\n"
             "\n"
             "  Vulpes is falling back to one thread per process for VTK.\n"
          << std::endl;
    }
    return {1, false, false};
  }
  int num_threads = 0;
  if (!parseThreadCount(omp_num_threads, num_threads)) {
    if (emit_warning) {
      pcout.level(LogLevel::INFO)
          << "WARNING: OMP_NUM_THREADS=\"" << omp_num_threads
          << "\" is not a valid positive integer. Vulpes is falling back to "
             "one thread per process for VTK."
          << std::endl;
    }
    return {1, true, false};
  }
  return {num_threads, true, true};
}

ThreadSetting readOpenBlasThreadBudget() {
  const char* openblas_num_threads = std::getenv("OPENBLAS_NUM_THREADS");
  if (nullptr == openblas_num_threads) {
    return {0, false, false};
  }
  int num_threads = 0;
  if (!parseThreadCount(openblas_num_threads, num_threads)) {
    pcout.level(LogLevel::INFO)
        << "WARNING: OPENBLAS_NUM_THREADS=\"" << openblas_num_threads
        << "\" is not a valid positive integer. Vulpes cannot determine "
           "the intended OpenBLAS thread budget."
        << std::endl;
    return {0, true, false};
  }
  return {num_threads, true, true};
}

void checkOpenBlasThreadingImpl(
    const ThreadSetting& omp_thread_budget,
    const ThreadSetting& openblas_thread_budget) {
  // OpenBLAS is expected to be linked transitively through PETSc.
  void* handle = dlopen("libopenblas.so.0", RTLD_NOW | RTLD_NOLOAD);
  if (nullptr == handle) {
    pcout.level(LogLevel::INFO)
        << "WARNING: Vulpes could not find the expected OpenBLAS library "
           "\"libopenblas.so.0\" in the current process. PETSc may have "
           "been built with a different BLAS implementation, or OpenBLAS "
           "may be loaded under a different name. Vulpes could not verify "
           "the BLAS thread count."
        << std::endl;
    return;
  }
  auto get_num_threads =
      reinterpret_cast<int (*)()>(dlsym(handle, "openblas_get_num_threads"));
  if (nullptr == get_num_threads) {
    pcout.level(LogLevel::INFO)
        << "WARNING: OpenBLAS was found, but Vulpes could not access "
           "openblas_get_num_threads(). Vulpes could not verify the "
           "OpenBLAS thread count."
        << std::endl;
    dlclose(handle);
    return;
  }
  const int current_num_threads = get_num_threads();
  if (openblas_thread_budget.is_valid) {
    if (openblas_thread_budget.num_threads != current_num_threads) {
      pcout.level(LogLevel::INFO)
          << "WARNING: OPENBLAS_NUM_THREADS is set to "
          << openblas_thread_budget.num_threads
          << ", but OpenBLAS reports that it will use " << current_num_threads
          << " threads. Check that OPENBLAS_NUM_THREADS is set before "
             "launching the program and that the active OpenBLAS build "
             "supports this setting."
          << std::endl;
    }

    dlclose(handle);
    return;
  }
  if (openblas_thread_budget.is_set) {
    // OPENBLAS_NUM_THREADS was present but invalid. Its warning was already
    // printed, and no intended OpenBLAS thread budget can be inferred.
    dlclose(handle);
    return;
  }
  if (omp_thread_budget.is_valid) {
    if (omp_thread_budget.num_threads != current_num_threads) {
      pcout.level(LogLevel::INFO)
          << "WARNING: OpenBLAS is configured to use " << current_num_threads
          << " threads, while OMP_NUM_THREADS is set to "
          << omp_thread_budget.num_threads
          << ". OpenBLAS may have been compiled with pthreads and may not "
             "follow OMP_NUM_THREADS. Set OPENBLAS_NUM_THREADS="
          << omp_thread_budget.num_threads
          << " before launching the program if OpenBLAS should use the same "
             "thread budget."
          << std::endl;
    }
    dlclose(handle);
    return;
  }
  pcout.level(LogLevel::INFO)
      << "=====================================================\n"
         "WARNING: neither OPENBLAS_NUM_THREADS nor OMP_NUM_THREADS is "
         "set.\n"
         "  OpenBLAS's thread count is NOT controlled by Vulpes here and "
         "is UNPREDICTABLE:\n it currently reports "
      << current_num_threads
      << " threads, chosen by OpenBLAS itself (commonly all visible "
         "cores). \n  -- unrelated to the one-thread VTK fallback reported "
         "above.\n"
         "  Set OPENBLAS_NUM_THREADS explicitly before launching to fix "
         "the BLAS thread budget.\n"
         "=====================================================\n"
      << std::endl;
  dlclose(handle);
}

}  // namespace

void configureVtkThreading() {
  const ThreadSetting omp_thread_budget = readOmpThreadBudget(true);
  vtkSMPTools::Initialize(omp_thread_budget.num_threads);
}

void checkOpenBlasThreading() {
  // OMP warnings were already produced during VTK configuration.
  const ThreadSetting omp_thread_budget = readOmpThreadBudget(false);
  const ThreadSetting openblas_thread_budget = readOpenBlasThreadBudget();

  checkOpenBlasThreadingImpl(omp_thread_budget, openblas_thread_budget);
}

}  // namespace vutils
}  // namespace vulpes
