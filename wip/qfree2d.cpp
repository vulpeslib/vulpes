#include <Eigen/Core>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <unsupported/Eigen/CXX11/Tensor>
#include <vector>

static std::unordered_map<std::string, long long> time_map;
static std::unordered_map<std::string,
                          std::chrono::high_resolution_clock::time_point>
    start_times;

class Profiler {
 public:
#ifdef PROFILE
  // Static method to start profiling a block of code
  static void start(const std::string& label) {
    start_times[label] = std::chrono::high_resolution_clock::now();
  }

  // Static method to stop profiling and record the elapsed time
  static void stop(const std::string& label) {
    auto end_time = std::chrono::high_resolution_clock::now();
    auto start_time = start_times[label];
    long long duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             end_time - start_time)
                             .count();
    time_map[label] += duration;  // Accumulate the duration for the label
  }

  // Static method to print the accumulated times for all labels
  static void print() {
    std::cout << "Profiler results (in nanoseconds):\n";
    for (const auto& entry : time_map) {
      std::cout << "Label: " << entry.first << ", Time: " << entry.second / 1e6
                << " ms\n";
    }
  }

#else
  // If DISABLE_PROFILER is defined, these functions do nothing
  static void start(const std::string&) {}
  static void stop(const std::string&) {}
  static void print() {}
#endif
};

using Matrix = Eigen::Matrix<double, 2, -1, Eigen::RowMajor>;

struct Cell2D {
  std::vector<size_t> vertices_id;
};

struct Mesh2D {
  Matrix vertices;
  std::vector<Cell2D> cells;
};

Mesh2D generateRandomPseudoMesh(size_t n_elems, size_t n_edges) {
  Mesh2D result = {
      .vertices = Matrix(2, n_elems * n_edges),
      .cells = std::vector<Cell2D>(n_elems),
  };

  std::random_device rd;   // Random number generator
  std::mt19937 gen(rd());  // Mersenne Twister engine
  std::uniform_real_distribution<double> distrib(0.5, 2.0);

  // pre-shuffle
  // TODO: instead of shuffling should use a real mesh
  // this syntetic randomization may unrealistically
  // favour local caching of local vertices
  std::vector<size_t> permutation(n_edges * n_elems);
  std::iota(permutation.begin(), permutation.end(), 0);
#ifdef SHUFFLE
  std::shuffle(permutation.begin(), permutation.end(), gen);
#endif

  // generate elements
  for (size_t i = 0; i < n_elems; ++i) {
    double angle_sum = 0.0;
    std::vector<double> radiuses, angles;
    radiuses.push_back(distrib(gen));
    for (size_t j = 0; j < n_edges - 1; ++j) {
      radiuses.push_back(distrib(gen));
      angles.push_back(distrib(gen));
      angle_sum += angles.back();
    }
    for (auto& angle : angles) angle /= 2 * M_PI * angle_sum;

    // dummy for loop
    angles.push_back(0.0);

    double angle_cum_sum = distrib(gen) / M_PI;
    for (size_t j = 0; j < n_edges; ++j) {
      size_t idx = permutation[i * n_edges + j];
      result.vertices(0, idx) = std::cos(angle_cum_sum) * radiuses[j];
      result.vertices(1, idx) = std::sin(angle_cum_sum) * radiuses[j];
      angle_cum_sum += angles[j];
      result.cells[i].vertices_id.push_back(idx);
    }
  }

  return result;
}

// TODO: use correct memory alignement
using AreaIntegral = Eigen::MatrixXd;
using EdgeIntegral = Eigen::Tensor<double, 3>;

// TODO: constexpr on `deg` with loop-unroll saves another 10% in computational
// cost
std::pair<AreaIntegral, EdgeIntegral> quadratureFree2D(const Mesh2D& mesh,
                                                       size_t cell_id,
                                                       size_t deg) {
  long int m = mesh.cells[cell_id].vertices_id.size();
  AreaIntegral AI(deg + 1, deg + 1);
  EdgeIntegral EI(deg + 1, deg + 1, m);

  constexpr double d = 2.0;

  // worst case, this is an overhead of 1/5 of the cost of vertex-load
  // if vertexes are already sequentials
  // best case, this has a reduction 2/5 cost of vertex-load
  // if vertexes are randomly shuffled, but with an overhead of 1/5
#ifdef LOCAL_VERTEX_CACHE
  Profiler::start("vertex-caching");
  Matrix local_verts(2, m + 1);
  for (long int vi = 0; vi < m; ++vi) {
    size_t vid = mesh.cells[cell_id].vertices_id[vi];
    local_verts(0, vi) = mesh.vertices(0, vid);
    local_verts(1, vi) = mesh.vertices(1, vid);
  }
  const size_t vi0 = mesh.cells[cell_id].vertices_id[0];
  local_verts(0, m) = mesh.vertices(0, vi0);
  local_verts(1, m) = mesh.vertices(1, vi0);
#endif
  Profiler::stop("vertex-caching");
  // this outside the loop makes a significant difference
  std::vector<std::array<double, 2>> vxy(deg + 1);
  for (long int vi = 0; vi < m; ++vi) {
    Profiler::start("vertex-load");
#ifdef LOCAL_VERTEX_CACHE
    const double x1 = local_verts(0, vi);
    const double y1 = local_verts(1, vi);
    const double x2 = local_verts(0, vi + 1);
    const double y2 = local_verts(0, vi + 1);
#else
    const size_t vertex_id1 = mesh.cells[cell_id].vertices_id[vi];
    const double x1 = mesh.vertices(0, vertex_id1);
    const double y1 = mesh.vertices(1, vertex_id1);
    const size_t vertex_id2 = mesh.cells[cell_id].vertices_id[(vi + 1) % m];
    const double x2 = mesh.vertices(0, vertex_id2);
    const double y2 = mesh.vertices(1, vertex_id2);
#endif
    Profiler::stop("vertex-load");

    Profiler::start("dij-bi-compute");
    const double y2y1 = y2 - y1;
    const double x1x2 = x1 - x2;
    const double dij = std::sqrt(y2y1 * y2y1 + x1x2 * x1x2);
    const double bi = (y2y1 * x1 + x1x2 * y1) / dij;
    Profiler::stop("dij-bi-compute");

    Profiler::start("EI-AI-compute");
    EI(0, 0, vi) = dij / (d - 1);
    AI(0, 0) = EI(0, 0, vi) / 2.0;

    vxy[0] = {{x2, y2}};
    for (size_t k = 1; k < deg + 1; ++k) {
      vxy[k] = {{vxy[k - 1][0] * x2, vxy[k - 1][1] * y2}};
      const double k1 = k - 1;
      const double den1 = k + 1;
      EI(k, 0, vi) = (dij * vxy[k - 1][0] + x1 * k1 * EI(k - 1, 0, vi)) / den1;
      EI(0, k, vi) = (dij * vxy[k - 1][1] + y1 * k1 * EI(0, k - 1, vi)) / den1;
      const double den = k + 2;
      AI(k, 0) += bi * EI(k, 0, vi) / den;
      AI(0, k) += bi * EI(0, k, vi) / den;
    }

    for (size_t i = 1; i < deg + 1; ++i) {
      for (size_t j = 1; j < deg + 1; ++j) {
        size_t ij = i + j;
        EI(i, j, vi) = (dij * vxy[i - 1][0] * vxy[j - 1][1] +
                        x1 * i * EI(i - 1, j, vi) + y1 * j * EI(i, j - 1, vi)) /
                       (1 + ij);
        AI(i, j) += bi * EI(i, j, vi) / (2 + ij);
      }
    }
    Profiler::stop("EI-AI-compute");
  }

  return {AI, EI};
}

int main() {
  constexpr size_t MAX_N_elems = 100000;

  volatile double x;

#ifdef SHUFFLE
  std::cout << "SHUFFLE:1" << std::endl;
#else
  std::cout << "SHUFFLE:0" << std::endl;
#endif

#ifdef PROFILE
  std::cout << "PROFILE:1" << std::endl;
#else
  std::cout << "PROFILE:0" << std::endl;
#endif

#ifdef LOCAL_VERTEX_CACHE
  std::cout << "LOCAL_VERTEX_CACHE:1" << std::endl;
#else
  std::cout << "LOCAL_VERTEX_CACHE:0" << std::endl;
#endif

  size_t total_run_time = 0;
  for (size_t N_elems : {MAX_N_elems / 100, MAX_N_elems}) {
    for (size_t n_edges : {3, 4, 6, 8, 12}) {
      Mesh2D mesh = generateRandomPseudoMesh(N_elems, n_edges);
      for (size_t deg = 1; deg < 8; ++deg) {
        const auto t0 = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < (MAX_N_elems / N_elems); ++i) {
          for (size_t e = 0; e < N_elems; ++e) {
            auto II = quadratureFree2D(mesh, e, deg);
            x += II.first.coeff(rand() % deg, rand() % deg);
            x += II.second.coeff(rand() % deg, rand() % deg,
                                 (int)(rand() % n_edges));
          }
        }
        const auto t1 = std::chrono::high_resolution_clock::now();
        const auto dt =
            std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0)
                .count();
        std::cout << dt << " " << std::flush;
        total_run_time += dt;
      }
      std::cout << std::endl;
    }
    std::cout << std::endl;
    std::cout << std::endl;
    std::cout << std::endl;
  }
  std::cout << x << std::endl;
  std::cout << "Total runtime: " << total_run_time << std::endl;
  Profiler::print();
  return 0;
}