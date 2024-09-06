
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <chrono>
#include <concepts>
#include <iostream>
#include <stdfloat>

template <typename T>
concept arithmetic = std::is_arithmetic_v<T>;

template <arithmetic T, size_t dim>
class Point : public Eigen::Array<T, dim, 1> {
 public:
  using Eigen::Array<T, dim, 1>::Array;

  Point(std::initializer_list<T> list) : Eigen::Array<T, dim, 1>() {
    for (size_t i = 0; i < dim; i++) {
      this->coeffRef(i) = *(list.begin() + i);
    }
  }
};

int main() {
  Point<double, 4> point1({1, 2, 3, 4});
  Point<double, 4> point2({5, 6, 7, 8});
  Point<double, 4> p = point1 * 3.0 + point1 * point2;

  std::cout << sizeof(Point<double, 4>) << std::endl;

  std::cout << p << std::endl;

  std::float128_t a = 1.0;

  using Matrix = Eigen::Matrix<double, 3, 3>;
  const Matrix X = Matrix::Random();
  const Matrix A = X + X.transpose();
  Eigen::SelfAdjointEigenSolver<Matrix> es;

  const auto t0 = std::chrono::high_resolution_clock::now();
  for(int i = 0; i < 100000; i++)
    es.compute(A);
  const auto t1 = std::chrono::high_resolution_clock::now();
  const auto elapsed_seconds =
      std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
  std::cout << "Time elapsed: " << elapsed_seconds << " ms" << std::endl;
  std::cout << "The eigenvalues of A are:\n" << es.eigenvalues() << std::endl;

  const auto t2 = std::chrono::high_resolution_clock::now();
  for(int i = 0; i < 100000; i++)
    es.computeDirect(A);
  const auto t3 = std::chrono::high_resolution_clock::now();
  const auto elapsed_seconds_direct =
      std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count();
  std::cout << "Time elapsed: " << elapsed_seconds_direct << " ms" << std::endl;
  std::cout << "The eigenvalues of A are:\n" << es.eigenvalues() << std::endl;

  return 0;
}