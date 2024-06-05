#include <array>
#include <concepts>
#include <iostream>
#include <vector>

template <typename Derived, size_t Dim, size_t Order, typename FloatSrc,
          std::floating_point FloatDst>
class S {
 public:
  static S& getInstance() {
    // Guaranteed to be destroyed. Instantiated on first use.
    static S instance;
    return instance;
  }

  using Point = std::array<FloatDts, Dim>;
  //const std::vector<Point<dim>> &getPoints() const {
  //const std::vector<FloatDts> &getWeigths() const {

  void interface() {
    implementation();
  }

 private:
  S() {}

  void implementation() {
    static_cast<Derived*>(this)->implementation();
  }

 public:
  S(S const&) = delete;
  void operator=(S const&) = delete;
};

template<size_t Dim, size_t Order, typename FloatSrc, std::floating_point FloatDst>
class SImpl : public S<SImpl<Dim, FloatSrc, FloatDst>, Dim, Order, FloatSrc, FloatDst> {
 public:
  void implementation() {
    std::cout << "Implementation" << std::endl;
  }
};


int main() {
  auto& s = SImpl<3, float, double>::getInstance();
  s.interface();
  return 0;
}