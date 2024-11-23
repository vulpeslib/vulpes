#include <vector>
#include <array>
#include <iostream>

#include <iostream>
#include <array>

template <typename Func>
void cartesian_product_impl(Func&& func) {
  func();
}

// Recursive case: Process the first array and recurse on the rest
template <typename Func, typename First, typename... Rest>
void cartesian_product_impl(Func&& func, const First& first,
                            const Rest&... rest) {
  constexpr std::size_t N = std::extent_v<First>; // Determine the size of the array at compile-time
  for (std::size_t i = 0; i < N; ++i) {
    // Recurse with the remaining arrays
    cartesian_product_impl([&](const auto&... args) { func(i, args...); },
                           rest...);
  }
}

int main() {
  constexpr std::array<int, 3> a = {1, 2, 3};
  constexpr std::array<int, 2> b = {4, 5};
  constexpr std::array<int, 2> c = {6, 7};

  cartesian_product_impl(
      [&](auto i, auto j, auto k) {
        std::cout << "(" << a[i] << ", " << b[j] << ", " << c[k] << ")\n";
      },
      a, b, c);

  return 0;
}
