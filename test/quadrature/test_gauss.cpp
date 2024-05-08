#include <gtest/gtest.h>

#include <stdfloat>
#include <array>

#include <vulpes/quadrature/gauss.hpp>


namespace vulpes {
  namespace quadrature {
    namespace internal {
      template<std::floating_point T>
      std::array<T, 3> HardcodedEvaluateLegendre(T x, size_t degree) {
        // values taken from https://en.wikipedia.org/wiki/Legendre_polynomials
        switch (degree) {
          case 0:
            return {1.0, 0.0, 0.0};
          case 1:
            return {x, 1.0, 0.0};
          case 2:
            return {T(0.5) * (T(3.0) * x * x - T(1.0)), T(3.0) * x, 3.0};
          case 3:
            return {T(0.5) * (T(5.0) * x * x * x - T(3.0) * x), T(7.5) * x * x - T(1.5), T(15.0) * x};
          case 4:
            return {T(0.125) * (T(35.0) * x * x * x * x - T(30.0) * x * x + T(3.0)), T(2.5) * (T(7.0) * x * x * x - T(3.0) * x), T(52.5) * x * x - T(7.5)};
          default:
            throw std::invalid_argument("Invalid degree");
        }
      }
    }


    // helper function to check floating point numbers relatively near each other
    template<std::floating_point T>
    ::testing::AssertionResult GeneralFloatingRelativeNear(T a, T b) {
      constexpr auto tol = 20 * std::numeric_limits<T>::epsilon();
      const auto magnitude = std::max(std::abs(a), std::abs(b));
      const auto diff = std::abs(a - b);
      if (diff <= magnitude * tol) {
        return ::testing::AssertionSuccess();
      } else {
        return ::testing::AssertionFailure() << "Relative difference is " << double(diff) << " which is greater than " << double(magnitude * tol) << " for lhs = " << double(a) << " and rhs = " << double(b);
      }
    } 

    // boilerplate for Typed Tests
    // see: https://github.com/google/googletest/blob/main/docs/advanced.md#typed-tests
    template <typename T>
    class TypedFloatingTest : public testing::Test {
    public:
      using FloatingType = T;
    };

    using EvaluationTypes = ::testing::Types<float, double, long double, std::float128_t>;
    TYPED_TEST_SUITE(TypedFloatingTest, EvaluationTypes);

    // actual tests
    TYPED_TEST(TypedFloatingTest, CheckLegendreEvaluation) {
      using T = typename TestFixture::FloatingType;
      constexpr T TOL = 10 * std::numeric_limits<T>::epsilon();

      for(size_t degree = 0; degree < 5; ++degree) {
        for(T x = -2.0; x <= 2.0; x += 0.1) {
          // functions to test
          const auto p_ = EvaluateLegendre<T>(x, degree);
          const auto [p__, dp__] = EvaluateLegendreDer<T>(x, degree);
          const auto [p___, dp___, ddp___] = EvaluateLegendreDer2<T>(x, degree);
          // reference values
          const auto [p, dp, ddp] = internal::HardcodedEvaluateLegendre<T>(x, degree);

          EXPECT_TRUE(GeneralFloatingRelativeNear(p  , p_    )) << "EvaluateLegendre:     x = " << double(x);
          EXPECT_TRUE(GeneralFloatingRelativeNear(p  , p__   )) << "EvaluateLegendreDer:  x = " << double(x);
          EXPECT_TRUE(GeneralFloatingRelativeNear(p  , p___  )) << "EvaluateLegendreDer2: x = " << double(x);
          EXPECT_TRUE(GeneralFloatingRelativeNear(dp , dp__  )) << "EvaluateLegendreDer:  x = " << double(x);
          EXPECT_TRUE(GeneralFloatingRelativeNear(dp , dp___ )) << "EvaluateLegendreDer2: x = " << double(x);
          EXPECT_TRUE(GeneralFloatingRelativeNear(ddp, ddp___)) << "EvaluateLegendreDer2: x = " << double(x);
        }
      }
    }
  }
}