#include <gmpxx.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <vector>

using std::size_t;

template <typename T>
class Polynomial {
 private:
  std::vector<T> m_coefficients;

  // Remove leading zeros from the coefficients vector
  void trim() {
    while (m_coefficients.size() > 1 && m_coefficients.back() == T(0)) {
      m_coefficients.pop_back();
    }
  }

 public:
  // Constructors
  Polynomial() : m_coefficients{0} {}

  Polynomial(const std::vector<T>& coeffs) : m_coefficients(coeffs) { trim(); }

  // Degree of the polynomial
  size_t degree() const { return m_coefficients.size() - 1; }

  // Coefficient access (read-only)
  T operator[](size_t i) const {
    return (i < m_coefficients.size()) * m_coefficients[i];
  }

  // Derivative of the polynomial
  Polynomial<T> derivative() const {
    Polynomial<T> der_poly = *this;
    der_poly.derivative_();
    return der_poly;
  }

  // Derivative of the polynomial in place
  void derivative_() {
    if (m_coefficients.size() == 0) {
      return;
    }
    if (m_coefficients.size() == 1) {
      m_coefficients[0] = T(0);
      return;
    }
    for (size_t i = 1; i < m_coefficients.size(); ++i) {
      m_coefficients[i - 1] = m_coefficients[i] * T(i);
    }
    m_coefficients.resize(m_coefficients.size() - 1);
  }

  // Integral of the polynomial
  Polynomial<T> integrate(const T& left, const T& right) const {
    const auto primitive_ = primitive();
    return primitive_.evaluate(right) - primitive_.evaluate(left);
  }

  // Primitive of the polynomial
  Polynomial<T> primitive(const T& c = T(0)) {
    Polynomial<T> prim_poly = *this;
    prim_poly.primitive_(c);
    return prim_poly;
  }

  // Primitive of the polynomial in place
  void primitive_(const T& ordinate = T(0), const T& target_value = T(0)) {
    static_assert(!std::is_integral<T>::value,
                  "Primitive is not well defined for integral point types");
    m_coefficients.push_back(m_coefficients.back() / m_coefficients.size());
    for (size_t i = m_coefficients.size() - 2; i > 0; --i) {
      m_coefficients[i] = m_coefficients[i - 1] / T(i);
    }
    const auto ordinate_value = ordinate == T(0) ? T(0) : evaluate(ordinate);
    m_coefficients[0] = target_value - ordinate_value;
  }

  // Evaluate the polynomial at a given point using Horner's method
  T evaluate(const T& x) const {
    T result = m_coefficients.back();
    for (size_t i = m_coefficients.size() - 2; i > 0; --i) {
      result = result * x + m_coefficients[i];
    }
    result = result * x + m_coefficients[0];
    return result;
  }

  // Substitution of the polynomial
  Polynomial<T> substitute(const Polynomial<T>& poly) const {
    Polynomial<T> result({m_coefficients.back()});
    for (size_t i = m_coefficients.size() - 2; i > 0; --i) {
      result = result * poly + m_coefficients[i];
    }
    result = result * poly + m_coefficients[0];
    return result;
  }

  // Convert the polynomial underling type to another type
  template <typename U>
  Polynomial<U> to() const {
    std::vector<U> new_coefficients;
    for (const auto& coef : m_coefficients) {
      new_coefficients.push_back(U(coef));
    }
    return Polynomial<U>(new_coefficients);
  }

  // Addition assignment operator
  Polynomial<T>& operator+=(const Polynomial<T>& other) {
    if (other.m_coefficients.size() > m_coefficients.size()) {
      m_coefficients.resize(other.m_coefficients.size(), T(0));
    }

    for (size_t i = 0; i < other.m_coefficients.size(); ++i) {
      m_coefficients[i] += other.m_coefficients[i];
    }

    trim();
    return *this;
  }

  // Subtraction assignment operator
  Polynomial<T>& operator-=(const Polynomial<T>& other) {
    if (other.m_coefficients.size() > m_coefficients.size()) {
      m_coefficients.resize(other.m_coefficients.size(), T(0));
    }

    for (size_t i = 0; i < other.m_coefficients.size(); ++i) {
      m_coefficients[i] -= other.m_coefficients[i];
    }

    trim();
    return *this;
  }

  // Multiplication assignment operator
  Polynomial<T>& operator*=(const Polynomial<T>& other) {
    std::vector<T> result(
        m_coefficients.size() + other.m_coefficients.size() - 1, T(0));

    for (size_t i = 0; i < m_coefficients.size(); ++i) {
      for (size_t j = 0; j < other.m_coefficients.size(); ++j) {
        result[i + j] += m_coefficients[i] * other.m_coefficients[j];
      }
    }

    m_coefficients = result;
    trim();
    return *this;
  }

  // Multiply the polynomial by a scalar
  Polynomial<T>& operator*=(const T& scalar) {
    for (size_t i = 0; i < m_coefficients.size(); ++i) {
      m_coefficients[i] *= scalar;
    }
    return *this;
  }

  // Divide the polynomial by a scalar
  Polynomial<T>& operator/=(const T& scalar) {
    static_assert(!std::is_integral<T>::value,
                  "Division is not well defined for integral point types");
    for (size_t i = 0; i < m_coefficients.size(); ++i) {
      m_coefficients[i] /= scalar;
    }
    return *this;
  }

  static void divide(const Polynomial<T>& divisor, Polynomial<T>& quotient,
                     Polynomial<T>& remainder) {
    static_assert(!std::is_integral<T>::value,
                  "Division is not well defined for integral point types");
    assert(divisor.m_coefficients.size() > 0);

    while (remainder.degree() >= divisor.degree() &&
           remainder.m_coefficients.size() > 0) {
      size_t degree_diff = remainder.degree() - divisor.degree();
      T leading_coeff =
          remainder.m_coefficients.back() / divisor.m_coefficients.back();

      std::vector<T> term(degree_diff + 1, T(0));
      term.back() = leading_coeff;

      Polynomial<T> term_poly(term);
      quotient += term_poly;
      remainder -= (term_poly * divisor);
      remainder.trim();
    }
  }

  // Modulo assignment operator (only remainder is assigned)
  Polynomial<T>& operator%=(const Polynomial<T>& divisor) {
    Polynomial<T> quotient;
    Polynomial<T>::divide(divisor, quotient, *this);
    return *this;
  }

  // Division assignment operator (only quotient is assigned)
  Polynomial<T>& operator/=(const Polynomial<T>& divisor) {
    Polynomial<T> remainder = *this;
    m_coefficients.resize(1);
    m_coefficients[0] = T(0);
    Polynomial<T>::divide(divisor, *this, remainder);
    return *this;
  }

  // Addition operator (friend)
  friend Polynomial<T> operator+(Polynomial<T> lhs, const Polynomial<T>& rhs) {
    lhs += rhs;
    return lhs;
  }

  // Subtraction operator (friend)
  friend Polynomial<T> operator-(Polynomial<T> lhs, const Polynomial<T>& rhs) {
    lhs -= rhs;
    return lhs;
  }

  // Multiplication operator (friend)
  friend Polynomial<T> operator*(Polynomial<T> lhs, const Polynomial<T>& rhs) {
    lhs *= rhs;
    return lhs;
  }

  friend Polynomial<T> operator*(const T& lhs, Polynomial<T> rhs) {
    rhs *= lhs;
    return rhs;
  }

  friend Polynomial<T> operator*(Polynomial<T> lhs, const T& rhs) {
    lhs *= rhs;
    return lhs;
  }

  // Division operator (friend)
  friend Polynomial<T> operator/(Polynomial<T> lhs, const Polynomial<T>& rhs) {
    lhs /= rhs;
    return lhs;
  }

  friend Polynomial<T> operator/(const T& lhs, Polynomial<T> rhs) {
    rhs /= lhs;
    return rhs;
  }

  friend Polynomial<T> operator/(Polynomial<T> lhs, const T& rhs) {
    lhs /= rhs;
    return lhs;
  }

  // Division operator (friend)
  friend Polynomial<T> operator%(Polynomial<T> lhs, const Polynomial<T>& rhs) {
    lhs %= rhs;
    return lhs;
  }

  friend bool operator==(const Polynomial<T>& lhs, const Polynomial<T>& rhs) {
    return lhs.m_coefficients == rhs.m_coefficients;
  }

  // Output operator (friend)
  friend std::ostream& operator<<(std::ostream& os, const Polynomial<T>& poly) {
    for (size_t j = 0; j <= poly.degree(); ++j) {
      const auto i = poly.degree() - j;
      if (poly[i] != T(0)) {
        if (i < poly.degree()) {
          if (poly[i] > 0)
            os << " +";
          else
            os << " ";
        }
        if (i == 0 || poly[i] != T(1)) {
          os << poly[i];
        }
        if (i > 0) {
          os << "x";
        }
        if (i > 1) {
          os << "^" << i;
        }
      }
    }
    return os;
  }
};

namespace poly {
template <typename T>
Polynomial<T> pow(const Polynomial<T>& base, size_t exp) {
  Polynomial<T> result({1});
  while (exp > 0) {
    if (exp & 1) {
      result *= base;
    }
    base *= base;
    exp >>= 1;
  }
  return result;
}
}  // namespace poly

namespace gmpv {
template <typename T>
T upow(T base, size_t exp) {
  T result = T(1);
  while (exp > 0) {
    if (exp & 1) {
      result *= base;
    }
    base *= base;
    exp >>= 1;
  }
  return result;
}

template <typename T>
T abs(const T& x) {
  if constexpr (std::is_arithmetic_v<T>) {
    return std::abs(x);
  } else {
    return ::abs(x);
  }
}

template <typename T>
constexpr T pi() {
  if constexpr (std::is_floating_point_v<T>) {
#ifdef __cpp_lib_math_constants
    return std::numbers::pi_v<T>;
#else
    return M_PI;
#endif
  } else {
    if constexpr (std::is_same_v<T, mpf_class>) {
      // these are 1024 digits of pi, should be enough for precitions up to
      // ~3000bits
      return mpf_class(
          "3."
          "14159265358979323846264338327950288419716939937510582097494459230781"
          "64062862089986280348253421170679821480865132823066470938446095505822"
          "31725359408128481117450284102701938521105559644622948954930381964428"
          "81097566593344612847564823378678316527120190914564856692346034861045"
          "43266482133936072602491412737245870066063155881748815209209628292540"
          "91715364367892590360011330530548820466521384146951941511609433057270"
          "36575959195309218611738193261179310511854807446237996274956735188575"
          "27248912279381830119491298336733624406566430860213949463952247371907"
          "02179860943702770539217176293176752384674818467669405132000568127145"
          "26356082778577134275778960917363717872146844090122495343014654958537"
          "10507922796892589235420199561121290219608640344181598136297747713099"
          "60518707211349999998372978049951059731732816096318595024459455346908"
          "30264252230825334468503526193118817101000313783875288658753320838142"
          "06171776691473035982534904287554687311595628638823537875937519577818"
          "57780532171226806613001927876611195909216420198938095257201065485863"
          "2");
    } else {
      // please if you need pi for mpq_class think again
      // probably you are doing something wrong
      static_assert(!sizeof(T), "pi() is not implemented for this type");
    }
  }
}

template <typename T>
constexpr T epsilon(const T& instance = T(0)) {
  if constexpr (std::is_floating_point_v<T>) {
    return std::numeric_limits<T>::epsilon();
  } else {
    if constexpr (std::is_same_v<T, mpf_class>) {
      const auto precision = instance.get_prec();
      // very rough approximation, see https://stackoverflow.com/q/36334104
      return upow(mpf_class("1.0e-1"), precision / 4);
    } else {
      static_assert(!sizeof(T), "epsilon() is not implemented for this type");
    }
  }
}

template <typename T>
size_t precision(const T& instance) {
  if constexpr (std::is_floating_point_v<T>) {
    return sizeof(T) * 8;
  } else {
    if constexpr (std::is_same_v<T, mpf_class>) {
      return instance.get_prec();
    } else {
      static_assert(!sizeof(T), "precision() is not implemented for this type");
    }
  }
}

}  // namespace gmpv

template <typename T, size_t N>
struct QuadraturePoint {
  std::array<T, N> point;
  T weight;
};

template <typename T, size_t N>
struct QuadratureRule {
  std::vector<QuadraturePoint<T, N>> nodes;
};

template <typename T>
using QuadratureRule1D = QuadratureRule<T, 1>;

template <typename T>
QuadratureRule1D<T> GaussLegendreQuadrature(
    size_t n, const std::vector<Polynomial<T>>& legendre_polynomials,
    const std::vector<Polynomial<T>>& legendre_polynomials_der) {
  if (n == 0) {
    return {};
  }
  if (n == 1) {
    QuadratureRule1D<T> quadrature_rule;
    quadrature_rule.nodes.resize(1);
    quadrature_rule.nodes[0].point[0] = T(0);
    quadrature_rule.nodes[0].weight = T(2);
    return quadrature_rule;
  }
  assert(legendre_polynomials.size() >= n);
  assert(legendre_polynomials_der.size() >= n);
  QuadratureRule1D<T> quadrature_rule;
  quadrature_rule.nodes.resize(n);
  for (size_t i = 0; i < n / 2; ++i) {
    // initial approximation, we use doubles since it is only a starting point
    T point = std::cos(gmpv::pi<double>() * (i + 0.75) / (n + 0.5));
    // the precision of mpf_class is variable, thus computed at runtime
    // maximum number of Newton's iterations
    const auto max_iter = gmpv::precision(point) / 4;
    // tolerance on the residual and the step size
    const T epsilon = gmpv::epsilon<T>(point);
    for (int iter = 0; iter < max_iter; ++iter) {
      const T leg_n_p = legendre_polynomials[n].evaluate(point);
      const T leg_der_n_p = legendre_polynomials_der[n].evaluate(point);
      // Newton step
      const T delta = leg_n_p / leg_der_n_p;
      point -= delta;
      // check convergence
      if ((gmpv::abs(delta) < 2 * epsilon) &&
          (gmpv::abs(leg_n_p) < 2 * epsilon)) {
        break;
      }
      if (iter == max_iter - 1) {
        std::cerr << "WARNING: reached max iterations" << std::endl;
        assert(
            false &&
            "Newton's method did not converge for Gauss-Legendre quadrature");
      }
    }
    // set the quadrature point and its symmetric in [-1, 1]
    quadrature_rule.nodes[i].point[0] = point;
    quadrature_rule.nodes[n - i - 1].point[0] = -point;
    // compute weight and its symmetric in [-1, 1]
    const T leg_der_n_p = legendre_polynomials_der[n].evaluate(point);
    const T weight =
        T(2) / ((T(1) - point * point) * leg_der_n_p * leg_der_n_p);
    quadrature_rule.nodes[n - i - 1].weight = weight;
    quadrature_rule.nodes[i].weight = weight;
  }
  // handle the middle point if n is odd (x = 0)
  if (n % 2) {
    const auto leg_der_n_0 = legendre_polynomials_der[n][0];
    quadrature_rule.nodes[n / 2].weight = T(2) / (leg_der_n_0 * leg_der_n_0);
  }
  return quadrature_rule;
}

template <typename T>
QuadratureRule1D<T> GaussLobattoQuadrature(
    size_t n, const std::vector<Polynomial<T>>& legendre_polynomials,
    const std::vector<Polynomial<T>>& legendre_polynomials_der,
    const std::vector<Polynomial<T>>& legendre_polynomials_der2) {
  assert(n > 1 && "Gauss-Lobatto quadrature requires at least 2 points");
  if (n == 2) {
    QuadratureRule1D<T> quadrature_rule;
    quadrature_rule.nodes.resize(2);
    quadrature_rule.nodes[0].point[0] = T(1);
    quadrature_rule.nodes[1].point[0] = T(-1);
    quadrature_rule.nodes[0].weight = T(1);
    quadrature_rule.nodes[1].weight = T(1);
    return quadrature_rule;
  }
  assert(legendre_polynomials.size() >= n - 1);
  assert(legendre_polynomials_der.size() >= n - 1);
  assert(legendre_polynomials_der2.size() >= n - 1);
  QuadratureRule1D<T> quadrature_rule;
  quadrature_rule.nodes.resize(n);

  // set the endpoints
  quadrature_rule.nodes[0].point[0] = T(1);
  quadrature_rule.nodes.back().point[0] = T(-1);
  quadrature_rule.nodes[0].weight = T(2) / T(n) / T(n - 1);
  quadrature_rule.nodes.back().weight = T(2) / T(n) / T(n - 1);

  // set the internal points
  for (size_t i = 1; i < n / 2; ++i) {
    // initial approximation, we use doubles since it is only a starting point
    T point = std::cos(gmpv::pi<double>() * (i + 0.75) / (n + 0.5));
    // the precision of mpf_class is variable, thus computed at runtime
    // maximum number of Newton's iterations
    const auto max_iter = gmpv::precision(point) / 4;
    // tolerance on the residual and the step size
    const T epsilon = gmpv::epsilon<T>(point);
    for (int iter = 0; iter < max_iter; ++iter) {
      const T leg_der_n_1_p = legendre_polynomials_der[n - 1].evaluate(point);
      const T leg_der2_n_1_p = legendre_polynomials_der2[n - 1].evaluate(point);
      // Newton step
      const T delta = leg_der_n_1_p / leg_der2_n_1_p;
      point -= delta;
      // check convergence
      if ((gmpv::abs(delta) < 2 * epsilon) &&
          (gmpv::abs(leg_der_n_1_p) < 2 * epsilon)) {
        break;
      }
      if (iter == max_iter - 1) {
        std::cerr << "WARNING: reached max iterations" << std::endl;
        assert(
            false &&
            "Newton's method did not converge for Gauss-Legendre quadrature");
      }
    }
    // set the quadrature point and its symmetric in [-1, 1]
    quadrature_rule.nodes[i].point[0] = point;
    quadrature_rule.nodes[n - i - 1].point[0] = -point;
    // compute weight and its symmetric in [-1, 1]
    const T leg_n_1_p = legendre_polynomials[n - 1].evaluate(point);
    const T weight = T(2) / T(n) / T(n - 1) / (leg_n_1_p * leg_n_1_p);
    quadrature_rule.nodes[n - i - 1].weight = weight;
    quadrature_rule.nodes[i].weight = weight;
  }
  // handle the middle point if n is odd (x = 0)
  if (n % 2) {
    const auto leg_n_1_0 = legendre_polynomials[n - 1][0];
    quadrature_rule.nodes[n / 2].weight =
        T(2) / T(n) / T(n - 1) / (leg_n_1_0 * leg_n_1_0);
  }
  return quadrature_rule;
}

template <typename T, size_t N>
QuadratureRule<T, N> make_tensor_quadrature(const QuadratureRule1D<T>& rule1d) {
  static_assert(N > 1, "Tensor quadrature is only defined for N > 1");
  QuadratureRule<T, N> rule;
  const size_t size_1d = rule1d.nodes.size();
  const size_t size_nd = gmpv::upow(size_1d, N);
  rule.nodes.resize(size_nd);
  for(size_t i = 0; i < size_nd; ++i) {
    std::array<size_t, N> base_digit;
    rule.nodes[i].weight = T(1);
    // this is like writing `i` in [base](https://en.wikipedia.org/wiki/Radix) size_1d
    size_t idx = i;
    for (size_t d = 0; d < N; ++d) {
      size_t digit = idx % size_1d;
      idx /= size_1d;
      rule.nodes[idx].weight *= rule1d.nodes[digit].weight;
      rule.nodes[idx].point[d] = rule1d.nodes[digit].point[0];
    }
  }
  return rule;
}

template <typename T>
class QuadratureLibrary {

  // 1d quadrature rules
  static std::vector<QuadratureRule<T, 1>> m_gauss_legendre_rules;
  static std::vector<QuadratureRule<T, 1>> m_gauss_lobatto_rules;
  // 2d quadrature rules
  static std::vector<QuadratureRule<T, 2>> m_gauss_legendre_rules_2d;
  static std::vector<QuadratureRule<T, 2>> m_gauss_lobatto_rules_2d;
  static std::vector<QuadratureRule<T, 2>> m_grundamm_moller_2d;
  static std::vector<QuadratureRule<T, 2>> m_witherden_vincent_2d;
  static std::vector<QuadratureRule<T, 2>> m_xiao_gimubutas_2d;
  // 3d quadrature rules
  static std::vector<QuadratureRule<T, 3>> m_gauss_legendre_rules_3d;
  static std::vector<QuadratureRule<T, 3>> m_gauss_lobatto_rules_3d;
  static std::vector<QuadratureRule<T, 3>> m_grundamm_moller_3d;
  static std::vector<QuadratureRule<T, 3>> m_witherden_vincent_3d;
  static std::vector<QuadratureRule<T, 3>> m_xiao_gimubutas_3d;
};

// Test the Polynomial class
int main() {
  Polynomial<int> p1({3, 0, 2});  // 3 + 0x + 2x^2
  Polynomial<int> p2({1, 1});     // 1 + 1x

  Polynomial<int> sum = p1 + p2;
  Polynomial<int> diff = p1 - p2;
  Polynomial<int> prod = p1 * p2;
  // Polynomial<int> div = p1 / p2;
  // Polynomial<int> mod = p1 % p2;

  std::cout << "p1: " << p1 << std::endl;
  std::cout << "p2: " << p2 << std::endl;
  std::cout << "Sum: " << sum << std::endl;
  std::cout << "Difference: " << diff << std::endl;
  std::cout << "Product: " << prod << std::endl;
  // std::cout << "Quotient: " << div << std::endl;
  // std::cout << "Remainder: " << mod << std::endl;
  // std::cout << "Reconstructed: " << (div * p2 + mod) << std::endl;

  std::vector<Polynomial<mpq_class>> legendre_polynomials;
  legendre_polynomials.push_back(Polynomial<mpq_class>({1}));
  legendre_polynomials.push_back(Polynomial<mpq_class>({0, 1}));

  const Polynomial<mpq_class> mpqX({0, 1});
  for (int n = 1; n < 10; n++) {
    const auto& Pmpq0 = legendre_polynomials[n - 1];
    const auto& Pmpq1 = legendre_polynomials[n];

    mpq_class coef1 = 2 * n + 1;
    mpq_class coef2 = n;
    Polynomial<mpq_class> Pmpq2 = coef1 * mpqX * Pmpq1 - coef2 * Pmpq0;
    Pmpq2 /= mpq_class{n + 1};
    std::cout << "Pmpq" << n + 1 << ": " << Pmpq2 << std::endl;
    legendre_polynomials.push_back(Pmpq2);
  }

  mpf_set_default_prec(512);
  std::vector<Polynomial<mpf_class>> legendre_polynomials_f;
  std::vector<Polynomial<mpf_class>> legendre_polynomials_der_f;
  std::vector<Polynomial<mpf_class>> legendre_polynomials_der2_f;
  for (const auto& poly : legendre_polynomials) {
    legendre_polynomials_f.push_back(poly.to<mpf_class>());
    legendre_polynomials_der_f.push_back(poly.derivative().to<mpf_class>());
    legendre_polynomials_der2_f.push_back(
        poly.derivative().derivative().to<mpf_class>());
    std::cout << "Pmpf: " << legendre_polynomials_f.back() << std::endl;
  }

  std::cout << "Default precision is:"
            << legendre_polynomials_f[0][0].get_prec() << std::endl;

  std::cout << std::scientific << std::setprecision(20);
  std::cout << "0.3:                                    " << 0.3 << std::endl;
  std::cout << "0.1 + 0.2:                              " << (0.1 + 0.2)
            << std::endl;
  std::cout << "0.299999999999999999999999999999999999: "
            << 0.299999999999999999999999999999999999 << std::endl;
  std::cout << "1.0:                                    " << (1.0) << std::endl;
  std::cout << "0.999999999999999999999999999999999999: "
            << 0.999999999999999999999999999999999999 << std::endl;
  std::cout << "===============" << std::endl;

  for (size_t N = 2; N < 6; ++N) {
    const QuadratureRule1D<mpf_class> quadrature_rule = GaussLegendreQuadrature(
        N, legendre_polynomials_f, legendre_polynomials_der_f);
    // print the quadrature rule
    for (const auto& node : quadrature_rule.nodes) {
      std::cout << "Point: " << node.point[0] << " Weight: " << node.weight
                << std::endl;
      std::cout << "Point: " << node.point[0].get_d()
                << " Weight: " << node.weight.get_d() << std::endl;
      std::cout << "--------------------------------" << std::endl;
    }
    std::cout << "===============" << std::endl;
    std::cout << "===============" << std::endl;
  }

  for (size_t N = 3; N < 7; ++N) {
    const QuadratureRule1D<mpf_class> quadrature_rule = GaussLobattoQuadrature(
        N, legendre_polynomials_f, legendre_polynomials_der_f,
        legendre_polynomials_der2_f);
    // print the quadrature rule
    for (const auto& node : quadrature_rule.nodes) {
      std::cout << "Point: " << node.point[0] << " Weight: " << node.weight
                << std::endl;
      std::cout << "Point: " << node.point[0].get_d()
                << " Weight: " << node.weight.get_d() << std::endl;
      std::cout << "--------------------------------" << std::endl;
    }
    std::cout << "===============" << std::endl;
    std::cout << "===============" << std::endl;

    make_tensor_quadrature<mpf_class, 2>(quadrature_rule);
  }

  return 0;
}
