// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

#ifndef VULPES_UTILS_VMATH_HPP_
#define VULPES_UTILS_VMATH_HPP_

#include <gmpxx.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <Eigen/Dense>

namespace vulpes {
namespace vmath {

/**
 * @brief Type trait to check if a type is one of the GNU Multiple Precision
 * (GMP) classes (mpf_class, mpq_class, or mpz_class).
 *
 * @tparam T The type to check.
 *
 * This struct derives from `std::integral_constant<bool, ...>` and has a static
 * member `value` which is true if `T` is one of the GMP classes, otherwise
 * false.
 */
template <typename T>
struct is_gnump
    : std::integral_constant<
          bool,
          std::is_same_v<T, mpf_class> || std::is_same_v<T, mpq_class> ||
              std::is_same_v<T, mpz_class>> {};

/**
 * @brief Type trait to check if a type is either a GMP class or a built-in
 * arithmetic type.
 *
 * @tparam T The type to check.
 *
 * This struct derives from `std::integral_constant<bool, ...>` and has a static
 * member `value` which is true if `T` is either a GMP class or a built-in
 * arithmetic type, otherwise false.
 */
template <typename T>
struct is_pseudoaritmetic : std::integral_constant<
                                bool,
                                is_gnump<T>::value || std::is_arithmetic_v<T>> {
};

/**
 * @brief Type trait to check if a type is either the GMP floating-point class
 * (mpf_class) or a built-in floating-point type.
 *
 * @tparam T The type to check.
 *
 * This struct derives from `std::integral_constant<bool, ...>` and has a static
 * member `value` which is true if `T` is either `mpf_class` or a built-in
 * floating-point type, otherwise false.
 */
template <typename T>
struct is_pseudofloating
    : std::integral_constant<
          bool,
          std::is_same_v<T, mpf_class> || std::is_floating_point_v<T>> {};

/**
 * @brief Computes the unsigned power of a number.
 *
 * @tparam U The type of the base and result.
 * @tparam V The type of the exponent (must be an unsigned integral type).
 * @tparam Dummy A dummy template parameter used for SFINAE.
 * @param base The base value to be raised to the power.
 * @param exp The exponent value.
 * @param result The initial value of the result (default is 1).
 * @return The computed power `base^exp`.
 *
 * This function computes `base^exp` using exponentiation by squaring, which is
 * efficient for large exponents. The type `U` must support multiplication and
 * assignment operations. The type `V` must be an unsigned integral type.
 */
template <
    typename U,
    typename V,
    typename = std::enable_if_t<std::is_unsigned_v<V> && std::is_integral_v<V>>>
inline constexpr U upow(U base, V exp, U result = U(1)) {
  while (exp > 0) {
    if (exp & 1) {
      result *= base;
    }
    base *= base;
    exp >>= 1;
  }
  return result;
}

/**
 * @brief Computes the signed power of a number.
 *
 * @tparam U The type of the base and result.
 * @tparam V The type of the exponent (must be a signed integral type).
 * @tparam Dummy A dummy template parameter used for SFINAE.
 * @param base The base value to be raised to the power.
 * @param exp The exponent value.
 * @param result Value from which start accumulate the result
 * @return The computed power `base^exp`. If `exp` is negative, returns
 * `1/(base^|exp|)`.
 *
 * This function computes `base^exp` using exponentiation by squaring, and
 * handles negative exponents by inverting the base. The type `U` must support
 * multiplication, division, and assignment operations. The type `V` must be a
 * signed integral type.
 */
template <
    typename U,
    typename V,
    typename = std::enable_if_t<std::is_signed_v<V> && std::is_integral_v<V>>>
inline constexpr U ipow(U base, V exp, U result = U(1)) {
  if (exp < 0) {
    exp = -exp;
    base = result / base;
  }
  static_assert(sizeof(V) <= sizeof(std::size_t));
  // TODO: one extra copy of `base`, can compiler optimize it?
  // if `sizeof(U)` is less than a word of memory should not matter
  return upow(base, static_cast<std::size_t>(exp));
}

/**
 * @brief Computes the power of a number.
 *
 * @tparam U The type of the base and result.
 * @tparam V The type of the exponent (must be a signed integral type).
 * @tparam Dummy A dummy template parameter used for SFINAE.
 * @param base The base value to be raised to the power.
 * @param exp The exponent value.
 * @param result Value from which start accumulate the result
 * @return The computed power `base^exp`. If `exp` is negative, returns
 * `1/(base^|exp|)`.
 *
 * This function computes `base^exp` using exponentiation by squaring, and
 * handles negative exponents by inverting the base. The type `U` must support
 * multiplication, division, and assignment operations. The type `V` must be a
 * signed integral type.
 */
template <
    typename U,
    typename V,
    typename = std::enable_if_t<std::is_integral_v<V>>>
inline constexpr U pow(U base, V exp, U result = U(1)) {
  if constexpr (std::is_signed_v<V>) {
    return ipow(base, exp, result);
  } else {
    return upow(base, exp, result);
  }
}

/**
 * @brief Computes the absolute value of a number.
 *
 * @tparam T The type of the input value.
 * @tparam Dummy A dummy template parameter used for SFINAE.
 * @param value The input value whose absolute value is to be computed.
 * @return The absolute value of `value`.
 *
 * This function computes the absolute value of `value`. If `T` is a built-in
 * arithmetic type, it uses `std::abs`. If `T` is a GMP class, it uses the GMP
 * library's `abs` function.
 */
template <typename T, typename = std::enable_if_t<is_pseudoaritmetic<T>::value>>
inline T abs(const T& value) {
  if constexpr (std::is_arithmetic_v<T>) {
    return std::abs(value);
  } else {
    return ::abs(value);
  }
}

template <typename T, typename = std::enable_if_t<is_pseudoaritmetic<T>::value>>
inline T sqrt(const T& value) {
  if constexpr (std::is_arithmetic_v<T>) {
    return std::sqrt(value);
  } else {
    return ::sqrt(value);
  }
}

/**
 * @brief Returns the value of pi.
 *
 * @tparam T The type of the return value (must be a floating-point or GMP
 * floating-point type).
 * @tparam Dummy A dummy template parameter used for SFINAE.
 * @return The value of pi.
 *
 * This function returns the value of pi. If `T` is a built-in floating-point
 * type, it uses the value from `<numbers>` (if available) or `M_PI`. If `T` is
 * `mpf_class`, it returns a 1024-digit approximation of pi.
 */
template <typename T, typename = std::enable_if_t<is_pseudofloating<T>::value>>
constexpr T pi() {
  if constexpr (std::is_floating_point_v<T>) {
#ifdef __cpp_lib_math_constants
    return std::numbers::pi_v<T>;
#else
    return M_PI;
#endif
  } else {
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
        "57780532171226806613001927876611195909216420198938095257201065485863");
  }
}

/**
 * @brief Returns the machine epsilon for floating-point types or a rough
 * approximation for GMP types.
 *
 * @tparam T The type of the input value (must be a floating-point or GMP
 * floating-point type).
 * @tparam Dummy A dummy template parameter used for SFINAE.
 * @param instance An optional instance of `T` used to determine precision
 * (default is 0).
 * @return The machine epsilon for floating-point types or a rough approximation
 * for GMP types.
 *
 * This function returns the machine epsilon for floating-point types, which is
 * the difference between 1 and the smallest value greater than 1 that is
 * representable by the floating-point type. For GMP types, it returns a rough
 * approximation of the precision.
 */
template <typename T, typename = std::enable_if_t<is_pseudofloating<T>::value>>
constexpr T epsilon(const T& instance = T(0)) {
  if constexpr (std::is_floating_point_v<T>) {
    return std::numeric_limits<T>::epsilon();
  } else {
    // very rough approximation, see https://stackoverflow.com/q/36334104
    return upow(mpf_class("1.0e-1"), instance.get_prec() / 4);
  }
}

/**
 * @brief Returns the precision of the input value in bits.
 *
 * @tparam T The type of the input value (must be a floating-point or GMP
 * floating-point type).
 * @tparam Dummy A dummy template parameter used for SFINAE.
 * @param instance The input value whose precision is to be determined.
 * @return The precision of the input value in bits.
 *
 * This function returns the precision of the input value. For floating-point
 * types, it returns the size of the type in bits. For GMP types, it returns the
 * precision as set in the GMP instance.
 */
template <typename T, typename = std::enable_if_t<is_pseudofloating<T>::value>>
inline std::size_t precision(const T& instance) {
  if constexpr (std::is_floating_point_v<T>) {
    constexpr std::size_t BITS_IN_BYTE = 8UL;
    return sizeof(T) * BITS_IN_BYTE;
  } else {
    return instance.get_prec();
  }
}

/**
 * @brief Converts a value of one pseudo-arithmetic type to another.
 *
 * @tparam U The type of the input value.
 * @tparam V The type to which the value is to be converted.
 * @tparam Dummy A dummy template parameter used for SFINAE.
 * @param src The input value to be converted.
 * @return The converted value of type `V`.
 *
 * This function converts a value of type `U` to type `V`. If both `U` and `V`
 * are the same type, it returns the input value directly. If both are
 * arithmetic types, it uses `static_cast<V>(src)`. For conversions involving
 * GMP types, it uses the appropriate GMP constructors or methods.
 */
template <
    typename V,
    typename U,
    typename = std::enable_if_t<
        is_pseudoaritmetic<U>::value && is_pseudoaritmetic<V>::value>>
inline V to(const U& src) {
  if constexpr (std::is_same_v<U, V>) {
    return src;
  } else if constexpr (std::is_arithmetic_v<U> && std::is_arithmetic_v<V>) {
    return static_cast<V>(src);
  } else if constexpr (is_gnump<V>::value) {
    return V(src);
  } else if constexpr (
      is_gnump<U>::value && std::is_floating_point_v<V> &&
      sizeof(V) <= sizeof(double)) {
    return static_cast<V>(src.get_d());
  } else {
    // dependence on typename is needed to have a well-formed expression
    static_assert(!sizeof(U), "Not implemented 'to' for this type");
  }
}

/**
 * @brief Computes the factorial of a pseudo-arithmetic number iteratively.
 *
 * @tparam T The type of the input value.
 * @tparam Dummy A dummy template parameter used for SFINAE.
 * @param n The input value .
 * @return The factorial of n.
 *
 */
template <typename T, typename = std::enable_if_t<is_pseudoaritmetic<T>::value>>
inline constexpr T factorial(T n) {
  T result = T(1);
  while (n > 1) {
    result *= n;
    n -= T(1);
  }
  return result;
}

template <typename T, typename = std::enable_if_t<is_pseudoaritmetic<T>::value>>
inline T gamma(const T& value) {
  if constexpr (std::is_integral_v<T>) {
    return factorial(value - 1);
  } else if constexpr (std::is_arithmetic_v<T>) {
    return std::tgamma(value);
  } else {
    return ::gamma(value);
  }
}

/**
 * @brief Computes (-1)^exp.
 *
 * @tparam T The type of the input value.
 * @tparam Dummy A dummy template parameter used for SFINAE.
 * @param exp The input value .
 * @return The value of (-1)^exp.
 *
 * Computes efficiently (-1)^exp in a branchless way by explointing
 * the relation (-1)^exp == (1 - 2 * (exp % 2))
 *
 */
template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
inline constexpr int64_t pow1(T exp) {
  return 1LL - ((exp & 1ULL) << 1ULL);
}

template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
inline T binomial(T n, T k) {
  if (k > n - k) {  // Use symmetry property (minimize number of loops)
    k = n - k;
  }

  T result = 1;
  for (T i = 0; i < k; ++i) {
    result *= (n - i);
    // at 1st iter divide by 1. at 2nd iter for sure there is a factor 2
    // and so on
    result /= (i + 1);
  }
  return result;
}

/**
 * @brief Computes the determinant of a 3x3 matrix using Sarrus' rule.
 *
 * @tparam T The scalar type of the matrix elements (e.g., `float`, `double`).
 * @tparam Options The storage options for the Eigen matrix (e.g., `RowMajor` or
 * `ColMajor`).
 * @param mat A 3x3 Eigen matrix whose determinant is to be calculated.
 * @return The determinant of the given 3x3 matrix.
 */
template <typename T, int Options>
inline T sarrus_det(const Eigen::Matrix<T, 3, 3, Options>& mat) {
  return mat(0, 0) * mat(1, 1) * mat(2, 2) + mat(1, 0) * mat(2, 1) * mat(0, 2) +
         mat(2, 0) * mat(0, 1) * mat(1, 2) - mat(2, 0) * mat(1, 1) * mat(0, 2) -
         mat(1, 0) * mat(0, 1) * mat(2, 2) - mat(0, 0) * mat(2, 1) * mat(1, 2);
}

/**
 * @brief Computes the determinant of a 2x2 or 3x3 matrix.
 *
 * @tparam T The scalar type of the matrix elements (e.g., `float`, `double`).
 * @tparam Dim Dimension of the matrix: 2 or 3.
 * @tparam Options The storage options for the Eigen matrix (e.g., `RowMajor` or
 * `ColMajor`).
 * @param mat An Eigen matrix whose determinant is to be calculated.
 * @return The determinant of the given matrix.
 */
template <typename T, int Dim, int Options>
inline T determinant(const Eigen::Matrix<T, Dim, Dim, Options>& mat) {
  if constexpr (Dim == 2) {
    return mat(0, 0) * mat(1, 1) - mat(0, 1) * mat(1, 0);
  } else if constexpr (Dim == 3) {
    return sarrus_det(mat);
  } else {
    static_assert(Dim * 0, "Inline determinant only for Dim 2 or 3");
  }
}

template <typename T, int Dim, int Options>
inline T area(const Eigen::Matrix<T, Dim, Dim - 1, Options>& mat) {
  if constexpr (Dim == 2) {
    return mat.norm();
  } else if constexpr (Dim == 3) {
    return mat.col(0).cross(mat.col(1)).norm() / 2.0;
  } else {
    static_assert(Dim * 0, "Inline determinant only for Dim 2 or 3");
  }
}

/**
 * @brief Accumulates the unnormalized normal of a polygon using Newell's
 * method.
 *
 * This function calculates the geometric normal of an ordered, nearly-planar
 * polygon and adds it to the provided output buffer `out_normal`. It is robust
 * for non-convex polygons and operates on raw pointer data for high
 * performance.
 *
 * @note This is an accumulator function. It does **not** initialize
 * `out_normal` to zero before computation. The caller is responsible for
 * zeroing the output buffer if they are not accumulating results.
 *
 * @tparam FloatType The floating-point type for coordinates (e.g., float,
 * double).
 * @tparam IndexType The integer type for vertex indices (e.g., int, uint32_t,
 * size_t).
 *
 * @param[in]  vertices_data      Pointer to a contiguous array of vertex
 * coordinates, laid out as [x0, y0, z0, x1, y1, z1, ...].
 * @param[in]  face_indices_data  Pointer to an array of vertex indices that
 * define the polygon in counter-clockwise order.
 * @param[in]  num_face_vertices  The number of vertices in the polygon face.
 * @param[in, out] out_normal     Pointer to a buffer of 3 `FloatType`s. The
 *                                calculated normal components are added to the
 *                                existing values in this buffer.
 */
template <typename FloatType, typename IndexType>
inline void newellNormal(
    const FloatType* vertices_data,
    const IndexType* face_indices_data,
    IndexType num_face_vertices,
    FloatType* out_normal) {
  for (IndexType i = 0; i < num_face_vertices; ++i) {
    // Get vertex indices for the current edge.
    const IndexType idx_current = face_indices_data[i];
    const IndexType idx_next = face_indices_data[(i + 1) % num_face_vertices];

    // Create pointers to the start of each vertex's data (x, y, z).
    const FloatType* p_current = vertices_data + idx_current * 3;
    const FloatType* p_next = vertices_data + idx_next * 3;

    // Apply Newell's formula using array indexing from the pointers.
    out_normal[0] += (p_current[1] - p_next[1]) * (p_current[2] + p_next[2]);
    out_normal[1] += (p_current[2] - p_next[2]) * (p_current[0] + p_next[0]);
    out_normal[2] += (p_current[0] - p_next[0]) * (p_current[1] + p_next[1]);
  }

  const FloatType norm_sq = out_normal[0] * out_normal[0] +
                            out_normal[1] * out_normal[1] +
                            out_normal[2] * out_normal[2];
  assert(norm_sq > 1e3 * vmath::epsilon<FloatType>());
  const FloatType norm = std::sqrt(norm_sq);
  out_normal[0] /= norm;
  out_normal[1] /= norm;
  out_normal[2] /= norm;
}

}  // namespace vmath
}  // namespace vulpes

#endif  // VULPES_UTILS_VMATH_HPP_
