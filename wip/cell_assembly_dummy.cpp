#include <array>
#include <vector>
#include <unordered_map>

template <typename T>
class Matrix {
 private:
  std::vector<T> data;
  size_t rows, cols;

 public:
  Matrix() = default;
  Matrix(size_t rows, size_t cols)
      : rows(rows), cols(cols), data(rows * cols, 0.0) {}

  T &operator()(size_t i, size_t j) { return data[i * cols + j]; }

  const T &operator()(size_t i, size_t j) const { return data[i * cols + j]; }

  // Getters for rows and columns
  size_t numRows() const { return rows; }
  size_t numCols() const { return cols; }
};

//////////////////////////////////////////////////////////////////////////////

enum ShapeKind { Scalar, Grad, Hessian };
constexpr std::size_t k_num_shape_kinds = 3;

// template <ShapeKind ShapeKindVal>
// struct ShapeKindType {};

// template <>
// struct ShapeKindType<Scalar> {
//   using eval_t = double;
// };

// template <>
// struct ShapeKindType<Grad> {
//   using eval_t = std::array<double, 2>;
// };

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim>
struct FeValues {
  template <ShapeKind ShapeKindVal>
  constexpr const auto &getShape() const {
    return std::get<ShapeKindVal>(m_shapes);
  }
  std::tuple<Matrix<double>, Matrix<std::array<double, Dim>>> m_shapes;
};

//////////////////////////////////////////////////////////////////////////////

// template <std::size_t Dim>
// struct FePoly {
//   std::unordered_map<std::string, Matrix<SparsePolynomial>> m_cache;
// };

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename FeExpression>
struct FeExpressionBase {
  static constexpr bool is_leaf = false;
  decltype(auto) evaluate(std::size_t i, std::size_t j, std::size_t q) const {
    return static_cast<FeExpression const &>(*this).evaluate(i, j, q);
  }
};

template <std::size_t Dim, bool IsTest = false>
struct FeExpressionFunc
    : public FeExpressionBase<Dim, FeExpressionFunc<Dim, IsTest>> {
  static constexpr bool is_leaf = true;

  FeExpressionFunc() { FeExpressionFunc::id++; }

  FeValues<Dim> m_fe_values;

  decltype(auto) evaluate(std::size_t i, std::size_t j, std::size_t q) const {
    if constexpr (IsTest) {
      return m_fe_values.template getShape<Scalar>()(i, q);
    } else {
      return m_fe_values.template getShape<Scalar>()(j, q);
    }
  }

  template <ShapeKind ShapeKindVal>
  decltype(auto) evaluate_generic(std::size_t i, std::size_t j,
                                  std::size_t q) const {
    if constexpr (IsTest) {
      return m_fe_values.template getShape<ShapeKindVal>()(i, q);
    } else {
      return m_fe_values.template getShape<ShapeKindVal>()(j, q);
    }
  }
};

template <std::size_t Dim, bool IsTest = false>
struct FeExpressionGradFunc
    : public FeExpressionBase<Dim, FeExpressionGradFunc<Dim, IsTest>> {
  static constexpr bool is_leaf = false;

  const FeExpressionFunc<Dim, IsTest> &m_w;

  FeExpressionGradFunc(const FeExpressionFunc<Dim, IsTest> &w) : m_w(w) {}

  decltype(auto) evaluate(std::size_t i, std::size_t j, std::size_t q) const {
    return m_w.template evaluate_generic<Grad>(i, j, q);
  }
};

template <std::size_t Dim>
using TrialFunction = FeExpressionFunc<Dim, false>;

template <std::size_t Dim>
using TestFunction = FeExpressionFunc<Dim, true>;

template <std::size_t Dim, bool IsTest>
FeExpressionGradFunc<Dim, IsTest> grad(const FeExpressionFunc<Dim, IsTest> &w) {
  return w;
}

template <std::size_t Dim, typename E1, typename E2>
struct FeExpressionInner
    : public FeExpressionBase<Dim, FeExpressionInner<Dim, E1, E2>> {
  typename std::conditional_t<E1::is_leaf, const E1 &, const E1> m_u;
  typename std::conditional_t<E2::is_leaf, const E2 &, const E2> m_v;

  static constexpr bool is_leaf = false;

  FeExpressionInner(E1 const &u, E2 const &v) : m_u(u), m_v(v) {}

  decltype(auto) evaluate(std::size_t i, std::size_t j, std::size_t q) const {
    const auto au = m_u.evaluate(i, j, q);
    const auto av = m_v.evaluate(i, j, q);
    return au[0] * av[0] + au[1] * av[1];
  }
};

template <std::size_t Dim, typename FeExpressionU, typename FeExpressionV>
FeExpressionInner<Dim, FeExpressionU, FeExpressionV> inner(
    const FeExpressionBase<Dim, FeExpressionU> &u,
    const FeExpressionBase<Dim, FeExpressionV> &v) {
  return FeExpressionInner<Dim, FeExpressionU, FeExpressionV>(
      *static_cast<const FeExpressionU *>(&u),
      *static_cast<const FeExpressionV *>(&v));
}
// operator* operator+

//////////////////////////////////////////////////////////////////////////////

//     void
//     foo() {
//   fe_values.reinit(cell, expression.update_shape_flag());
//   expression.update_fe_values(cell);
//   cell_matrix = 0;
//   cell_rhs = 0;
//   for (const unsigned int q_index : fe_values.quadrature_point_indices()) {
//     for (const unsigned int i : fe_values.dof_indices()) {
//       for (const unsigned int j : fe_values.dof_indices()) {
//         cell_matrix(i, j) +=
//             (fe_values.shape_grad(i, q_index) *  // grad phi_i(x_q)
//              fe_values.shape_grad(j, q_index) *  // grad phi_j(x_q)
//              fe_values.JxW(q_index));            // dx

//         cell_matrix(i, j) += expression.evaluate(i, j, q_index) * dx;
//       }
//     }
//   }
// }

// class Integrator {
//   Integrator(Mesh, DofHandler);
//   integrate(IntegrationType, Cell, Expression);
// }

// void bar() {
//   expression.compute_polynomials();
//   expression.compute_str();  // cache it in hash-map

//   for (const unsigned int i : fe_values.dof_indices()) {
//     for (const unsigned int j : fe_values.dof_indices()) {
//       for (const auto &monomial : polynomial(i, j)) {
//         const auto &k = monomial.index();
//         cell_matrix(i, j) += I(k[0], k[1], k[2]) * monomial.coef();
//       }
//     }
//   }
// }

//////////////////////////////////////////////////////////////////////////////

int main() {
  // Mesh mesh;
  // FeSpace fe_space;
  // DofMapper dof_mapper;
  // Integrator<IntegrationPolicy> integrator(mesh, dof_mapper);

  // TrialFunction u(fe_space);
  // TestFunction v(fe_space);

  TrialFunction<2> u;
  TestFunction<2> v;

  for (int i = 0; i < 1; ++i) {
    auto gradugradu = inner(grad(u), grad(v));
    gradugradu.evaluate(0, 0, 0);
    // integrator.integrate(inner(grad(u), grad(v)) + u * v, inner(f, v));
  }

  return 0;
}