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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_ASSEMBLE_INTEGRATOR_QFREE_HPP_
#define VULPES_ASSEMBLE_INTEGRATOR_QFREE_HPP_

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <unsupported/Eigen/CXX11/Tensor>

#include "vulpes/assemble/integrator_base.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/quadrature/qfree.hpp"

namespace vulpes {
namespace assemble {

/**
 * @brief Represents a monomial after the "gathering" process for face
 * integrals.
 * @tparam Dim The spatial dimension of the problem.
 *
 * A monomial from a face expression involving a neighbor cell is "lifted" into
 * a higher dimensional space (that is the space where the extra variables are
 * the parameters of the physical (cartesian) mapping of the cell). This struct
 * helps to factorize and group terms of this lifted monomial.
 *
 * E.g., in 2D we have P(x, y, j1, j2, t1, t2) where X = (x, y) are physical
 * coordinate, J is the diagonal of the Jacobian and T the translation.
 * Then, P must be integrated in the X variable and evaluated in the J and T
 * variables. We write P as
 *  \f$ P = X^\Alpha * J^\Beta * T^\Gamma * (\sum c_k * J^\Delta_Jk *
 * T^\Delta_Tk) \f$ where \f$\Alpha, \Beta, \Gamma, \Delta_Jk, \Delta_Tk\f$ are
 * multi-indices
 */
template <std::size_t Dim>
struct GatheredMonomial {
  /** @brief A unique ID representing the part of the monomial to be integrated
   * (e.g., \f$x^\alpha y^\beta\f$). */
  uint16_t integr_id;
  /** @brief A unique ID for the common evaluation part of the monomial (e.g.,
   * the term \f$J^2 T^1\f$ in \f$J^2 T^1 (c_1 J + c_2 T)\f$). */
  std::array<uint8_t, Dim * 2> evalut_id;
  /** @brief A collection of remaining terms. Each pair contains a coefficient
   * and the exponents of the non-common evaluation part. */
  std::vector<std::pair<double, std::array<uint8_t, Dim * 2>>> gather;
};

/**
 * @brief A compressed representation of a standard monomial.
 *
 * This is used for volume integrals and face integrals that do not involve
 * neighbor cells.
 */
struct CompressedMonomial {
  /** @brief The coefficient of the monomial. */
  double coef;
  /** @brief A unique ID representing the monomial's exponents, obtained via
   * linearization (e.g., mapping \f$(\alpha, \beta)\f$ to a single integer). */
  std::size_t integr_id;

  /**
   * @brief Comparison operator to allow sorting and storing in ordered
   * containers.
   * @param other The other CompressedMonomial to compare against.
   * @return True if this monomial is less than the other.
   */
  bool operator<(const CompressedMonomial& other) const {
    return std::tie(coef, integr_id) < std::tie(other.coef, other.integr_id);
  }
};

/**
 * @brief A fully compressed representation of a gathered monomial
 * `GatheredMonomial` for face integrals.
 *
 * This struct uses integer IDs to reference all parts of a gathered monomial,
 * enabling efficient storage and lookup in precomputed tables. For details on
 * the meaning of the terms, see `GatheredMonomial`
 */
struct CompressedGatheredMonomial {
  /** @brief ID for the integrable part of the monomial (lookup for \f$\int
   * \mathbf{x}^\alpha\f$). */
  uint16_t integr_id;
  /** @brief ID for the common evaluation part (lookup for mapping-related
   * coefficients). */
  uint16_t evalut_id;
  /** @brief ID for the gathered sum of terms (lookup for the expression in
   * parentheses). */
  uint32_t gather_id;

  /**
   * @brief Comparison operator to allow sorting and storing in ordered
   * containers.
   * @param other The other CompressedGatheredMonomial to compare against.
   * @return True if this monomial is less than the other.
   */
  bool operator<(const CompressedGatheredMonomial& other) const {
    return std::tie(integr_id, evalut_id, gather_id) <
           std::tie(other.integr_id, other.evalut_id, other.gather_id);
  }
};

/**
 * @class WeakFormIntegratorQFree
 * @brief Implements a quadrature-free finite element integrator.
 * @tparam MeshType The type of the mesh.
 * @tparam FeExpressionTuple A tuple of types representing the integrands for
 * volume integrals.
 * @tparam FeExpressionFaceTuple A tuple of types representing the integrands
 * for face integrals.
 *
 * @section overview_sec Overview
 * This class assembles local stiffness matrices on a cell-by-cell basis using a
 * quadrature-free approach. Instead of relying on numerical quadrature points
 * (like Gauss points), it leverages the fact that the integrands are
 * polynomials. The integration is performed analytically by pre-calculating the
 * integrals of all monomial bases over the reference element.
 *
 * The core workflow involves several stages of optimization to minimize
 * redundant computations, which is crucial for efficiency.
 *
 * @section process_sec The Integration Process
 *
 * 1.  **Polynomial Representation**: The first step, handled by the
 * `FeExpression` objects, is to express each term of the weak form (e.g.,
 * \f$c(\mathbf{x}) \nabla \phi_i \cdot \nabla \phi_j\f$) as a polynomial in the
 * coordinates of the reference element \f$\hat{\mathbf{x}}\f$. A polynomial
 * \f$P(\hat{\mathbf{x}})\f$ is a sum of monomials:
 * \f[
 * P(\hat{\mathbf{x}}) = \sum_{k} c_k \hat{\mathbf{x}}^{\alpha_k}
 * \f]
 * where \f$\hat{\mathbf{x}}^{\alpha_k}\f$ is a monomial (e.g., in 2D,
 * \f$\hat{x}^{\alpha_{k,1}} \hat{y}^{\alpha_{k,2}}\f$).
 *
 * 2.  **Analytical Integration**: The integral of this polynomial over a
 * physical cell \f$K\f$ is transformed to an integral over the reference cell
 * \f$\hat{K}\f$ (**NOTE**, this is done because the basis function is defined
 * on the reference element and we want to avoid to integrate the composition of
 * the physical mapping with the basis function):
 * \f[
 * \int_K P(\mathbf{x}) \,d\mathbf{x} = \int_{\hat{K}}
 * P(\mathbf{F}(\hat{\mathbf{x}})) G(F) |\det(J)| \,d\hat{\mathbf{x}}
 * \f]
 * Here, \f$G(F)\f$ represents the pullback. Indeed, the polynomial can be
 * either a vector field or a covector field (e.g. gradient) that needs further
 * transformation. This terms (like the derminant of the the Jacobian), changes
 * on a cell by cell basis and depending of the part of the weak form considered
 * (e.g. in a reaction-diffusion equation we have both a vector and a covector).
 * For this reason, the `FeExpression` of a weak form does not return one
 * polynomial, but a list of polynomials that summed represent the weak form. To
 * each polynomial of the list is associated a coefficient \f$G(F)\f$ that needs
 * to be multiplied in order to have the correct transformation when applying
 * the physical mapping of the cell. E.g., the inner(grad(u), grad(v)) weak form
 * is made by two polynomials, one that represents de_x(u)de_x(v) and one
 * de_y(u)de_y(v), which require as coefficient the inverse of the jacobian in
 * the x and y components, respectively. The integral is further simplified to
 * become a weighted sum of precomputed monomial integrals. The values
 * \f$\int_{\hat{K}} \hat{\mathbf{x}}^{\alpha_k} \,d\hat{\mathbf{x}}\f$ are
 * computed beforehand for all necessary monomial powers \f$\alpha_k\f$ via the
 * quadrature free algorithm.
 *
 * 3.  **Optimization via Compression**: To manage the potentially vast number
 * of polynomials and monomials, the class employs several compression
 * techniques:
 * -   **Monomial Compression**: Each monomial exponent array \f$\alpha_k\f$ is
 * mapped to a unique integer ID (`integr_id`). This allows for fast lookups in
 * the precomputed integral table.
 * -   **Polynomial Deduplication**: Many entries in the local matrix result in
 * identical polynomials. The `buildLookupTables` method identifies these
 * duplicates. Unique polynomials are stored once, and a lookup table maps their
 * computed integral value to all corresponding matrix entries `(i, j)`.
 *
 * 4.  **Handling Face Integrals and Neighbors (Lifting & Gathering)**:
 * Face integrals involving terms from a neighboring cell (e.g., in
 * Discontinuous Galerkin methods) are more complex. The coordinates on the
 * neighbor's reference cell, \f$\hat{\mathbf{x}}'\f$, are related to the
 * current cell's coordinates, \f$\hat{\mathbf{x}}\f$, by an affine map:
 * \f$\hat{\mathbf{x}}' = \mathbf{A} \hat{\mathbf{x}} + \mathbf{b}\f$.
 *
 * -   **Lifting**: A monomial on the neighbor, like \f$(\hat{x}')^\beta\f$,
 * becomes a polynomial in \f$\hat{\mathbf{x}}\f$, \f$\mathbf{A}\f$, and
 * \f$\mathbf{b}\f$. This effectively "lifts" the polynomial into a
 * higher-dimensional space with variables \f$(\hat{\mathbf{x}}, \mathbf{A},
 * \mathbf{b})\f$. For instance, a 1D monomial \f$(\hat{x}')^2\f$ becomes
 * \f$(A\hat{x} + b)^2 = A^2\hat{x}^2 + 2Ab\hat{x}
 * + b^2\f$.
 *
 * -   **Gathering**: To evaluate the integral efficiently, terms are factorized
 * and "gathered". The integral is only with respect to \f$\hat{\mathbf{x}}\f$.
 * The parts dependent on the map \f$(\mathbf{A}, \mathbf{b})\f$ are evaluated
 * separately. In particular, each polynomial is written as
 * \f$ P(x, a, b) = M_p(x) M_q(a, b) P_r(a, b) \f$
 * where M_p and M_q are monomials and P_r is a polynomial. All the possible
 * M_p, M_q and P_r are precomputed once (during the construction of the
 * integrator) and evaluated for each cell. M_p is evaluated via the quadrature
 * free algorithm, M_q and P_r (which are not 1 only for FeExpression that need
 * the neighbor), are computed on the fly for each cell.
 */
template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple = std::tuple<>>
class WeakFormIntegratorQFree : public WeakFormIntegratorBase<
                                    MeshType,
                                    FeExpressionTuple,
                                    FeExpressionFaceTuple> {
 public:
  // Aliases for base types and dimension-related constants
  using WeakFormIntegratorBaseType = WeakFormIntegratorBase<
      MeshType,
      FeExpressionTuple,
      FeExpressionFaceTuple>;
  /// @brief The spatial dimension of the mesh.
  static inline constexpr std::size_t dim = MeshType::self_dim;
  /// @brief The number of volume expressions.
  static inline constexpr uint32_t s_n_expr =
      WeakFormIntegratorBaseType::s_n_expr;
  /// @brief The number of face expressions.
  static inline constexpr uint32_t s_n_face_expr =
      WeakFormIntegratorBaseType::s_n_face_expr;
  /// @brief The number of bilinear volume expressions.
  static inline constexpr uint32_t s_n_expr_bilinear =
      WeakFormIntegratorBaseType::s_n_expr_bilinear;
  /// @brief The number of linear (RHS) volume expressions.
  static inline constexpr uint32_t s_n_expr_linear =
      WeakFormIntegratorBaseType::s_n_expr_linear;
  /// @brief The number of bilinear face expressions.
  static inline constexpr uint32_t s_n_face_expr_bilinear =
      WeakFormIntegratorBaseType::s_n_face_expr_bilinear;
  /// @brief The number of linear (RHS) face expressions.
  static inline constexpr uint32_t s_n_face_expr_linear =
      WeakFormIntegratorBaseType::s_n_face_expr_linear;

  // Aliases for FE and Polynomial types
  using FeType = std::remove_pointer_t<
      std::tuple_element_t<0, FeExpressionTuple>>::FeSpaceType;
  /// @brief The polynomial type used for standard basis functions.
  using PolyType = FeType::FeSpaceType::PolynomialFast;
  /// @brief The monomial type for standard polynomials.
  using MonoType = PolyType::MonomialType;
  /**
   * @brief The polynomial type "lifted" to a higher dimension.
   * This is used for face integrals involving neighbor cell data, where the
   * polynomial also depends on the coefficients of the affine map between
   * reference cells. The extra `2*dim` dimensions account for the diagonal
   * Jacobian and translation vector.
   */
  using PolyTypeLifted =
      std::decay_t<decltype(PolyType{}.template liftDimension<0, 2 * dim>())>;
  /// @brief The monomial type for lifted polynomials.
  using MonoTypeLifted = PolyTypeLifted::MonomialType;
  /// @brief The index type used by the mesh.
  using index_t = typename MeshType::index_t;

  /// @brief The number of blocks for vector/tensor-valued problems.
  static inline constexpr index_t s_n_blocks =
      WeakFormIntegratorBaseType::nblocks;

  // Custom data structures for storing and processing polynomials
  /// @brief An uncompressed gathered polynomial for a single entry.
  using GatheredPolynomial = std::vector<GatheredMonomial<dim>>;
  /// @brief Coefficients for a compressed gathered polynomial.
  using GatheredPolynomialCoef = std::vector<std::pair<double, uint16_t>>;
  /// @brief A compressed representation of a list of lifted polynomials.
  using FlatPolyTypeLifted = datastructure::CrsMap<MonoTypeLifted, index_t>;
  /// @brief A compressed representation of a list of standard polynomials.
  using FlatPolyType = datastructure::CrsMap<CompressedMonomial, index_t>;
  /// @brief A compressed representation of a list of gathered polynomials.
  using CompressedListGatheredPoly =
      datastructure::CrsMap<CompressedGatheredMonomial, index_t>;

  /**
   * @brief Constructs the quadrature-free integrator.
   * @param mesh The mesh object.
   * @param cell_manager Manages cell data and mappings.
   * @param fe_expression A tuple of volume integrand expressions.
   * @param fe_expression_face A tuple of face integrand expressions.
   */
  WeakFormIntegratorQFree(
      const MeshType& mesh,
      CellManager<MeshType, FeType>& cell_manager,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face =
          FeExpressionFaceTuple{});

  /**
   * @brief Performs the full integration process for a given cell.
   * @param cell_id The index of the cell to integrate over.
   */
  void integrate(index_t cell_id);

 protected:
  /**
   * @brief Compresses a table of polynomials.
   *
   * This function takes a table of uncompressed polynomials (represented by
   * their full monomial lists) and performs two levels of compression:
   * 1. It compresses the table to a CrsMap.
   * 2. It compresses each monomial by converting its exponent array into a
   * single linear index.
   *
   * @param uncompressed_table An CrsMapUncompressed map of `MonoType`
   * monomials.
   * @return A `FlatPolyType` containing the compressed table of compressed
   * monomials.
   */
  FlatPolyType compress(
      const datastructure::CrsMapUncompressed<MonoType>& uncompressed_table);

  /**
   * @brief Builds lookup tables to identify and reuse identical polynomials.
   *
   * This method analyzes the polynomial tables (m_poly_table_flat,
   * m_poly_table_face_flat, m_poly_table_face_lifted_gathered) for volume and
   * face expressions to find which entries `(i, j, k, bi, bj)`,( where `i`, `j`
   * are the basis index, `k` the index of the sum component to handle coef. of
   * vector and covector, and `bi`, `bj` the block index for vectorial problems)
   * share the exact same polynomial. It then creates a table of unique
   * polynomials (`_nodupes`) and a corresponding index table (`_ijs_table`)
   * that maps each unique polynomial back to all the original entries it
   * corresponds to. This avoids re-calculating the integral for the same
   * polynomial multiple times.
   */
  void buildLookupTables();

  /**
   * @brief Gathers terms for lifted monomials from face expressions
   * (uncompressed stage).
   *
   * The method gathers each polynomial in the face expressions that need the
   * neighbor (i.e., lifted polynomial). The process is composed by two steps:
   * 1. By looping over each monomial, we compress the integration part (array
   * to int with getLinearIndex) and gather the common integration parts in the
   * polynomial. That is, we pass from x^2a^2b + x^2ab + x to x^2(a^2b + ab) + x
   * 2. It further gathers the larges possible monomial in the lifted variables.
   * That is we pass from x^2(a^2b + ab) + x to x^2(ab)(a + 1) + x
   *
   * @return An array of vectors, where each vector contains the gathered
   * polynomials for a specific face expression.
   */
  std::array<std::vector<GatheredPolynomial>, s_n_face_expr_bilinear>
  gatherUncompressedLiftedMonomials();

  /**
   * @brief Scans all gathered (lifted) monomials to build a table of unique
   * evaluation exponents.
   * @param gathered_monos_table The table of uncompressed gathered monomials.
   *
   * This function loops over all the possible monomial evaluations we have to
   * do (in the lifted variables), both considering the `evalut_id` part and the
   * monomials in the `gather` part. It builds a table that maps a unique id to
   * an array representing the exponents of a certain monomial. This table makes
   * it possible to compress the monomials, since we can substitute an exponent
   * (i.e., array) with a unique id.
   *
   * @return A sorted vector of unique exponent arrays needed for evaluation.
   */
  std::vector<std::array<uint8_t, dim * 2>> buildUniqueEvaTableLiftedMonomials(
      const std::array<std::vector<GatheredPolynomial>, s_n_face_expr_bilinear>&
          gathered_monos_table);

  /**
   * @brief Compresses the gathered monomials into their final integer-ID-based
   * format.
   * @param gathered_monos_table The table of uncompressed gathered monomials.
   *
   * This method converts each `GatheredMonomial` into a
   * `CompressedGatheredMonomial` by replacing exponent arrays and coefficient
   * lists with unique integer IDs that point to entries in `m_eva_idx_table`
   * and `m_gathered_monos`.
   *
   * The gathered monomial are stored as three indexes: one that indicates the
   * integral (with respect to the space variable), one that indicates an
   * homogeneous term (e.g. the `a` in `xa(b + 1)`) and one the indicates the
   * sum of other monomials, that is the index in the `m_gathered_monos` table
   *
   * It is composed by two steps, in the first one, we substitute the
   * std::array<uint8_t, Dim * 2> using the table `m_eva_idx_table` computed
   * with buildUniqueEvaTable (in both the `evalut_id` and `gather` of
   * `GatheredMonomial`). In the second, we build a table with the unique
   * gathered parts (the gathered part is the sum of monomials times a
   * coefficient); with this table, we substitute the
   * std::vector<std::pair<double, int16_t>> representing the gather part with a
   * unique id.
   */
  void compressGatheredLiftedPolynomials(
      const std::array<std::vector<GatheredPolynomial>, s_n_face_expr_bilinear>&
          gathered_monos_table);

  /**
   * @brief Orchestrates the gathering and compression of lifted monomials.
   *
   * This is a key optimization for face integrals. It factors the lifted
   * monomials to separate the parts that need integration from the parts that
   * only depend on the geometric mapping. This significantly reduces the number
   * of unique terms to compute.
   *
   * It calls in order:
   * 1. gatherUncompressedLiftedMonomials
   * 2. buildUniqueEvaTableLiftedMonomials
   * 3. compressGatheredLiftedPolynomials
   *
   * @note The number of elements in the CrsMap containing the monomials is
   * directly proportional to the cost of integration of each cell. For this
   * reason we compress them by gathering common terms and using suitable lookup
   * table for the value of the components of the gathered monomials
   */
  void gatherLiftedMonomials();

  /**
   * @brief Computes the affine mapping from the current cell's reference space
   * to a neighbor's reference space.
   * @return A matrix of size `dim x 2`, where the first column is the diagonal
   * of the composite Jacobian and the second is the composite translation
   * vector.
   */
  Eigen::Matrix<double, dim, 2> computeRefToNeighRefMap() const {
    Eigen::Matrix<double, dim, 2> neigh_flat_mapping;
    if (this->m_need_neigh_values && this->m_cell_neigh_info.have_neigh) {
      const auto& neigh_map = *this->m_cell_manager.getMapping(
          this->m_cell_neigh_info.neigh_cell_id);

      // Get periodic shift in physical coordinates (if mesh is periodic)
      const auto periodic_shift = this->m_cell_manager.getPeriodicShift(
          this->m_cell_neigh_info.neigh_cell_id, this->m_cell_id);

      // Composed transformation: current->physical->neighbor with periodic
      // shift
      neigh_flat_mapping.col(0) = neigh_map.getJacobianInv().array() *
                                  this->m_mapping->getJacobian().array();
      neigh_flat_mapping.col(1) =
          neigh_map.getJacobianInv().array() *
              (this->m_mapping->getTranslation().array() +
               periodic_shift.array()) +
          neigh_map.getTranslationInv().array();
    }
    return neigh_flat_mapping;
  }

  /**
   * @brief Integrates all volume expressions over the current cell.
   * @param aints_data Pointer to the precomputed integrals of basis monomials
   * over the cell volume.
   */
  void integrateVolumeCell(const double* aints_data);

  /**
   * @brief Updates the face normal vector in `m_fe_values` and computes the
   * Nanson's formula factor.
   * @return The Nanson factor (\f$|\det(J)| \|J^{-T}
   * \mathbf{n}_{\hat{F}}\|^{-1}\f$), which scales the reference face integral
   * to the physical face integral.
   */
  double updateFaceNormalAndGetNanson();

  /**
   * @brief Precomputes the values of the evaluation parts of the gathered
   * monomials for the current face.
   *
   * This function takes the current cell-to-neighbor mapping and evaluates all
   * unique monomial terms (e.g., \f$J^{\beta} T^{\gamma}\f$) that were
   * identified during the gathering process. The results are stored in
   * `m_eval_table_ext` and `m_gather_coef` for fast lookup during integration.
   */
  void precomputeMonomialCoefsForFace();

  /**
   * @brief Integrates all face expressions over the current face of the cell.
   * @param eints_data Pointer to the precomputed integrals of basis monomials
   * over the reference face.
   * @param nanson The scaling factor from Nanson's formula.
   */
  void integrateFaceCell(const double* eints_data, double nanson);

  /// @brief Helper type for storing indices (i * s_n_blocks + bi, j *
  /// s_n_blocks + bj, k) for the bilinear lookup table.
  using TypeIJ = std::array<Eigen::Index, 3>;
  /// @brief A compressed map used as a lookup table for repeated bilinear
  /// polynomials.
  using RepeatingTableIJ = datastructure::CrsMap<TypeIJ, index_t>;
  /// @brief Helper type for storing indices (i * s_n_blocks + bi, k) for the
  /// linear (RHS) lookup table -- no trial index.
  using TypeI = std::array<Eigen::Index, 2>;
  /// @brief A compressed map used as a lookup table for repeated linear
  /// polynomials.
  using RepeatingTableI = datastructure::CrsMap<TypeI, index_t>;

  // --- Member Variables ---

  // Bilinear (matrix) volume expressions
  /// @brief Polynomial tables for bilinear volume expressions.
  std::array<FlatPolyType, s_n_expr_bilinear> m_poly_table_flat;
  /// @brief Unique polynomials for bilinear volume expressions, after
  /// deduplication.
  std::array<FlatPolyType, s_n_expr_bilinear> m_poly_table_flat_nodupes;
  /// @brief Lookup table mapping unique bilinear volume polynomials to (row,
  /// col, k) entries.
  std::array<RepeatingTableIJ, s_n_expr_bilinear> m_poly_table_flat_ijs_table;

  // Linear (RHS) volume expressions
  /// @brief Polynomial tables for linear volume expressions.
  std::array<FlatPolyType, s_n_expr_linear> m_poly_table_flat_linear;
  /// @brief Unique polynomials for linear volume expressions, after
  /// deduplication.
  std::array<FlatPolyType, s_n_expr_linear> m_poly_table_flat_linear_nodupes;
  /// @brief Lookup table mapping unique linear volume polynomials to (row, k)
  /// entries.
  std::array<RepeatingTableI, s_n_expr_linear>
      m_poly_table_flat_linear_ijs_table;

  // Bilinear (matrix) face expressions
  /// @brief Polynomial tables for bilinear face expressions (non-lifted).
  std::array<FlatPolyType, s_n_face_expr_bilinear> m_poly_table_face_flat;
  /// @brief Unique polynomials for bilinear face expressions.
  std::array<FlatPolyType, s_n_face_expr_bilinear>
      m_poly_table_face_flat_nodupes;
  /// @brief Lookup table for bilinear face polynomials.
  std::array<RepeatingTableIJ, s_n_face_expr_bilinear>
      m_poly_table_face_flat_ijs_table;

  // Linear (RHS) face expressions
  /// @brief Polynomial tables for linear face expressions (non-lifted).
  std::array<FlatPolyType, s_n_face_expr_linear> m_poly_table_face_flat_linear;
  /// @brief Unique polynomials for linear face expressions.
  std::array<FlatPolyType, s_n_face_expr_linear>
      m_poly_table_face_flat_linear_nodupes;
  /// @brief Lookup table for linear face polynomials.
  std::array<RepeatingTableI, s_n_face_expr_linear>
      m_poly_table_face_flat_linear_ijs_table;

  // Lifted (neighbor-dependent) bilinear face expressions
  /// @brief Uncompressed polynomial tables for lifted bilinear face
  /// expressions.
  std::array<FlatPolyTypeLifted, s_n_face_expr_bilinear>
      m_poly_table_face_lifted_flat;
  /// @brief Compressed and gathered version of `m_poly_table_face_lifted_flat`.
  std::array<CompressedListGatheredPoly, s_n_face_expr_bilinear>
      m_poly_table_face_lifted_gathered;
  /// @brief Unique polynomials for lifted bilinear face expressions, after
  /// gathering and deduplication.
  std::array<CompressedListGatheredPoly, s_n_face_expr_bilinear>
      m_poly_table_face_lifted_gathered_nodupes;
  /// @brief Lookup table for lifted bilinear face polynomials.
  std::array<RepeatingTableIJ, s_n_face_expr_bilinear>
      m_poly_table_face_lifted_gathered_ijs_table;

  /**
   * @brief A table mapping a unique integer ID to a monomial exponent array.
   * Used to evaluate the mapping-dependent parts of gathered monomials.
   */
  std::vector<std::array<uint8_t, dim * 2>> m_eva_idx_table;
  /**
   * @brief Stores the unique "gathered" parts of monomials.
   * Each row corresponds to a `gather_id` and contains a list of `(coefficient,
   * eval_id)` pairs, representing a sum like \f$\sum_i c_i M_i\f$, where
   * \f$M_i\f$ is an evaluation monomial and eval_id points to a row of
   * m_eva_idx_table.
   */
  datastructure::CrsMap<std::pair<double, uint16_t>, index_t> m_gathered_monos;

  /// @brief Buffer storing the computed values of the gathered parts (from
  /// `m_gathered_monos`) for the current face.
  std::vector<double> m_gather_coef;
  /// @brief Buffer storing the computed values of the unique evaluation
  /// monomials (from `m_eva_idx_table`) for the current face.
  std::vector<double> m_eval_table_ext;

  /// @brief Stores the number of polynomial components for each bilinear volume
  /// expression.
  std::array<Eigen::Index, s_n_expr_bilinear> m_npoly_comps_volume;
  /// @brief Stores the number of polynomial components for each linear volume
  /// expression.
  std::array<Eigen::Index, s_n_expr_linear> m_npoly_comps_volume_linear;
  /// @brief Stores the number of polynomial components for each bilinear face
  /// expression.
  std::array<Eigen::Index, s_n_face_expr_bilinear> m_npoly_comps_face;
  /// @brief Stores the number of polynomial components for each linear face
  /// expression.
  std::array<Eigen::Index, s_n_face_expr_linear> m_npoly_comps_face_linear;
};

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
WeakFormIntegratorQFree<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::FlatPolyType
WeakFormIntegratorQFree<MeshType, FeExpressionTuple, FeExpressionFaceTuple>::
    compress(const datastructure::CrsMapUncompressed<WeakFormIntegratorQFree<
                 MeshType,
                 FeExpressionTuple,
                 FeExpressionFaceTuple>::MonoType>& uncompressed_table) {
  // compress the table
  const auto compr_table_uncompr_monos =
      uncompressed_table.template compress<index_t>();
  // compress the monomials
  FlatPolyType compr_table_compr_monos;
  compr_table_compr_monos.indices() = compr_table_uncompr_monos.indices();
  std::array<std::size_t, dim> exp;
  for (const auto& mono : compr_table_uncompr_monos.data()) {
    for (std::size_t d = 0; d < dim; ++d) {
      exp[d] = mono.exp()[d];
    }
    compr_table_compr_monos.data().emplace_back(
        mono.coef(), monomial::getLinearIndex<dim, std::size_t>(exp));
  }
  return compr_table_compr_monos;
};

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
WeakFormIntegratorQFree<MeshType, FeExpressionTuple, FeExpressionFaceTuple>::
    WeakFormIntegratorQFree(
        const MeshType& mesh,
        CellManager<MeshType, FeType>& cell_manager,
        const FeExpressionTuple& fe_expression,
        const FeExpressionFaceTuple& fe_expression_face)
    : WeakFormIntegratorBaseType(
          mesh, cell_manager, fe_expression, fe_expression_face) {
  const Eigen::Index n_dof_loc = this->m_fe_space.getBasis().size();

  // Cache polynomials for all expressions in reference configuration.
  // The coefficient from the physical mapping is applied on the fly during
  // integration via evaluatePolyCoef. Bilinear forms loop over (bj,bi,j,i);
  // linear (RHS) forms loop over (bi,i) only -- no trial function.
  const auto [bilinear_exprs, linear_exprs] =
      internal::split_expression_tuple(fe_expression);

  vutils::for_each_idxed(
      bilinear_exprs, [this, n_dof_loc](const auto& expr, std::size_t idx) {
        datastructure::CrsMapUncompressed<MonoType> poly_table_tmp;
        std::size_t poly_idx = 0;
        for (Eigen::Index bj = 0; bj < s_n_blocks; ++bj) {
          for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
            for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
              for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
                const Eigen::Matrix<PolyType, 1, -1> poly_comps =
                    expr->evaluatePoly(this->m_fe_values, j, i, bj, bi)
                        .unaryExpr([](const auto& p) {
                          return p.template to<double>();
                        });
                m_npoly_comps_volume[idx] = poly_comps.size();
                for (Eigen::Index k = 0; k < poly_comps.size(); ++k) {
                  auto& row = poly_table_tmp.getRow(poly_idx);
                  for (const auto& monomial : poly_comps[k].data()) {
                    row.push_back(monomial);
                  }
                  poly_idx++;
                }
              }
            }
          }
        }
        m_poly_table_flat[idx] = compress(poly_table_tmp);
      });

  vutils::for_each_idxed(
      linear_exprs, [this, n_dof_loc](const auto& expr, std::size_t idx) {
        datastructure::CrsMapUncompressed<MonoType> poly_table_tmp;
        std::size_t poly_idx = 0;
        for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
          for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
            const Eigen::Matrix<PolyType, 1, -1> poly_comps =
                expr->evaluatePoly(this->m_fe_values, 0, i, 0, bi)
                    .unaryExpr(
                        [](const auto& p) { return p.template to<double>(); });
            m_npoly_comps_volume_linear[idx] = poly_comps.size();
            for (Eigen::Index k = 0; k < poly_comps.size(); ++k) {
              auto& row = poly_table_tmp.getRow(poly_idx);
              for (const auto& monomial : poly_comps[k].data()) {
                row.push_back(monomial);
              }
              poly_idx++;
            }
          }
        }
        m_poly_table_flat_linear[idx] = compress(poly_table_tmp);
      });

  // Face expressions: bilinear forms may need neighbor mapping (lifted
  // polynomials); linear forms use local test basis only (non-lifted).
  const auto [bilinear_face_exprs, linear_face_exprs] =
      internal::split_expression_tuple(fe_expression_face);

  vutils::for_each_idxed(
      bilinear_face_exprs,
      [this, n_dof_loc](const auto& expr, std::size_t idx) {
        using PolyMatType = std::decay_t<decltype(expr->evaluatePoly(
            this->m_fe_values, 0, 0, 0, 0))>;
        constexpr auto expr_poly_dim = PolyMatType::Scalar::dim;

        using MonoTypeCurr =
            std::conditional_t<expr_poly_dim == dim, MonoType, MonoTypeLifted>;
        datastructure::CrsMapUncompressed<MonoTypeCurr> poly_table_tmp;
        std::size_t poly_idx = 0;
        for (Eigen::Index bj = 0; bj < s_n_blocks; ++bj) {
          for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
            for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
              for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
                using ExprPolyType = std::conditional_t<
                    expr_poly_dim == dim, PolyType, PolyTypeLifted>;
                const Eigen::Matrix<ExprPolyType, 1, -1> poly_comps =
                    expr->evaluatePoly(this->m_fe_values, j, i, bj, bi)
                        .unaryExpr([](const auto& p) {
                          return p.template to<double>();
                        });
                m_npoly_comps_face[idx] = poly_comps.size();
                for (Eigen::Index k = 0; k < poly_comps.size(); ++k) {
                  auto& row = poly_table_tmp.getRow(poly_idx);
                  for (const auto& monomial : poly_comps[k].data()) {
                    row.push_back(monomial);
                  }
                  poly_idx++;
                }
              }
            }
          }
        }

        if constexpr (expr_poly_dim == dim) {
          m_poly_table_face_flat[idx] = compress(poly_table_tmp);
        } else {
          // compressing lifted monomials is more complex, we first have
          // to save them all, than apply gathering
          m_poly_table_face_lifted_flat[idx] =
              poly_table_tmp.template compress<index_t>();
        }
      });

  vutils::for_each_idxed(
      linear_face_exprs, [this, n_dof_loc](const auto& expr, std::size_t idx) {
        datastructure::CrsMapUncompressed<MonoType> poly_table_tmp;
        std::size_t poly_idx = 0;
        for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
          for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
            const Eigen::Matrix<PolyType, 1, -1> poly_comps =
                expr->evaluatePoly(this->m_fe_values, 0, i, 0, bi)
                    .unaryExpr(
                        [](const auto& p) { return p.template to<double>(); });
            m_npoly_comps_face_linear[idx] = poly_comps.size();
            for (Eigen::Index k = 0; k < poly_comps.size(); ++k) {
              auto& row = poly_table_tmp.getRow(poly_idx);
              for (const auto& monomial : poly_comps[k].data()) {
                row.push_back(monomial);
              }
              poly_idx++;
            }
          }
        }
        m_poly_table_face_flat_linear[idx] = compress(poly_table_tmp);
      });
  // speed-up polynomial evaluation by gathering common monomials
  gatherLiftedMonomials();
  // often polynomials are repeated in a local matrix
  // we find out where are the repetitions and build a table
  // with one of each kind of polynomial and a table with the
  // list of entriens where it should be put
  buildLookupTables();
}

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
void WeakFormIntegratorQFree<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::buildLookupTables() {
  const Eigen::Index n_dof_loc = this->m_fe_space.getBasis().size();

  // Bilinear (matrix) polynomial tables: slice is (bj,bi,j,i,k).
  // Apply the same deduplication to volume, face, and lifted-face tables.
  const auto bilinear_tables = std::tuple(
      std::tuple(
          &m_poly_table_flat,          //
          &m_poly_table_flat_nodupes,  //
          &m_poly_table_flat_ijs_table),
      std::tuple(
          &m_poly_table_face_flat,          //
          &m_poly_table_face_flat_nodupes,  //
          &m_poly_table_face_flat_ijs_table),
      std::tuple(
          &m_poly_table_face_lifted_gathered,
          &m_poly_table_face_lifted_gathered_nodupes,
          &m_poly_table_face_lifted_gathered_ijs_table));

  vutils::for_each(bilinear_tables, [n_dof_loc, this](auto tpts) {
    auto tpt = std::get<0>(tpts);
    auto tpt_nodup = std::get<1>(tpts);
    auto tpt_ijk = std::get<2>(tpts);
    for (std::size_t exi = 0; exi < tpt->size(); ++exi) {
      using MonomialType = std::decay_t<decltype((*tpt)[0][0][0])>;
      using PolynomialType = std::vector<MonomialType>;
      const auto npolys = (*tpt)[exi].size();
      const auto slice_size = n_dof_loc * n_dof_loc * s_n_blocks * s_n_blocks;
      const auto n_k_comps = npolys / slice_size;

      index_t poly_idx = 0;
      std::vector<index_t> keep_idxs;
      datastructure::CrsMapUncompressed<TypeIJ> table;
      std::map<PolynomialType, std::size_t> unq_polys;
      // dummy just to compute automatically the `kbibj` offset
      Eigen::Tensor<double, 3> dummy(n_k_comps, s_n_blocks, s_n_blocks);
      for (Eigen::Index bj = 0; bj < s_n_blocks; ++bj) {
        for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
          for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
            for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
              for (Eigen::Index k = 0; k < n_k_comps; ++k) {
                const auto kbibj = &dummy(k, bi, bj) - dummy.data();
                const TypeIJ ij = {
                    i * s_n_blocks + bi, j * s_n_blocks + bj, kbibj};
                PolynomialType poly;
                for (auto mono : (*tpt)[exi][poly_idx]) {
                  poly.push_back(mono);
                }
                std::sort(poly.begin(), poly.end());
                if (poly.size()) {
                  const auto [it, inserted] =
                      unq_polys.emplace(poly, unq_polys.size());
                  table.getRow(it->second).push_back(ij);
                  if (inserted) {
                    keep_idxs.push_back(poly_idx);
                  }
                }
                poly_idx++;
              }
            }
          }
        }
      }

      (*tpt_nodup)[exi] = (*tpt)[exi].slice(keep_idxs);
      (*tpt_ijk)[exi] = table.template compress<index_t>();
    }
  });

  // Linear (RHS) polynomial tables: slice is (bi,i,k) -- no trial index.
  const auto linear_tables = std::tuple(
      std::tuple(
          &m_poly_table_flat_linear, &m_poly_table_flat_linear_nodupes,
          &m_poly_table_flat_linear_ijs_table),
      std::tuple(
          &m_poly_table_face_flat_linear,
          &m_poly_table_face_flat_linear_nodupes,
          &m_poly_table_face_flat_linear_ijs_table));

  vutils::for_each(linear_tables, [n_dof_loc, this](auto tpts) {
    auto tpt = std::get<0>(tpts);
    auto tpt_nodup = std::get<1>(tpts);
    auto tpt_i = std::get<2>(tpts);
    for (std::size_t exi = 0; exi < tpt->size(); ++exi) {
      using MonomialType = std::decay_t<decltype((*tpt)[0][0][0])>;
      using PolynomialType = std::vector<MonomialType>;
      const auto npolys = (*tpt)[exi].size();
      const auto slice_size = n_dof_loc * s_n_blocks;
      const auto n_k_comps = npolys / slice_size;

      index_t poly_idx = 0;
      std::vector<index_t> keep_idxs;
      datastructure::CrsMapUncompressed<TypeI> table;
      std::map<PolynomialType, std::size_t> unq_polys;
      // dummy to compute kbi offset in (k, bi) layout
      Eigen::Tensor<double, 2> dummy(n_k_comps, s_n_blocks);
      for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
        for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
          for (Eigen::Index k = 0; k < n_k_comps; ++k) {
            const auto kbi = &dummy(k, bi) - dummy.data();
            const TypeI i_entry = {i * s_n_blocks + bi, kbi};
            PolynomialType poly;
            for (auto mono : (*tpt)[exi][poly_idx]) {
              poly.push_back(mono);
            }
            std::sort(poly.begin(), poly.end());
            if (poly.size()) {
              const auto [it, inserted] =
                  unq_polys.emplace(poly, unq_polys.size());
              table.getRow(it->second).push_back(i_entry);
              if (inserted) {
                keep_idxs.push_back(poly_idx);
              }
            }
            poly_idx++;
          }
        }
      }

      (*tpt_nodup)[exi] = (*tpt)[exi].slice(keep_idxs);
      (*tpt_i)[exi] = table.template compress<index_t>();
    }
  });
}

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
std::array<
    std::vector<typename WeakFormIntegratorQFree<
        MeshType,
        FeExpressionTuple,
        FeExpressionFaceTuple>::GatheredPolynomial>,
    WeakFormIntegratorQFree<
        MeshType,
        FeExpressionTuple,
        FeExpressionFaceTuple>::s_n_face_expr_bilinear>
WeakFormIntegratorQFree<MeshType, FeExpressionTuple, FeExpressionFaceTuple>::
    gatherUncompressedLiftedMonomials() {
  // gather the lifted monomials
  std::array<std::vector<GatheredPolynomial>, s_n_face_expr_bilinear>
      gathered_monos_table;
  for (std::size_t i = 0; i < m_poly_table_face_lifted_flat.size(); ++i) {
    const auto& old_table = m_poly_table_face_lifted_flat[i];
    for (index_t poly_id = 0; poly_id < old_table.size(); ++poly_id) {
      GatheredPolynomial gathered_poly;
      for (const auto& mono : old_table[poly_id]) {
        // in the monomial exponent, split the first dim components (the ones
        // that must be integrated and with respect to which we gather), and
        // the evaluation components (the last 2 * dim ones, which come from
        // the cartesian mapping)
        std::array<uint32_t, dim> int_ids;
        for (std::size_t d = 0; d < dim; ++d) {
          int_ids[d] = mono.exp()[d];
        }
        std::array<uint8_t, dim * 2> eva_ids;
        for (std::size_t d = 0; d < dim * 2; ++d) {
          eva_ids[d] = mono.exp()[d + dim];
        }
        const auto lin_id = monomial::getLinearIndex<dim, uint32_t>(int_ids);
        if (lin_id > std::numeric_limits<uint16_t>::max()) {
          throw std::length_error(
              "QFree: polynomial degree too high for the 16-bit monomial "
              "index, use the Simplexify integrator");
        }
        const uint16_t int_id = lin_id;

        // search among gathered monomials if we already have
        // a monomial with the common term
        std::size_t mono_id = -1;
        for (std::size_t j = 0; j < gathered_poly.size(); ++j) {
          if (gathered_poly[j].integr_id == int_id) {
            mono_id = j;
            break;
          }
        }
        if (mono_id == std::size_t(-1)) {
          // if the common term is not present, we add a new term
          gathered_poly.push_back(GatheredMonomial<dim>{
              .integr_id = int_id,
              .evalut_id = {0},
              .gather = {{mono.coef(), eva_ids}}});
        } else {
          // the term is already presend, we append the non-common part
          gathered_poly[mono_id].gather.push_back({mono.coef(), eva_ids});
        }
      }
      // extract for each gathered monomial the common part in the
      // gathered part. E.g. x(ab + a) -> xa(b + 1)
      for (auto& mono : gathered_poly) {
        std::array<uint8_t, dim * 2> min_id;
        min_id.fill(255);
        // find the common part
        for (const auto& c : mono.gather) {
          for (std::size_t d = 0; d < dim * 2; ++d) {
            min_id[d] = std::min(min_id[d], c.second[d]);
          }
        }
        // remove the common part from the gathered
        mono.evalut_id = min_id;
        for (auto& c : mono.gather) {
          for (std::size_t d = 0; d < dim * 2; ++d) {
            c.second[d] -= min_id[d];
          }
        }
      }
      gathered_monos_table[i].push_back(gathered_poly);
    }
  }
  return gathered_monos_table;
}

// Builds a unique evaluation coefficient table from all gathered monomials.
template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
std::vector<std::array<
    uint8_t,
    WeakFormIntegratorQFree<
        MeshType,
        FeExpressionTuple,
        FeExpressionFaceTuple>::dim *
        2>>
WeakFormIntegratorQFree<MeshType, FeExpressionTuple, FeExpressionFaceTuple>::
    buildUniqueEvaTableLiftedMonomials(
        const std::array<
            std::vector<GatheredPolynomial>,
            s_n_face_expr_bilinear>& gathered_monos_table) {
  std::set<std::array<uint8_t, dim * 2>> eva_set;
  for (const auto& gathered_monos : gathered_monos_table) {
    for (const auto& poly : gathered_monos) {
      for (const auto& mono : poly) {
        eva_set.insert(mono.evalut_id);
        for (const auto& entry : mono.gather) {
          eva_set.insert(entry.second);
        }
      }
    }
  }
  return std::vector<std::array<uint8_t, dim * 2>>(
      eva_set.begin(), eva_set.end());
}

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
void WeakFormIntegratorQFree<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::
    compressGatheredLiftedPolynomials(
        const std::array<
            std::vector<GatheredPolynomial>,
            s_n_face_expr_bilinear>& gathered_monos_table) {
  if (m_eva_idx_table.size() > std::numeric_limits<uint16_t>::max()) {
    throw std::length_error(
        "QFree: too many evaluation monomials for the 16-bit index, use the "
        "Simplexify integrator");
  }
  // compress the monomials, consists in two steps
  // 1. the GatheredMonomial becomes a CompressedGatheredMonomial
  // 2. find the unique gather coefficients needed for the compressed monos
  using GatheredPolynomialCoef = std::vector<std::pair<double, uint16_t>>;
  std::map<GatheredPolynomialCoef, uint32_t> gather_table;
  using CompressedGatheredPolynomial = std::vector<CompressedGatheredMonomial>;
  std::array<std::vector<CompressedGatheredPolynomial>, s_n_face_expr_bilinear>
      compr_gathered_monos_table;
  for (std::size_t expr_id = 0; expr_id < compr_gathered_monos_table.size();
       ++expr_id) {
    auto& compr_gathered_monos = compr_gathered_monos_table[expr_id];
    compr_gathered_monos.resize(gathered_monos_table[expr_id].size());
    for (std::size_t i = 0; i < gathered_monos_table[expr_id].size(); ++i) {
      const auto& poly = gathered_monos_table[expr_id][i];
      compr_gathered_monos[i].resize(poly.size());
      for (std::size_t j = 0; j < poly.size(); ++j) {
        const auto& mono = poly[j];
        auto& compr_mono = compr_gathered_monos[i][j];
        compr_mono.integr_id = mono.integr_id;
        // transform the exponent array into a index
        const auto it = std::lower_bound(
            m_eva_idx_table.begin(), m_eva_idx_table.end(), mono.evalut_id);
        assert(it != m_eva_idx_table.end());
        assert(*it == mono.evalut_id);
        compr_mono.evalut_id = std::distance(m_eva_idx_table.begin(), it);
        // transform the gather part into a index
        // this is done by suitably updating the gather_table
        std::vector<std::pair<double, uint16_t>> sorted_gather;
        for (const auto& [coef, eval_id] : mono.gather) {
          const auto eval_it = std::lower_bound(
              m_eva_idx_table.begin(), m_eva_idx_table.end(), eval_id);
          assert(eval_it != m_eva_idx_table.end());
          assert(*eval_it == eval_id);
          sorted_gather.push_back(
              {coef, std::distance(m_eva_idx_table.begin(), eval_it)});
        }
        std::sort(sorted_gather.begin(), sorted_gather.end());
        const auto [gather_it, inserted] =
            gather_table.emplace(sorted_gather, (uint32_t)gather_table.size());
        compr_mono.gather_id = gather_it->second;
      }
    }

    m_poly_table_face_lifted_gathered[expr_id] =
        CompressedListGatheredPoly{compr_gathered_monos_table[expr_id]};
  }
  if (gather_table.size() > std::numeric_limits<uint32_t>::max()) {
    throw std::length_error("QFree: gather table exceeds the 32-bit index");
  }
  // compress the gather table
  std::vector<GatheredPolynomialCoef> gather_table_flat(gather_table.size());
  for (const auto& [gather, id] : gather_table) {
    gather_table_flat[id] = gather;
  }
  m_gathered_monos = decltype(m_gathered_monos)(gather_table_flat);
}

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
void WeakFormIntegratorQFree<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::gatherLiftedMonomials() {
  const auto gathered_monos_table = gatherUncompressedLiftedMonomials();
  // find all the unique coefficients of the evaluate part
  m_eva_idx_table = buildUniqueEvaTableLiftedMonomials(gathered_monos_table);
  // compress the gathered monomials
  compressGatheredLiftedPolynomials(gathered_monos_table);
}

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
void WeakFormIntegratorQFree<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::integrateVolumeCell(const double* aints_data) {
  Profiler::start("integrate-volume-qfree");
  const double jac_det = this->m_mapping->jacobianDet({});
  std::vector<double> buffer;

  const auto [bilinear_exprs, linear_exprs] =
      internal::split_expression_tuple(this->m_fe_expression);

  vutils::for_each_idxed(
      bilinear_exprs, [this, jac_det, aints_data, &buffer](
                          const auto& expr, Eigen::Index expr_id) {
        {
          const auto& table = m_poly_table_flat_nodupes[expr_id];
          buffer.resize(table.size());
          for (index_t i = 0; i < table.size(); ++i) {
            double integral = 0.0;
            for (const auto mono : table[i]) {
              integral += mono.coef * aints_data[mono.integr_id];
            }
            buffer[i] = integral;
          }
        }
        expr->precompute(this->m_fe_values, this->m_cell_manager.getCells());
        const auto& table = m_poly_table_flat_ijs_table[expr_id];

        Profiler::start("evaluatePolyCoef+cacheVolume");
        const auto K = m_npoly_comps_volume[expr_id];
        Eigen::Tensor<double, 3> coefs(K, s_n_blocks, s_n_blocks);
        for (Eigen::Index bj = 0; bj < s_n_blocks; ++bj) {
          for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
            const auto coef = expr->evaluatePolyCoef(
                *(this->m_mapping), this->m_fe_values, bj, bi);
            assert(coef.size() == K);
            assert(coef.rows() == 1);
            for (Eigen::Index k = 0; k < K; ++k) {
              coefs(k, bi, bj) = coef(0, k);
            }
          }
        }
        Profiler::stop("evaluatePolyCoef+cacheVolume");

        for (index_t pid = 0; pid < table.size(); ++pid) {
          const auto integral = jac_det * buffer[pid];
          for (const auto ijk : table[pid]) {
            this->m_integrals(ijk[0], ijk[1], expr_id) +=
                coefs.data()[ijk[2]] * integral;
          }
        }
      });

  if constexpr (s_n_expr_linear > 0) {
    vutils::for_each_idxed(
        linear_exprs, [this, jac_det, aints_data, &buffer](
                          const auto& expr, Eigen::Index expr_id) {
          {
            const auto& table = m_poly_table_flat_linear_nodupes[expr_id];
            buffer.resize(table.size());
            for (index_t i = 0; i < table.size(); ++i) {
              double integral = 0.0;
              for (const auto mono : table[i]) {
                integral += mono.coef * aints_data[mono.integr_id];
              }
              buffer[i] = integral;
            }
          }
          expr->precompute(this->m_fe_values, this->m_cell_manager.getCells());
          const auto& table = m_poly_table_flat_linear_ijs_table[expr_id];

          const auto K = m_npoly_comps_volume_linear[expr_id];
          Eigen::Tensor<double, 2> coefs(K, s_n_blocks);
          for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
            const auto coef = expr->evaluatePolyCoef(
                *(this->m_mapping), this->m_fe_values, 0, bi);
            assert(coef.size() == K);
            assert(coef.rows() == 1);
            for (Eigen::Index k = 0; k < K; ++k) {
              coefs(k, bi) = coef(0, k);
            }
          }

          for (index_t pid = 0; pid < table.size(); ++pid) {
            const auto integral = jac_det * buffer[pid];
            for (const auto ij : table[pid]) {
              this->m_rhs(ij[0], expr_id) += coefs.data()[ij[1]] * integral;
            }
          }
        });
  }

  Profiler::stop("integrate-volume-qfree");
}

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
double
WeakFormIntegratorQFree<MeshType, FeExpressionTuple, FeExpressionFaceTuple>::
    updateFaceNormalAndGetNanson() {
  const double jac_det = this->m_mapping->jacobianDet({});
  const auto jac = this->m_mapping->getJacobian();
  const auto& cell = this->getCell(this->m_cell_id);
  const Eigen::Vector<double, dim> ns = cell.normals().col(this->m_face_id);
  const Eigen::Vector<double, dim> Fns = jac.array() * ns.array();
  this->m_fe_values.setFaceNormal(ns);
  // ||JF^-TN||, where F jacobian of ref-to-physic, J is |det(F)|,
  // N unit outer in ref. By exploiting linearity and F is diagonal we have
  // J/||Fn||, where n is the unit normal in physical space. See:
  // https://en.wikipedia.org/wiki/Finite_strain_theory#Transformation_of_a_surface_and_volume_element
  const double nanson = jac_det / Fns.norm();
  return nanson;
}

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
void WeakFormIntegratorQFree<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::precomputeMonomialCoefsForFace() {
  Profiler::start("integrate::precomputeMonomialCoefsForFace::pt1");
  const Eigen::Matrix<double, dim, 2> neigh_map = computeRefToNeighRefMap();
  Eigen::Matrix<double, dim * 2, -1> eval_table(dim * 2, 32);
  eval_table.col(0) = Eigen::VectorXd::Ones(dim * 2);
  eval_table.col(1) =
      Eigen::Map<const Eigen::VectorXd>(neigh_map.data(), dim * 2);
  for (Eigen::Index i = 2; i < eval_table.cols(); ++i) {
    eval_table.col(i) =
        eval_table.col(i - 1).array() * eval_table.col(1).array();
  }
  m_eval_table_ext.resize(m_eva_idx_table.size());
  std::fill(m_eval_table_ext.begin(), m_eval_table_ext.end(), 1.0);
  for (std::size_t i = 0; i < m_eval_table_ext.size(); ++i) {
    for (std::size_t d = 0; d < 2 * dim; ++d) {
      m_eval_table_ext[i] *= eval_table(d, m_eva_idx_table[i][d]);
    }
  }
  Profiler::stop("integrate::precomputeMonomialCoefsForFace::pt1");

  Profiler::start("integrate::precomputeMonomialCoefsForFace::pt2");
  m_gather_coef.resize(m_gathered_monos.size());
  std::fill(m_gather_coef.begin(), m_gather_coef.end(), 0.0);
  for (std::size_t i = 0; i < m_gather_coef.size(); ++i) {
    for (const auto& [coef, id] : m_gathered_monos[i]) {
      m_gather_coef[i] += coef * m_eval_table_ext[id];
    }
  }
  Profiler::stop("integrate::precomputeMonomialCoefsForFace::pt2");
}

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
void WeakFormIntegratorQFree<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::
    integrateFaceCell(const double* eints_data, double nanson) {
  std::vector<double> buffer;
  const auto [bilinear_face_exprs, linear_face_exprs] =
      internal::split_expression_tuple(this->m_fe_expression_face);

  vutils::for_each_idxed(
      bilinear_face_exprs, [this, nanson, eints_data, &buffer](
                               const auto& expr, Eigen::Index expr_id) {
        using PolyMatType = std::decay_t<decltype(expr->evaluatePoly(
            this->m_fe_values, 0, 0, 0, 0))>;
        constexpr auto expr_poly_dim = PolyMatType::Scalar::dim;

        auto curr_integral = this->getCurrFaceIntegral(expr, expr_id);
        if (!curr_integral.size()) {
          return;
        }

        // pre-compute integrals of monomials
        Profiler::start("integrate::integrateFaceCell::init");
        if constexpr (expr_poly_dim == dim) {
          const auto& table = m_poly_table_face_flat_nodupes[expr_id];
          buffer.resize(table.size());
          for (index_t i = 0; i < table.size(); ++i) {
            double integral = 0.0;
            for (const auto mono : table[i]) {
              integral += mono.coef * eints_data[mono.integr_id];
            }
            buffer[i] = integral;
          }
        } else {
          const auto& table =
              m_poly_table_face_lifted_gathered_nodupes[expr_id];
          buffer.resize(table.size());
          for (index_t i = 0; i < table.size(); ++i) {
            double integral = 0.0;
            for (const auto mono : table[i]) {
              integral += m_gather_coef[mono.gather_id] *
                          m_eval_table_ext[mono.evalut_id] *
                          eints_data[mono.integr_id];
            }
            buffer[i] = integral;
          }
        }
        Profiler::stop("integrate::integrateFaceCell::init");

        // prepare buffer of coefficients with suitable duplicates
        // (the look-up is more expensive than putting everything in cache)
        Profiler::start("integrate::integrateFaceCell::cache");
        const auto K = m_npoly_comps_face[expr_id];
        Eigen::Tensor<double, 3> coefs(K, s_n_blocks, s_n_blocks);
        for (Eigen::Index bj = 0; bj < s_n_blocks; ++bj) {
          for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
            const auto coef = expr->evaluatePolyCoef(
                *(this->m_mapping), this->m_fe_values, bj, bi);
            assert(coef.size() == K);
            assert(coef.rows() == 1);
            for (Eigen::Index k = 0; k < K; ++k) {
              coefs(k, bi, bj) = coef(0, k);
            }
          }
        }
        Profiler::stop("integrate::integrateFaceCell::cache");

        // actually compute the integrals by combining integrals of the
        // monomials and their coefficient
        Profiler::start("integrate::integrateFaceCell::eval");
        using TableType = std::decay_t<std::conditional_t<
            expr_poly_dim == dim, decltype(m_poly_table_face_flat_ijs_table[0]),
            decltype(m_poly_table_face_lifted_gathered_ijs_table[0])>>;
        const TableType* table = nullptr;
        if constexpr (expr_poly_dim == dim) {
          table = &m_poly_table_face_flat_ijs_table[expr_id];
        } else {
          table = &m_poly_table_face_lifted_gathered_ijs_table[expr_id];
        }
        for (index_t pid = 0; pid < (*table).size(); ++pid) {
          const auto integral = nanson * buffer[pid];
          for (const auto ijk : (*table)[pid]) {
            curr_integral(ijk[0], ijk[1]) += coefs.data()[ijk[2]] * integral;
          }
        }
        Profiler::stop("integrate::integrateFaceCell::eval");
      });

  if constexpr (s_n_face_expr_linear > 0) {
    vutils::for_each_idxed(
        linear_face_exprs, [this, nanson, eints_data, &buffer](
                               const auto& expr, Eigen::Index expr_id) {
          auto curr_rhs = this->getCurrFaceRhs(expr, expr_id);
          if (!curr_rhs.size()) {
            return;
          }

          const auto& table = m_poly_table_face_flat_linear_nodupes[expr_id];
          buffer.resize(table.size());
          for (index_t i = 0; i < table.size(); ++i) {
            double integral = 0.0;
            for (const auto mono : table[i]) {
              integral += mono.coef * eints_data[mono.integr_id];
            }
            buffer[i] = integral;
          }

          const auto K = m_npoly_comps_face_linear[expr_id];
          Eigen::Tensor<double, 2> coefs(K, s_n_blocks);
          for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
            const auto coef = expr->evaluatePolyCoef(
                *(this->m_mapping), this->m_fe_values, 0, bi);
            assert(coef.size() == K);
            assert(coef.rows() == 1);
            for (Eigen::Index k = 0; k < K; ++k) {
              coefs(k, bi) = coef(0, k);
            }
          }

          const auto& ij_table =
              m_poly_table_face_flat_linear_ijs_table[expr_id];
          for (index_t pid = 0; pid < ij_table.size(); ++pid) {
            const auto integral = nanson * buffer[pid];
            for (const auto ij : ij_table[pid]) {
              curr_rhs(ij[0]) += coefs.data()[ij[1]] * integral;
            }
          }
        });
  }
}

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
void WeakFormIntegratorQFree<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::integrate(index_t cell_id) {
  this->preallocate(cell_id);
  auto& cell = this->getCell(this->m_cell_id, true);

  // TODO: change integration P/Q depending of polynomial type
  const auto order = std::max(this->m_order, this->m_order_face);
  Profiler::start("integrate::integrateMonomialsQFree");
  const auto integrateMonomials =
      qfree::integrateMonomialsQFree<true, false, dim, double, index_t>;
  const auto [aints, eints] = integrateMonomials(cell, order);
  Profiler::stop("integrate::integrateMonomialsQFree");

  integrateVolumeCell(aints.begin());

  const auto eints_data = eints.begin();
  const auto slice_dim = aints.numel();
  for (this->m_face_id = 0; this->m_face_id < cell.nfaces();
       ++this->m_face_id) {
    this->findCellNeigh();
    const double* eints_curr_data = eints_data + this->m_face_id * slice_dim;
    const double nanson = updateFaceNormalAndGetNanson();
    Profiler::start("integrate::precomputeMonomialCoefsForFace");
    precomputeMonomialCoefsForFace();
    Profiler::stop("integrate::precomputeMonomialCoefsForFace");
    Profiler::start("integrate::integrateFaceCell");
    integrateFaceCell(eints_curr_data, nanson);
    Profiler::stop("integrate::integrateFaceCell");
  }

  this->applyBasisScaling();
}

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_QFREE_HPP_
