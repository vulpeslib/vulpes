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

#ifndef VULPES_ASSEMBLE_INTEGRATOR_QFREE_HPP_
#define VULPES_ASSEMBLE_INTEGRATOR_QFREE_HPP_

#include <algorithm>
#include <map>
#include <set>
#include <tuple>
#include <vector>

#include <unsupported/Eigen/CXX11/Tensor>

#include "vulpes/assemble/integrator_base.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/quadrature/qfree.hpp"

namespace vulpes {
namespace assemble {

template <std::size_t Dim>
struct GatheredMonomial {
  uint16_t integr_id;
  std::array<uint8_t, Dim * 2> evalut_id;
  std::vector<std::pair<double, std::array<uint8_t, Dim * 2>>> gather;
};

struct CompressedMonomial {
  double coef;
  std::size_t integr_id;

  bool operator<(const CompressedMonomial& other) const {
    return std::tie(coef, integr_id) < std::tie(other.coef, other.integr_id);
  }
};

struct CompressedGatheredMonomial {
  uint16_t integr_id;
  uint16_t evalut_id;
  uint32_t gather_id;

  bool operator<(const CompressedGatheredMonomial& other) const {
    return std::tie(integr_id, evalut_id, gather_id) <
           std::tie(other.integr_id, other.evalut_id, other.gather_id);
  }
};

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple = std::tuple<>>
class WeakFormIntegratorQFree : public WeakFormIntegratorBase<
                                    MeshType,
                                    FeExpressionTuple,
                                    FeExpressionFaceTuple> {
 public:
  using WeakFormIntegratorBaseType = WeakFormIntegratorBase<
      MeshType,
      FeExpressionTuple,
      FeExpressionFaceTuple>;
  static inline constexpr std::size_t dim = MeshType::self_dim;
  static inline constexpr uint32_t s_n_expr =
      WeakFormIntegratorBaseType::s_n_expr;
  static inline constexpr uint32_t s_n_face_expr =
      WeakFormIntegratorBaseType::s_n_face_expr;

  using FeType = std::remove_pointer_t<
      std::tuple_element_t<0, FeExpressionTuple>>::FeSpaceType;
  using PolyType = FeType::FeSpaceType::PolynomialFast;
  using MonoType = PolyType::MonomialType;
  // when considering the neighbour polynomial, the basis polynomial
  // is lifted in a higher dimensional space to account for the mapping
  // into the neigh bounding box (2*dim extra dimensions: diag(J) + transl)
  using PolyTypeLifted =
      std::decay_t<decltype(PolyType{}.template liftDimension<0, 2 * dim>())>;
  using MonoTypeLifted = PolyTypeLifted::MonomialType;
  using index_t = typename MeshType::index_t;

  static inline constexpr index_t s_n_blocks =
      WeakFormIntegratorBaseType::nblocks;

  // uncompressed gathered polynomial
  using GatheredPolynomial = std::vector<GatheredMonomial<dim>>;
  // gathered coefficient for a compressed gathered polynomial
  using GatheredPolynomialCoef = std::vector<std::pair<double, uint16_t>>;
  using FlatPolyTypeLifted = datastructure::CrsMap<MonoTypeLifted, index_t>;
  using FlatPolyType = datastructure::CrsMap<CompressedMonomial, index_t>;
  using CompressedListGatheredPoly =
      datastructure::CrsMap<CompressedGatheredMonomial, index_t>;

  // transform an uncompressed table of uncompressed monomials
  // in a compressed table of compressed monomials
  FlatPolyType compress(const auto& uncompressed_table) {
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
  }

  WeakFormIntegratorQFree(
      const MeshType& mesh,
      CellManager<MeshType, FeType>& cell_manager,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face = FeExpressionFaceTuple{})
      : WeakFormIntegratorBaseType(
            mesh, cell_manager, fe_expression, fe_expression_face) {
    const Eigen::Index n_dof_loc = this->m_fe_space.getBasis().size();

    // cache the polynomials of the expressions
    // they are computed in reference configuration, thus they do not change
    // to take into account the transformation we split the polynomials
    // into components that need different transformations
    // Finally, the coef of the transformation is computed on the fly during
    // the actual integration.
    vutils::for_each_idxed(
        fe_expression, [this, n_dof_loc](const auto& expr, std::size_t idx) {
          datastructure::CrsMapUncompressed<MonoType> poly_table_tmp;
          std::size_t poly_idx = 0;
          for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
            for (Eigen::Index bj = 0; bj < s_n_blocks; ++bj) {
              for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
                for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
                  const Eigen::Matrix<PolyType, 1, -1> poly_comps =
                      expr->evaluatePoly(this->m_fe_values, i, j, bi, bj)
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

    // Expressions on the boundary may need the mapping of the neighbour
    // In these cases the polynomials are lifted in higher dimension,
    // that is, we add dummy variables representing the coef of the map
    vutils::for_each_idxed(
        fe_expression_face,
        [this, n_dof_loc](const auto& expr, std::size_t idx) {
          using PolyMatType = std::decay_t<decltype(expr->evaluatePoly(
              this->m_fe_values, 0, 0, 0, 0))>;
          constexpr auto expr_poly_dim = PolyMatType::Scalar::dim;

          using MonoTypeCurr = std::conditional_t<
              expr_poly_dim == dim, MonoType, MonoTypeLifted>;
          datastructure::CrsMapUncompressed<MonoTypeCurr> poly_table_tmp;
          std::size_t poly_idx = 0;
          for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
            for (Eigen::Index bj = 0; bj < s_n_blocks; ++bj) {
              for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
                for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
                  using ExprPolyType = std::conditional_t<
                      expr_poly_dim == dim, PolyType, PolyTypeLifted>;
                  const Eigen::Matrix<ExprPolyType, 1, -1> poly_comps =
                      expr->evaluatePoly(this->m_fe_values, i, j, bi, bj)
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
    // speed-up polynomial evaluation by gathering common monomials
    gatherMonomials();
    // often polynomials are repeated in a local matrix
    // we find out where are the repetions and build a table
    // with one of each kind of polynomial and a table with the
    // list of entriens where it should be put
    buildLookupTables();
  }

  void buildLookupTables() {
    const Eigen::Index n_dof_loc = this->m_fe_space.getBasis().size();

    // since we have to apply the same procedure to the integrals
    // in the volume, on the boundary and with the neighbour
    // we wrap together the datastructures to avoid code duplication
    const auto tables = std::tuple(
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

    vutils::for_each(tables, [n_dof_loc, this](auto tpts) {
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
        for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
          for (Eigen::Index bj = 0; bj < s_n_blocks; ++bj) {
            for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
              for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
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
  }

  /**
   * @brief Gather the common terms for each polynomial (row of the map) in
   * m_poly_table_face_lifted_flat.
   */
  std::array<std::vector<GatheredPolynomial>, s_n_face_expr>
  gatherUpcompressedMonomials() {
    // gather the lifted monomials
    std::array<std::vector<GatheredPolynomial>, s_n_face_expr>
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
          const uint16_t int_id =
              monomial::getLinearIndex<dim, uint32_t>(int_ids);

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
            gathered_poly.push_back(
                GatheredMonomial<dim>{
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
  std::vector<std::array<uint8_t, dim * 2>> buildUniqueEvaTable(
      const std::array<std::vector<GatheredPolynomial>, s_n_face_expr>&
          gathered_monos_table) {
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

  /**
   * @brief compress the gathered monomials in CompressedGatheredMonomial
   *
   * The gathered monomial are stored as three indexes: one that indicates the
   * integral (with respect to the space variable), one that indicates an
   * homogenous term (e.g. the `a` in `xa(b + 1)`) and one the indicates the sum
   * of other monomials, that is the index in the gathered_monos table
   */
  void compressGatheredPolynomials(
      const std::array<std::vector<GatheredPolynomial>, s_n_face_expr>&
          gathered_monos_table) {
    // compress the monomials, consists in two steps
    // 1. the GatheredMonomial becomes a CompressedGatheredMonomial
    // 2. find the unique gather coefficients needed for the compressed monos
    using GatheredPolynomialCoef = std::vector<std::pair<double, uint16_t>>;
    std::map<GatheredPolynomialCoef, uint32_t> gather_table;
    using CompressedGatheredPolynomial =
        std::vector<CompressedGatheredMonomial>;
    std::array<std::vector<CompressedGatheredPolynomial>, s_n_face_expr>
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
          const auto [gather_it, inserted] = gather_table.emplace(
              sorted_gather, (uint32_t)gather_table.size());
          compr_mono.gather_id = gather_it->second;
        }
      }

      m_poly_table_face_lifted_gathered[expr_id] =
          CompressedListGatheredPoly{compr_gathered_monos_table[expr_id]};
    }
    assert(m_eva_idx_table.size() < (1 << 16));
    assert(gather_table.size() < (1UL << 32UL));
    // compress the gather table
    std::vector<GatheredPolynomialCoef> gather_table_flat(gather_table.size());
    for (const auto& [gather, id] : gather_table) {
      gather_table_flat[id] = gather;
    }
    m_gathered_monos = decltype(m_gathered_monos)(gather_table_flat);
  }

  /**
   * @brief gather the lifted monomials to reduce their number
   *
   * The number of elements in the CrsMap containing the monomials is directly
   * proportional to the cost of integration of each cell. For this reason we
   * compress them by gathering common terms and using suitable lookup table for
   * the value of the components of the gathered monomials
   */
  void gatherMonomials() {
    const auto gathered_monos_table = gatherUpcompressedMonomials();
    // find all the unique coefficients of the evaluate part
    m_eva_idx_table = buildUniqueEvaTable(gathered_monos_table);
    // compress the gathered monomials
    compressGatheredPolynomials(gathered_monos_table);
  }

  // composition of ref-to-physic physic-to-ref[neigh]
  // first column is the jacobian (diagonal), the second the translation
  auto computeRefToNeighRefMap() const {
    Eigen::Matrix<double, dim, 2> neigh_flat_mapping;
    if (this->m_need_neigh_values && this->m_cell_neigh_info.have_neigh) {
      const auto& neigh_map = *this->m_cell_manager.getMapping(
          this->m_cell_neigh_info.neigh_cell_id);
      neigh_flat_mapping.col(0) = neigh_map.getJacobianInv().array() *
                                  this->m_mapping->getJacobian().array();
      neigh_flat_mapping.col(1) =
          neigh_map.getJacobianInv().array() *
              this->m_mapping->getTranslation().array() +
          neigh_map.getTranslationInv().array();
    }
    return neigh_flat_mapping;
  }

  void integrateVolumeCell(const double* aints_data) {
    Profiler::start("integrate-volume-qfree");
    const double jac_det = this->m_mapping->jacobianDet({});
    std::vector<double> buffer;
    vutils::for_each_idxed(
        this->m_fe_expression, [this, jac_det, aints_data, &buffer](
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
          for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
            for (Eigen::Index bj = 0; bj < s_n_blocks; ++bj) {
              const auto coef = expr->evaluatePolyCoef(
                  *(this->m_mapping), this->m_fe_values, bi, bj);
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
    Profiler::stop("integrate-volume-qfree");
  }

  double updateFaceNormalAndGetNanson() {
    const double jac_det = this->m_mapping->jacobianDet({});
    const auto jac = this->m_mapping->getJacobian();
    const auto& cell = this->getCell(this->m_cell_id);
    const Eigen::Vector<double, dim> ns = cell.normals().col(this->m_face_id);
    const Eigen::Vector<double, dim> Fns = jac.array() * ns.array();
    this->m_fe_values.setFaceNormal(ns);
    // ||JF^-TN||, where F jacobian of ref-to-physic, J is |det(F)|,
    // N unit outer in ref. By expoiting linearity and F is diagonal we have
    // J/||Fn||, where n is the unit normal in physical space. See:
    // https://en.wikipedia.org/wiki/Finite_strain_theory#Transformation_of_a_surface_and_volume_element
    const double nanson = jac_det / Fns.norm();
    return nanson;
  }

  void precomputeMonomialCoefsForFace() {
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

  void integrateFaceCell(const double* eints_data, double nanson) {
    std::vector<double> buffer;
    vutils::for_each_idxed(
        this->m_fe_expression_face,
        [this, nanson, eints_data, &buffer](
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
          for (Eigen::Index bi = 0; bi < s_n_blocks; ++bi) {
            for (Eigen::Index bj = 0; bj < s_n_blocks; ++bj) {
              const auto coef = expr->evaluatePolyCoef(
                  *(this->m_mapping), this->m_fe_values, bi, bj);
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
              expr_poly_dim == dim,
              decltype(m_poly_table_face_flat_ijs_table[0]),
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
  }

  void integrate(index_t cell_id) {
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

 protected:
  using TypeIJ = std::array<Eigen::Index, 3>;
  using RepeatingTableIJ = datastructure::CrsMap<TypeIJ, index_t>;
  // poly table for the volume expressions
  std::array<FlatPolyType, s_n_expr> m_poly_table_flat;
  std::array<FlatPolyType, s_n_expr> m_poly_table_flat_nodupes;
  std::array<RepeatingTableIJ, s_n_expr> m_poly_table_flat_ijs_table;
  // poly table for the face expressions
  std::array<FlatPolyType, s_n_face_expr> m_poly_table_face_flat;
  std::array<FlatPolyType, s_n_face_expr> m_poly_table_face_flat_nodupes;
  std::array<RepeatingTableIJ, s_n_face_expr> m_poly_table_face_flat_ijs_table;
  // poly table for the face expressions that must be lifted (need neigh map)
  std::array<FlatPolyTypeLifted, s_n_face_expr> m_poly_table_face_lifted_flat;
  // compressed and gathered version of `m_poly_table_face_lifted_flat`
  std::array<CompressedListGatheredPoly, s_n_face_expr>
      m_poly_table_face_lifted_gathered;
  std::array<CompressedListGatheredPoly, s_n_face_expr>
      m_poly_table_face_lifted_gathered_nodupes;
  std::array<RepeatingTableIJ, s_n_face_expr>
      m_poly_table_face_lifted_gathered_ijs_table;
  // table to map a monomial exponent to an integer and vice-versa
  // the monomials are ordered lexicographycally
  std::vector<std::array<uint8_t, dim * 2>> m_eva_idx_table;
  // table that stores the gathered monomials
  // each row represents a coef of the gathered monomial of the type
  // x(c_1 a_1 + c_2 a_2 + ... ) the pair is [c_i, a_i] where a_i is a monomial
  // taken from the eval table built from `m_eva_idx_table`
  datastructure::CrsMap<std::pair<double, uint16_t>, index_t> m_gathered_monos;

  std::vector<double> m_gather_coef;
  std::vector<double> m_eval_table_ext;

  std::array<Eigen::Index, s_n_expr> m_npoly_comps_volume;
  std::array<Eigen::Index, s_n_face_expr> m_npoly_comps_face;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_QFREE_HPP_
