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

#include <unsupported/Eigen/CXX11/Tensor>

#include "vulpes/assemble/integrator_base.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/quadrature/qfree.hpp"

namespace vulpes {
namespace assemble {

struct CompressedMonomial {
  double coef;
  uint32_t int_id;
  uint32_t eva_id;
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

  WeakFormIntegratorQFree(
      const MeshType& mesh,
      const dofs::DofHandler<MeshType>& dof_handler,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face = FeExpressionFaceTuple{})
      : WeakFormIntegratorBaseType(
            mesh, dof_handler, fe_expression, fe_expression_face) {
    const Eigen::Index n_dof_loc = this->m_fe_space.getBasis().size();

    // cache the polynomials of the expressions
    // they are computed in reference configuration, thus they do not change
    // to take into account the transformation we split the polynomials
    // into components that need different transformations
    // Finally, the coef of the transformation is computed on the fly during
    // the actual integration.
    vutils::for_each_idxed(
        fe_expression, [this, n_dof_loc](const auto& expr, std::size_t idx) {
          constexpr Eigen::Index NumPolyComps =
              std::decay_t<decltype(expr->evaluatePoly(
                  this->m_fe_values, 0, 0))>::ColsAtCompileTime;
          m_poly_table[idx].resize(n_dof_loc, n_dof_loc, NumPolyComps);
          for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
            for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
              const Eigen::Vector<PolyType, NumPolyComps> poly_comps =
                  expr->evaluatePoly(this->m_fe_values, i, j)
                      .unaryExpr([](const auto& p) {
                        return p.template to<double>();
                      });
              for (Eigen::Index k = 0; k < NumPolyComps; ++k) {
                m_poly_table[idx](i, j, k) = poly_comps[k];
              }
            }
          }
        });

    std::set<std::array<uint8_t, dim * 2>> eva_coef_table;
    // Expressions on the boundary may need the mapping of the neighbour
    // In these cases the polynomials are lifted in higher dimension,
    // that is, we add dummy variables representing the coef of the map
    vutils::for_each_idxed(
        fe_expression_face,
        [this, n_dof_loc, &eva_coef_table](const auto& expr, std::size_t idx) {
          using PolyMatType = std::decay_t<decltype(expr->evaluatePoly(
              this->m_fe_values, 0, 0))>;
          constexpr Eigen::Index NumPolyComps = PolyMatType::ColsAtCompileTime;
          constexpr auto expr_poly_dim = PolyMatType::Scalar::dim;
          if constexpr (expr_poly_dim == dim) {
            m_poly_table_face[idx].resize(n_dof_loc, n_dof_loc, NumPolyComps);
          } else {
            m_poly_table_face_lifted[idx].resize(
                n_dof_loc, n_dof_loc, NumPolyComps);
          }

          using MonoTypeCurr = std::conditional_t<
              expr_poly_dim == dim, MonoType, MonoTypeLifted>;
          datastructure::CrsMapUncompressed<MonoTypeCurr> poly_table_tmp;
          std::size_t poly_idx = 0;

          for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
            for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
              using ExprPolyType = std::conditional_t<
                  expr_poly_dim == dim, PolyType, PolyTypeLifted>;
              const Eigen::Vector<ExprPolyType, NumPolyComps> poly_comps =
                  expr->evaluatePoly(this->m_fe_values, i, j)
                      .unaryExpr([](const auto& p) {
                        return p.template to<double>();
                      });
              for (Eigen::Index k = 0; k < NumPolyComps; ++k) {
                if constexpr (expr_poly_dim == dim) {
                  m_poly_table_face[idx](i, j, k) = poly_comps[k];
                } else {
                  m_poly_table_face_lifted[idx](i, j, k) = poly_comps[k];
                  m_poly_table_face_lifted[idx](i, j, k).updateMaxExp();
                }
                auto& row = poly_table_tmp.getRow(poly_idx);
                for (const auto& monomial : poly_comps[k].data()) {
                  row.push_back(monomial);
                }
                poly_idx++;
              }
            }
          }

          if constexpr (expr_poly_dim == dim) {
            m_poly_table_face_flat[idx] =
                poly_table_tmp.template compress<index_t>();
          } else {
            m_poly_table_face_lifted_flat[idx] =
                poly_table_tmp.template compress<index_t>();
            std::array<uint8_t, dim * 2> tmp;
            for (const auto& row : poly_table_tmp) {
              for (const auto monomial : row) {
                std::copy(
                    monomial.exp().begin() + dim,
                    monomial.exp().begin() + 3 * dim, tmp.begin());
                eva_coef_table.insert(tmp);
              }
            }
          }
        });

    m_eva_idx_table.insert(
        m_eva_idx_table.end(), eva_coef_table.begin(), eva_coef_table.end());

    // compress the lifted monomials
    std::size_t n_total_monos = 0;
    std::size_t n_gathered_monos = 0;
    std::vector<PolyGathering> gathered_monos;
    for (std::size_t i = 0; i < m_poly_table_face_lifted_flat.size(); ++i) {
      const auto& old_table = m_poly_table_face_lifted_flat[i];
      auto& new_table = m_poly_table_face_lifted_flat_compressed[i];
      new_table.indices() = old_table.indices();
      new_table.data().reserve(old_table.data().size());
      CompressedMonomial tmp;
      for (const auto& mono : old_table.data()) {
        tmp.coef = mono.coef();
        std::array<uint32_t, dim> int_ids;
        for (std::size_t d = 0; d < dim; ++d) {
          int_ids[d] = mono.exp()[d];
        }
        std::array<uint8_t, dim * 2> eva_ids;
        for (std::size_t d = 0; d < dim * 2; ++d) {
          eva_ids[d] = mono.exp()[d + dim];
        }
        tmp.int_id = monomial::getLinearIndex<dim, uint32_t>(int_ids);
        const auto it = std::lower_bound(
            m_eva_idx_table.begin(), m_eva_idx_table.end(), eva_ids);
        tmp.eva_id = std::distance(m_eva_idx_table.begin(), it);
        new_table.data().push_back(tmp);
      }

      // test possible partial gather
      std::vector<uint32_t> unq_monos;
      std::vector<uint32_t> unq_monos_lot_to_glob;
      for (int j = 0; j < new_table.size(); ++j) {
        const auto poly = new_table[j];
        for (auto mono : poly) {
          const auto gathering_id = mono.int_id;
          const auto other_id = mono.eva_id;
          const auto it =
              std::find(unq_monos.begin(), unq_monos.end(), gathering_id);
          if (it == unq_monos.end()) {
            unq_monos_lot_to_glob.push_back(gathered_monos.size());
            gathered_monos.push_back({std::tuple{mono.coef, other_id}});
            unq_monos.push_back(gathering_id);
          } else {
            const auto loc_id = std::distance(unq_monos.begin(), it);
            const auto glob_id = unq_monos_lot_to_glob[loc_id];
            gathered_monos[glob_id].emplace_back(mono.coef, other_id);
          }
        }

        n_total_monos += poly.size();
        n_gathered_monos += unq_monos.size();

        unq_monos.clear();
        unq_monos_lot_to_glob.clear();
      }
    }
    std::cout << "total_monos: " << n_total_monos << std::endl;
    std::cout << "gathered_monos: " << n_gathered_monos << std::endl;
    std::cout << "gathered_monos: " << gathered_monos.size() << std::endl;

    for (auto& row : gathered_monos) {
      std::sort(row.begin(), row.end());
    }

    std::set<PolyGathering> gathered_monos_set(
        gathered_monos.begin(), gathered_monos.end());
    std::cout << "gathered_monos: " << gathered_monos_set.size() << std::endl;

    std::vector<PolyGathering> tmp;
    for (const auto& m : gathered_monos_set) {
      if (m.size() > 1) {
        tmp.push_back(m);
      }
    }
    std::cout << "gathered_monos: " << tmp.size() << std::endl;

    for (auto& poly : tmp) {
      std::vector<std::array<uint8_t, dim * 2>> mono_eva_id;
      for (const auto& mono : poly) {
        mono_eva_id.push_back(m_eva_idx_table[std::get<1>(mono)]);
      }

      std::array<uint8_t, dim * 2> min_id;
      min_id.fill(255);
      for (const auto& mono : mono_eva_id) {
        for (int d = 0; d < dim * 2; ++d) {
          min_id[d] = std::min(min_id[d], mono[d]);
        }
      }

      for (auto& mono : mono_eva_id) {
        for (int d = 0; d < dim * 2; ++d) {
          mono[d] -= min_id[d];
        }
      }

      for (std::size_t j = 0; j < mono_eva_id.size(); ++j) {
        const auto it = std::lower_bound(
            m_eva_idx_table.begin(), m_eva_idx_table.end(), mono_eva_id[j]);
        std::get<1>(poly[j]) = std::distance(m_eva_idx_table.begin(), it);
      }
    }

    gathered_monos_set.clear();
    gathered_monos_set.insert(tmp.begin(), tmp.end());

    std::cout << "gathered_monos: " << gathered_monos_set.size() << std::endl;

    tmp.clear();
    for (const auto& m : gathered_monos_set) {
      tmp.push_back(m);
    }

    m_gathered_monos = decltype(m_gathered_monos)({tmp.begin(), tmp.end()});
    
  }

  // composition of ref-to-physic physic-to-ref[neigh]
  // first column is the jacobian (diagonal), the second the translation
  auto computeRefToNeighRefMap() const {
    Eigen::Matrix<double, dim, 2> neigh_flat_mapping;
    if (this->m_need_neigh_values && this->m_have_neigh) {
      const auto neigh_map =
          this->m_fe_space.getMapping(*this->m_cells[this->m_neigh_cell_id]);
      neigh_flat_mapping.col(0) = neigh_map.getJacobianInv().array() *
                                  this->m_mapping->getJacobian().array();
      neigh_flat_mapping.col(1) =
          neigh_map.getJacobianInv().array() *
              this->m_mapping->getTranslation().array() +
          neigh_map.getTranslationInv().array();
    }
    return neigh_flat_mapping;
  }

  void integrate(index_t cell_id) {
    this->preallocate(cell_id);
    auto& cell = this->getCell(this->m_cell_id, true);

    const double jac_det = this->m_mapping->jacobianDet({});
    const auto jac = this->m_mapping->getJacobian();

    // TODO: change integration P/Q depending of polynomial type
    const auto order = static_cast<index_t>(this->m_order);
    const auto [aints, eints] =
        qfree::integrateMonomialsQFree<true, false, dim, double, index_t>(
            cell, order);
    const datastructure::SimplexDataView<dim, true, double, std::size_t>
        aints_view(aints.begin(), aints.dim());

    const Eigen::Index n_dof_loc = this->m_fe_space.getBasis().size();
    Profiler::start("integrate-volume-qfree");
    vutils::for_each_idxed(
        this->m_fe_expression, [this, n_dof_loc, jac_det, &aints_view](
                                   const auto& expr, Eigen::Index expr_id) {
          using PolyMatType = std::decay_t<decltype(expr->evaluatePoly(
              this->m_fe_values, 0, 0))>;
          constexpr Eigen::Index NumPolyComps = PolyMatType::ColsAtCompileTime;
          const auto coef = expr->evaluatePolyCoef(*(this->m_mapping));
          for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
            for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
              for (Eigen::Index k = 0; k < NumPolyComps; ++k) {
                this->m_integrals(i, j, expr_id) +=
                    jac_det * coef[k] *
                    m_poly_table[expr_id](i, j, k).integrate(aints_view);
              }
            }
          }
        });
    Profiler::stop("integrate-volume-qfree");

    const auto eints_data = eints.begin();
    const auto slice_dim = aints.numel();
    for (this->m_face_id = 0; this->m_face_id < cell.nfaces();
         ++this->m_face_id) {
      this->findCellNeigh();

      const datastructure::SimplexDataView<dim, true, double, std::size_t>
          eints_view(eints_data + this->m_face_id * slice_dim, slice_dim);
      const Eigen::Vector<double, dim> ns =
          cell.normals().col(this->m_face_id).normalized();
      const Eigen::Vector<double, dim> Fns = jac.array() * ns.array();
      this->m_fe_values.setFaceNormal(ns);
      // ||JF^-TN||, where F jacobian of ref-to-physic, J is |det(F)|,
      // N unit outer in ref. By expoiting linearity and F is diagonal we have
      // J/||Fn||, where n is the unit normal in physical space. See:
      // https://en.wikipedia.org/wiki/Finite_strain_theory#Transformation_of_a_surface_and_volume_element
      const double nanson = jac_det / Fns.norm();

      const Eigen::Matrix<double, dim, 2> neigh_map = computeRefToNeighRefMap();

      Profiler::start("integrate-bnd-qfree-precomp");
      Eigen::Matrix<double, dim * 2, -1> eval_table(dim * 2, 32);
      eval_table.col(0) = Eigen::VectorXd::Ones(dim * 2);
      eval_table.col(1) =
          Eigen::Map<const Eigen::VectorXd>(neigh_map.data(), dim * 2);
      for (Eigen::Index i = 2; i < eval_table.cols(); ++i) {
        eval_table.col(i) =
            eval_table.col(i - 1).array() * eval_table.col(1).array();
      }
      std::vector<double> eval_table_ext(m_eva_idx_table.size(), 1.0);
      for (std::size_t i = 0; i < eval_table_ext.size(); ++i) {
        for (std::size_t d = 0; d < 2 * dim; ++d) {
          eval_table_ext[i] *= eval_table(d, m_eva_idx_table[i][d]);
        }
      }
      Profiler::stop("integrate-bnd-qfree-precomp");

      Profiler::start("integrate-bnd-qfree-precomp-v2");
      std::vector<double> coefs(m_gathered_monos.size(), 0.0);
      for (std::size_t i = 0; i < coefs.size(); ++i) {
        coefs[i] += eval_table_ext[i % eval_table_ext.size()];
        // for (const auto& [coef, id] : m_gathered_monos[i]) {
        //   coefs[i] += coef * eval_table_ext[id];
        // }
      }
      Profiler::stop("integrate-bnd-qfree-precomp-v2");

      Profiler::start("integrate-bnd-qfree");
      vutils::for_each_idxed(
          this->m_fe_expression_face,
          [this, n_dof_loc, nanson, &eints_view, &eval_table_ext](
              const auto& expr, Eigen::Index expr_id) {
            using PolyMatType = std::decay_t<decltype(expr->evaluatePoly(
                this->m_fe_values, 0, 0))>;
            constexpr auto NumPolyComps = PolyMatType::ColsAtCompileTime;
            constexpr auto expr_poly_dim = PolyMatType::Scalar::dim;
            auto curr_integral = this->getCurrFaceIntegral(expr, expr_id);
            if (!curr_integral.size()) {
              return;
            }
            const auto coef = expr->evaluatePolyCoef(*(this->m_mapping));
            index_t poly_idx = 0;
            for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
              for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
                for (Eigen::Index k = 0; k < NumPolyComps; ++k) {
                  const double curr_coef = coef[k] * nanson;
                  double integral = 0.0;
                  // if we need the neigh mapping the poly is lifted in
                  // higher dimension and we need to provide the mapping
                  if constexpr (expr_poly_dim == dim) {
                    if constexpr (false) {
                      integral = m_poly_table_face[expr_id](i, j, k).integrate(
                          eints_view);
                    } else {
                      const auto begin =
                          m_poly_table_face_flat[expr_id][poly_idx].begin();
                      const auto end =
                          m_poly_table_face_flat[expr_id][poly_idx].end();
                      for (auto it = begin; it < end; ++it) {
                        if constexpr (dim == 1) {
                          integral += it->coef() * eints_view[it->exp()[0]];
                        } else if constexpr (dim == 2) {
                          integral += it->coef() *
                                      eints_view(it->exp()[0], it->exp()[1]);
                        } else if constexpr (dim == 3) {
                          integral +=
                              it->coef() *
                              eints_view(
                                  it->exp()[0], it->exp()[1], it->exp()[2]);
                        } else {
                          static_assert(dim * 0 && "NotImplemented");
                        }
                      }
                    }
                  } else {
                    // evaluate/integrate all monomials
                    const auto begin =
                        m_poly_table_face_lifted_flat_compressed[expr_id]
                                                                [poly_idx]
                                                                    .begin();
                    const auto end =
                        m_poly_table_face_lifted_flat_compressed[expr_id]
                                                                [poly_idx]
                                                                    .end();
                    for (auto it = begin; it < end; ++it) {
                      integral += it->coef * eval_table_ext[it->eva_id] *
                                  eints_view.begin()[it->int_id];
                    }
                  }
                  curr_integral(i, j) += curr_coef * integral;
                  poly_idx++;
                }
              }
            }
          });
      Profiler::stop("integrate-bnd-qfree");
    }
  }

 protected:
  // poly table for the volume expressions
  std::array<Eigen::Tensor<PolyType, 3>, s_n_expr> m_poly_table;
  // poly table for the face expressions
  std::array<Eigen::Tensor<PolyType, 3>, s_n_face_expr> m_poly_table_face;
  std::array<Eigen::Tensor<PolyTypeLifted, 3>, s_n_face_expr>
      m_poly_table_face_lifted;
  Eigen::Vector<double, -1> m_poly_comps_coef;

  using FlatPolyType = datastructure::CrsMap<MonoType, index_t>;
  std::array<FlatPolyType, s_n_face_expr> m_poly_table_face_flat;
  using FlatPolyTypeLifted = datastructure::CrsMap<MonoTypeLifted, index_t>;
  std::array<FlatPolyTypeLifted, s_n_face_expr> m_poly_table_face_lifted_flat;

  std::vector<std::array<uint8_t, dim * 2>> m_eva_idx_table;
  using FlatPolyTypeCompressed =
      datastructure::CrsMap<CompressedMonomial, index_t>;
  std::array<FlatPolyTypeCompressed, s_n_face_expr>
      m_poly_table_face_lifted_flat_compressed;

  using PolyGathering = std::vector<std::tuple<double, uint32_t>>;
  datastructure::CrsMap<std::tuple<double, uint32_t>, index_t> m_gathered_monos;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_QFREE_HPP_
