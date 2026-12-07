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

// Author: Pedro Peixoto <ppeixoto@usp.br>

// FeValues: the tables of an unscaled sparse basis equal the direct
// evaluation of the polynomials and of their gradients, the content stamp
// follows every change, and saved reference tables restore the same state.

#include <gtest/gtest.h>

#include <cstddef>

#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/fe/fe_values.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace fe {
namespace {

template <std::size_t Dim>
void checkTabulation(
    std::size_t order, qrule::QuadratureElemType elem_type, std::size_t qord) {
  const FeSpaceModalLegendreDQ<Dim> fe_space(order);
  const auto& basis = fe_space.getBasisFast();
  const auto qrule =
      qrule::QuadratureLibrary<Dim, double>::getRule(elem_type, qord);
  FeValues<Dim> fe_values;
  fe_values.evalOnReferenceFrame(basis, *qrule);
  typename FeValues<Dim>::ReferenceTables tables;
  fe_values.saveReferenceFrame(tables);
  ASSERT_EQ(tables.shapes.rows(), static_cast<Eigen::Index>(basis.size()));
  ASSERT_EQ(
      tables.shapes.cols(), static_cast<Eigen::Index>(qrule->nodes.size()));
  for (std::size_t i = 0; i < basis.size(); ++i) {
    const auto grad = basis[i].gradient();
    for (std::size_t j = 0; j < qrule->nodes.size(); ++j) {
      const double* pt = qrule->nodes[j].point.data();
      EXPECT_EQ(tables.shapes(i, j), vmath::to<double>(basis[i].evaluate(pt)))
          << "basis " << i << " node " << j;
      for (std::size_t d = 0; d < Dim; ++d) {
        EXPECT_EQ(
            tables.grads(i, j)(d), vmath::to<double>(grad[d].evaluate(pt)))
            << "basis " << i << " node " << j << " direction " << d;
      }
    }
  }
}

TEST(FeValuesTest, TabulationMatchesEvaluate2D) {
  for (std::size_t order = 0; order <= 5; ++order) {
    checkTabulation<2>(order, qrule::QuadratureElemType::Simplex, order + 2);
    checkTabulation<2>(
        order, qrule::QuadratureElemType::TensorLegendre, order + 1);
  }
}

TEST(FeValuesTest, TabulationMatchesEvaluate3D) {
  for (std::size_t order = 0; order <= 5; ++order) {
    checkTabulation<3>(order, qrule::QuadratureElemType::Simplex, order + 2);
    checkTabulation<3>(
        order, qrule::QuadratureElemType::TensorLegendre, order + 1);
  }
}

TEST(FeValuesTest, StampFollowsContent) {
  const FeSpaceModalLegendreDQ<2> fe_space(2);
  const auto& basis = fe_space.getBasisFast();
  const auto qrule = qrule::QuadratureLibrary<2, double>::getRule(
      qrule::QuadratureElemType::Simplex, 3);
  FeValues<2> a;
  FeValues<2> b;
  a.evalOnReferenceFrame(basis, *qrule);
  EXPECT_EQ(a.stamp(), 0u);
  a.setStampEnabled(true);
  b.setStampEnabled(true);
  a.evalOnReferenceFrame(basis, *qrule);
  b.evalOnReferenceFrame(basis, *qrule);
  EXPECT_NE(a.stamp(), 0u);
  EXPECT_NE(a.stamp(), b.stamp());
  const auto before = a.stamp();
  a.setCellId(3);
  EXPECT_NE(a.stamp(), before);
  const auto before_scaling = a.stamp();
  a.setBasisScaling(2.0);
  EXPECT_NE(a.stamp(), before_scaling);
  a.createNeighValues();
  a.neighValues().setCellId(1);
  EXPECT_NE(a.neighValues().stamp(), 0u);
  EXPECT_NE(a.neighValues().stamp(), a.stamp());
}

TEST(FeValuesTest, LoadReferenceFrameRestoresTables) {
  const FeSpaceModalLegendreDQ<2> fe_space(3);
  const auto& basis = fe_space.getBasisFast();
  const auto qrule = qrule::QuadratureLibrary<2, double>::getRule(
      qrule::QuadratureElemType::Simplex, 4);
  FeValues<2> source;
  source.evalOnReferenceFrame(basis, *qrule);
  FeValues<2>::ReferenceTables tables;
  source.saveReferenceFrame(tables);

  FeValues<2> target;
  target.setStampEnabled(true);
  target.loadReferenceFrame(tables);
  EXPECT_EQ(target.tabulatedBasis(), source.tabulatedBasis());
  EXPECT_NE(target.stamp(), 0u);
  EXPECT_EQ(target.qptsRef(), source.qptsRef());
  EXPECT_EQ(target.weightsRef(), source.weightsRef());
  FeValues<2>::ReferenceTables again;
  target.saveReferenceFrame(again);
  EXPECT_EQ(again.shapes, tables.shapes);
  for (Eigen::Index i = 0; i < tables.grads.rows(); ++i) {
    for (Eigen::Index j = 0; j < tables.grads.cols(); ++j) {
      EXPECT_EQ(again.grads(i, j), tables.grads(i, j));
    }
  }
}

}  // namespace
}  // namespace fe
}  // namespace vulpes
