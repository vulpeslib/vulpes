// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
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

#include <gmpxx.h>
#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/SVD>

#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_tensor.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/polynomials/polynomial1d.hpp"
#include "vulpes/quadrature/gauss.hpp"
#include "vulpes/utils/vmath.hpp"
namespace vulpes {

namespace fe {

TEST(FeSpaceTensorModal, CheckValueAtNodes2D) {
  FeSpaceModalLegendreDQ<2> fe_space(3);
  const auto& basis = fe_space.getBasis();
  EXPECT_NEAR(basis[0].evaluate({0.1, 0.1}).get_d(), 0.5, 1e-15);
  EXPECT_NEAR(basis[0].evaluate({0.1, 0.9}).get_d(), 0.5, 1e-15);
  EXPECT_NEAR(basis[0].evaluate({0.9, 0.1}).get_d(), 0.5, 1e-15);
  EXPECT_NEAR(basis[0].evaluate({0.9, 0.9}).get_d(), 0.5, 1e-15);
  //
  EXPECT_NEAR(basis[1].evaluate({0.1, 0.1}).get_d(), 8.6602540378443865e-02,
              1e-15);
  EXPECT_NEAR(basis[1].evaluate({0.1, 0.9}).get_d(), 8.6602540378443865e-02,
              1e-15);
  EXPECT_NEAR(basis[1].evaluate({0.9, 0.1}).get_d(), 7.7942286340599476e-01,
              1e-15);
  EXPECT_NEAR(basis[1].evaluate({0.9, 0.9}).get_d(), 7.7942286340599476e-01,
              1e-15);
  //
  EXPECT_NEAR(basis[2].evaluate({0.1, 0.1}).get_d(), 8.6602540378443865e-02,
              1e-15);
  EXPECT_NEAR(basis[2].evaluate({0.1, 0.9}).get_d(), 7.7942286340599476e-01,
              1e-15);
  EXPECT_NEAR(basis[2].evaluate({0.9, 0.1}).get_d(), 8.6602540378443865e-02,
              1e-15);
  EXPECT_NEAR(basis[2].evaluate({0.9, 0.9}).get_d(), 7.7942286340599476e-01,
              1e-15);
  //
  EXPECT_NEAR(basis[3].evaluate({0.1, 0.1}).get_d(), -5.4224648454369906e-01,
              1e-15);
  EXPECT_NEAR(basis[3].evaluate({0.1, 0.9}).get_d(), -5.4224648454369906e-01,
              1e-15);
  EXPECT_NEAR(basis[3].evaluate({0.9, 0.1}).get_d(), 7.9939430195617489e-01,
              1e-15);
  EXPECT_NEAR(basis[3].evaluate({0.9, 0.9}).get_d(), 7.9939430195617489e-01,
              1e-15);
  //
  EXPECT_NEAR(basis[4].evaluate({0.1, 0.1}).get_d(), 1.5000000000000003e-02,
              1e-15);
  EXPECT_NEAR(basis[4].evaluate({0.1, 0.9}).get_d(), 1.3500000000000004e-01,
              1e-15);
  EXPECT_NEAR(basis[4].evaluate({0.9, 0.1}).get_d(), 1.3500000000000001e-01,
              1e-15);
  EXPECT_NEAR(basis[4].evaluate({0.9, 0.9}).get_d(), 1.2150000000000001e+00,
              1e-15);
  //
  EXPECT_NEAR(basis[5].evaluate({0.1, 0.1}).get_d(), -5.4224648454369906e-01,
              1e-15);
  EXPECT_NEAR(basis[5].evaluate({0.1, 0.9}).get_d(), 7.9939430195617489e-01,
              1e-15);
  EXPECT_NEAR(basis[5].evaluate({0.9, 0.1}).get_d(), -5.4224648454369906e-01,
              1e-15);
  EXPECT_NEAR(basis[5].evaluate({0.9, 0.9}).get_d(), 7.9939430195617489e-01,
              1e-15);
}

TEST(FeSpaceSimplexModal, CheckBasisEvaluatesLikeSimplex1D) {
  FeSpaceModalLegendreDP<1> fe_space(16);
  for (std::size_t i = 0; i < fe_space.getBasis().size(); ++i) {
    const auto& basis_func = fe_space.getBasis()[i];
    for (double r = 0.1; r < 0.9; r += 0.05) {
      const auto pt = Point<mpf_class, 1>{r};
      const double basis_eval = basis_func.evaluate(pt).get_d();
      const double simpl_eval =
          internal::evalSimplex<mpf_class, 1>(pt, i).get_d();
      EXPECT_DOUBLE_EQ(basis_eval, simpl_eval);
    }
  }
}

TEST(FeSpaceSimplexModal, CheckBasisEvaluatesLikeSimplex2D) {
  FeSpaceModalLegendreDP<2> fe_space(9);
  for (std::size_t i = 0; i < fe_space.getBasis().size(); ++i) {
    const auto& basis_func = fe_space.getBasis()[i];
    for (double r = 0.1; r < 0.9; r += 0.05) {
      for (double s = 0.1; s < 0.9; s += 0.05) {
        if (r + s > 0.99) {
          continue;
        }
        const auto pt = Point<mpf_class, 2>{r, s};
        const double basis_eval = basis_func.evaluate(pt).get_d();
        const double simpl_eval =
            internal::evalSimplex<mpf_class, 2>(pt, i).get_d();
        EXPECT_DOUBLE_EQ(basis_eval, simpl_eval);
      }
    }
  }
}

TEST(FeSpaceSimplexModal, CheckBasisEvaluatesLikeSimplex3D) {
  FeSpaceModalLegendreDP<3> fe_space(5);
  for (std::size_t i = 0; i < fe_space.getBasis().size(); ++i) {
    const auto& basis_func = fe_space.getBasis()[i];
    for (double r = 0.1; r < 0.9; r += 0.1) {
      for (double s = 0.1; s < 0.9; s += 0.1) {
        for (double t = 0.1; t < 0.9; t += 0.1) {
          if (r + s + t > 0.99) {
            continue;
          }
          const auto pt = Point<mpf_class, 3>{r, s, t};
          const double basis_eval = basis_func.evaluate(pt).get_d();
          const double simpl_eval =
              internal::evalSimplex<mpf_class, 3>(pt, i).get_d();
          EXPECT_DOUBLE_EQ(basis_eval, simpl_eval);
        }
      }
    }
  }
}

TEST(FeSpaceSimplexModal, CheckEvaluationJacobi) {
  EXPECT_NEAR(internal::jacobiP(6.8335450077863891e-01, 2, 1, 3),
              2.0268326895109103e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(2.0906419423354006e-01, 3, 3, 3),
              -8.5995560009759209e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(5.4184103508481352e-02, 0, 3, 4),
              -7.5339676883558429e-02, 1e-14);
  EXPECT_NEAR(internal::jacobiP(5.1305184967302520e-02, 2, 3, 0),
              9.6824583655185437e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(9.8617732442038653e-01, 4, 2, 0),
              9.0571104663683988e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(2.6287722043316220e-01, 2, 0, 1),
              1.2062147958135685e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(4.4227925355822117e-01, 1, 4, 1),
              2.9380029613388505e-02, 1e-14);
  EXPECT_NEAR(internal::jacobiP(2.4584347107544835e-01, 0, 3, 4),
              5.0417814117831650e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(3.8402186369576863e-01, 0, 4, 0),
              3.9528470752104738e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(4.3203517354826393e-01, 4, 1, 4),
              -3.0916574003171027e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(3.8286740524094720e-01, 4, 3, 4),
              -1.4057995173833742e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.9441387788705486e-01, 3, 1, 0),
              7.9056941504209477e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(8.4356929742703679e-01, 2, 1, 3),
              5.1715963320251390e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(8.9715374992483399e-01, 0, 2, 0),
              6.1237243569579447e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(8.1268443323041750e-01, 0, 3, 0),
              5.0000000000000000e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(1.4874795232909965e-01, 3, 2, 1),
              8.0686924333638732e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(1.8612737770876930e-01, 1, 2, 3),
              -1.9848345276231183e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(3.0222739061949611e-02, 0, 1, 4),
              6.5688196883171890e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(6.5456500755724289e-02, 0, 4, 4),
              -3.8725059138107976e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(8.3384155083513911e-01, 0, 3, 3),
              -1.6843101692447718e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(9.4958227143380625e-01, 1, 1, 0),
              8.6602540378443871e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(5.2914150302036911e-01, 1, 4, 3),
              -5.4466654872358944e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(4.9378555363777243e-01, 1, 0, 2),
              7.3894490213986885e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(5.1821089639043583e-01, 4, 3, 0),
              1.0458250331675945e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(4.4335492112413566e-01, 2, 0, 2),
              1.4924542922986344e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(1.1446289235506835e-02, 2, 2, 4),
              8.1447204569655107e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(5.1903166845698001e-01, 0, 3, 4),
              1.9426542831635740e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(9.9558133768306778e-01, 2, 3, 1),
              2.3594818376352045e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(4.0858162319421099e-01, 1, 1, 4),
              -6.0364916182304085e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(8.7325446677775742e-01, 1, 3, 4),
              7.2698268405703992e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(9.0188012594719702e-01, 0, 1, 3),
              5.2082315490997066e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(4.4880358120328667e-01, 4, 0, 3),
              3.1238497986438087e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.4327818778288524e-01, 0, 0, 0),
              7.0710678118654746e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(2.6198969738396694e-01, 3, 3, 3),
              -9.6034469493792607e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(4.9969308866356132e-01, 1, 4, 2),
              -4.5341095741555426e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.7301668325072925e-01, 2, 3, 0),
              9.6824583655185437e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(6.1762594154264305e-01, 4, 4, 0),
              1.1092649593311779e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(2.6250313929701796e-01, 4, 3, 4),
              -8.6877850966315617e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.7264612526892251e-01, 4, 0, 3),
              1.1129449498395227e+01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(3.5359295570845184e-01, 3, 1, 4),
              -1.3605861295460804e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.7741079963903648e-01, 3, 2, 4),
              6.0429162240204848e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(6.0181584498958851e-01, 3, 2, 4),
              5.0470631013367274e-02, 1e-14);
  EXPECT_NEAR(internal::jacobiP(1.0096020854236132e-01, 0, 0, 1),
              1.2365049762688232e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(3.9068718922408152e-02, 3, 3, 2),
              -8.5523999102783266e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(3.3238655625534852e-02, 4, 1, 1),
              9.8979918131001043e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(3.9066069630259737e-01, 1, 1, 2),
              -1.9192802836106104e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(6.1229415326270231e-01, 3, 1, 3),
              3.0873164706983061e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(8.4027474119655943e-02, 3, 2, 2),
              -5.6823909644248261e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(9.1852900863100806e-01, 3, 0, 1),
              2.3247632692252265e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(8.9618922800916911e-01, 4, 2, 1),
              3.2164855437159217e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(4.2665790999470576e-01, 3, 0, 3),
              1.3652320345907427e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(1.5099112777633350e-01, 2, 1, 0),
              8.6602540378443871e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(1.3408414688602355e-01, 0, 3, 1),
              -7.1328506450172446e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.2509744129232612e-02, 0, 4, 2),
              2.8066947213568577e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.0917591041776928e-01, 0, 0, 4),
              -8.5782139580704009e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(3.1747497577383632e-01, 1, 4, 4),
              5.6882697293092810e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(3.4157263756509104e-01, 1, 0, 0),
              7.0710678118654746e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.1410696171544497e-01, 3, 0, 2),
              4.3421392943369375e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(6.7418256548892008e-01, 0, 0, 3),
              -4.5872084665054202e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(9.4915981118750692e-01, 3, 3, 1),
              2.9779652730495667e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(9.4217511415371824e-01, 0, 1, 0),
              7.0710678118654746e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(4.0427879980498682e-01, 4, 1, 4),
              -6.6152315945962303e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.3638357641944807e-01, 1, 3, 2),
              5.3886216290550859e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(1.8929792090590747e-01, 0, 0, 1),
              2.3184165779460084e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(5.6059746035324709e-02, 2, 2, 4),
              7.7048063116259402e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.0469965194574857e-01, 2, 3, 3),
              7.8652078119051649e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(8.2537303364509584e-01, 4, 1, 3),
              1.2730835859051847e+01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(2.5852721597308559e-01, 4, 4, 2),
              -2.3681582226375997e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(5.3863839502844235e-01, 4, 3, 3),
              1.5962709022258998e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(8.6892320506050980e-01, 1, 3, 1),
              1.1882221545592746e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(8.8340338937542395e-01, 4, 2, 3),
              1.4525525154654765e+01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.6097783509194439e-01, 0, 2, 4),
              -5.5989867301343355e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(6.4533573830719970e-01, 4, 3, 1),
              2.5172999509686012e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.0972818111022007e-01, 3, 0, 4),
              6.8113139327836247e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(1.6642300944752386e-01, 0, 0, 4),
              5.8228918948236075e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(1.4403219665381972e-01, 4, 2, 0),
              9.0571104663683988e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(6.5187634338200739e-02, 3, 4, 1),
              -1.5282391078454619e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(4.8103406549143757e-01, 2, 0, 2),
              1.7027457819128400e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(4.4958236522651873e-01, 3, 2, 4),
              -1.3347214532054603e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(4.7063165366718285e-01, 4, 3, 1),
              1.9359205929390040e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(3.3233768315413115e-01, 4, 4, 2),
              1.9221728128920609e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.2764416697889500e-01, 0, 2, 0),
              6.1237243569579447e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(9.1187650937783327e-01, 4, 4, 1),
              3.3548079608963990e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(5.1792035014062487e-02, 0, 1, 4),
              6.9281675704939105e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.4193660190768185e-01, 4, 0, 3),
              1.0119850571826715e+01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.3345696587510212e-01, 4, 1, 2),
              5.5806134149384112e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(9.3066739040697577e-01, 1, 4, 3),
              1.4313967295458121e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.9433708690303739e-01, 0, 1, 4),
              -5.7723346921905994e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(5.2863029580953635e-01, 1, 4, 3),
              -5.4414463167135507e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(5.4205279699480258e-01, 2, 0, 4),
              -5.9726985207614003e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(8.7364205940608852e-01, 2, 4, 4),
              2.7485097262465064e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.3358678298501812e-01, 3, 4, 4),
              1.3706867971891343e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(1.3014881259808353e-01, 1, 0, 3),
              -8.1688371548958982e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(9.4489827710037877e-01, 4, 3, 4),
              2.8814249234445949e+01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(7.1547824768088042e-01, 1, 3, 4),
              -7.0046545362898827e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(4.4063637042918236e-01, 3, 0, 0),
              5.0000000000000000e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(1.2054662849181708e-01, 3, 1, 1),
              1.0069462747904241e+00, 1e-14);
  EXPECT_NEAR(internal::jacobiP(3.3058145045398180e-01, 2, 3, 0),
              9.6824583655185437e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(2.7764864458588223e-01, 3, 4, 3),
              -8.0848391777248363e-01, 1e-14);
  EXPECT_NEAR(internal::jacobiP(3.7599777517572108e-01, 3, 4, 1),
              8.8148848392300294e-01, 1e-14);
}

TEST(FeSpaceSimplexModal, CheckEvaluationSimplex2D) {
  using Point = Eigen::Vector<double, 2>;
  EXPECT_NEAR(
      internal::simplex2DP(
          Point{5.8099586523728119e-01, 6.9121232266477362e-01}, {4, 2}),
      -4.5642926570056398e-02, 1e-15);
  EXPECT_NEAR(
      internal::simplex2DP(
          Point{4.2437644070602165e-01, 5.1496579377034069e-01}, {2, 2}),
      -4.5580627879689878e-01, 1e-15);
  EXPECT_NEAR(
      internal::simplex2DP(
          Point{1.6214236522026060e-01, 7.1876985500540680e-01}, {3, 0}),
      -2.4192929765729796e-03, 1e-15);
  EXPECT_NEAR(
      internal::simplex2DP(
          Point{5.1022634685035806e-01, 8.1050945104129601e-01}, {3, 3}),
      -1.4369580265128143e-01, 1e-15);
  EXPECT_NEAR(
      internal::simplex2DP(
          Point{6.3383351263986198e-02, 8.1300964450900626e-02}, {0, 0}),
      7.0710678118654746e-01, 1e-15);
  EXPECT_NEAR(
      internal::simplex2DP(
          Point{4.6744523153705253e-02, 3.7481327610974646e-01}, {4, 2}),
      4.1987970763912097e-01, 1e-15);
  EXPECT_NEAR(
      internal::simplex2DP(
          Point{5.3284185977598941e-01, 5.0803471723592952e-01}, {0, 1}),
      1.2620520758538942e+00, 1e-15);
  EXPECT_NEAR(
      internal::simplex2DP(
          Point{4.2995872584502037e-01, 4.4045733222045702e-01}, {1, 0}),
      2.0834861030903867e-01, 1e-15);
}

TEST(FeSpaceSimplexModal, CheckEvaluationSimplex3D) {
  using Point = Eigen::Vector<double, 3>;
  EXPECT_NEAR(
      internal::simplex3DP(Point{3.4998376598480874e-01, 1.9659525043120818e-01,
                                 2.5108385797603106e-01},
                           {3, 2, 2}),
      -6.7820910368439713e-01, 1e-15);
  EXPECT_NEAR(
      internal::simplex3DP(Point{8.3082862789629086e-01, 5.8526409115272426e-01,
                                 5.4972360829113953e-01},
                           {5, 1, 4}),
      -2.6427243186935949e-03, 1e-15);
  EXPECT_NEAR(
      internal::simplex3DP(Point{7.5372909427849533e-01, 3.8044584697535666e-01,
                                 5.6782164072522112e-01},
                           {0, 0, 3}),
      2.0587874579831165e+00, 1e-15);
  EXPECT_NEAR(
      internal::simplex3DP(Point{7.7916723010201117e-01, 9.3401068422918299e-01,
                                 1.2990620847373013e-01},
                           {3, 2, 0}),
      2.9936721730200120e-06, 1e-15);
  EXPECT_NEAR(
      internal::simplex3DP(Point{3.3712264439888151e-01, 1.6218230819324275e-01,
                                 7.9428454068390697e-01},
                           {1, 3, 0}),
      -6.8937139917543677e-05, 1e-15);
}

TEST(FeSpaceSimplexModal, CheckRsToAb) {
  using Point = Eigen::Vector<double, 2>;
  EXPECT_TRUE(
      (internal::rs2ab(Point{0.0000000000000000e+00, 0.0000000000000000e+00}) -
       Point{1.0000000000000000e+00, 0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{0.0000000000000000e+00, 2.0000000000000001e-01}) -
       Point{1.5000000000000000e+00, 2.0000000000000001e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{0.0000000000000000e+00, 4.0000000000000002e-01}) -
       Point{2.3333333333333335e+00, 4.0000000000000002e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{0.0000000000000000e+00, 5.9999999999999998e-01}) -
       Point{4.0000000000000000e+00, 5.9999999999999998e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{0.0000000000000000e+00, 8.0000000000000004e-01}) -
       Point{9.0000000000000018e+00, 8.0000000000000004e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{0.0000000000000000e+00, 1.0000000000000000e+00}) -
       Point{-1.0000000000000000e+0, 1.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{2.0000000000000001e-01, 0.0000000000000000e+00}) -
       Point{1.3999999999999999e+00, 0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{2.0000000000000001e-01, 2.0000000000000001e-01}) -
       Point{1.9999999999999996e+00, 2.0000000000000001e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{2.0000000000000001e-01, 4.0000000000000002e-01}) -
       Point{3.0000000000000000e+00, 4.0000000000000002e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{2.0000000000000001e-01, 5.9999999999999998e-01}) -
       Point{4.9999999999999991e+00, 5.9999999999999998e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{2.0000000000000001e-01, 8.0000000000000004e-01}) -
       Point{1.1000000000000002e+01, 8.0000000000000004e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{4.0000000000000002e-01, 0.0000000000000000e+00}) -
       Point{1.7999999999999998e+00, 0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{4.0000000000000002e-01, 2.0000000000000001e-01}) -
       Point{2.4999999999999996e+00, 2.0000000000000001e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{4.0000000000000002e-01, 4.0000000000000002e-01}) -
       Point{3.6666666666666670e+00, 4.0000000000000002e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{4.0000000000000002e-01, 5.9999999999999998e-01}) -
       Point{5.9999999999999991e+00, 5.9999999999999998e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{5.9999999999999998e-01, 0.0000000000000000e+00}) -
       Point{2.2000000000000002e+00, 0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{5.9999999999999998e-01, 2.0000000000000001e-01}) -
       Point{3.0000000000000000e+00, 2.0000000000000001e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{5.9999999999999998e-01, 4.0000000000000002e-01}) -
       Point{4.3333333333333339e+00, 4.0000000000000002e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{8.0000000000000004e-01, 0.0000000000000000e+00}) -
       Point{2.6000000000000001e+00, 0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{8.0000000000000004e-01, 2.0000000000000001e-01}) -
       Point{3.5000000000000000e+00, 2.0000000000000001e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rs2ab(Point{1.0000000000000000e+00, 0.0000000000000000e+00}) -
       Point{3.0000000000000000e+00, 0.0000000000000000e+00})
          .norm() < 1e-15);
}

TEST(FeSpaceSimplexModal, CheckRstToAbc) {
  using Point = Eigen::Vector<double, 3>;
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                               0.0000000000000000e+00}) -
       Point{-1.0000000000000000e+00, 1.0000000000000000e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                               1.6666666666666666e-01}) -
       Point{-1.3000000000000000e+01, 1.3999999999999999e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                               3.3333333333333331e-01}) -
       Point{-7.0000000000000000e+00, 1.9999999999999996e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                               5.0000000000000000e-01}) -
       Point{-5.0000000000000000e+00, 3.0000000000000000e+00,
             5.0000000000000000e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                               6.6666666666666663e-01}) -
       Point{-4.0000000000000000e+00, 4.9999999999999991e+00,
             6.6666666666666663e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                               8.3333333333333337e-01}) -
       Point{-3.3999999999999999e+00, 1.1000000000000004e+01,
             8.3333333333333337e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                               1.0000000000000000e+00}) -
       Point{-3.0000000000000000e+00, -1.0000000000000000e+00,
             1.0000000000000000e+0})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 1.6666666666666666e-01,
                               0.0000000000000000e+00}) -
       Point{-1.3000000000000000e+01, 1.3333333333333335e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 1.6666666666666666e-01,
                               1.6666666666666666e-01}) -
       Point{-7.0000000000000000e+00, 1.8000000000000003e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 1.6666666666666666e-01,
                               3.3333333333333331e-01}) -
       Point{-5.0000000000000000e+00, 2.5000000000000000e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 1.6666666666666666e-01,
                               5.0000000000000000e-01}) -
       Point{-4.0000000000000000e+00, 3.6666666666666670e+00,
             5.0000000000000000e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 1.6666666666666666e-01,
                               6.6666666666666663e-01}) -
       Point{-3.4000000000000004e+00, 6.0000000000000000e+00,
             6.6666666666666663e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 1.6666666666666666e-01,
                               8.3333333333333337e-01}) -
       Point{-3.0000000000000000e+00, 1.3000000000000004e+01,
             8.3333333333333337e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 3.3333333333333331e-01,
                               0.0000000000000000e+00}) -
       Point{-7.0000000000000000e+00, 1.6666666666666665e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 3.3333333333333331e-01,
                               1.6666666666666666e-01}) -
       Point{-5.0000000000000000e+00, 2.1999999999999997e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 3.3333333333333331e-01,
                               3.3333333333333331e-01}) -
       Point{-4.0000000000000000e+00, 2.9999999999999996e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 3.3333333333333331e-01,
                               5.0000000000000000e-01}) -
       Point{-3.4000000000000004e+00, 4.3333333333333330e+00,
             5.0000000000000000e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 3.3333333333333331e-01,
                               6.6666666666666663e-01}) -
       Point{-3.0000000000000000e+00, 6.9999999999999991e+00,
             6.6666666666666663e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 5.0000000000000000e-01,
                               0.0000000000000000e+00}) -
       Point{-5.0000000000000000e+00, 2.0000000000000000e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 5.0000000000000000e-01,
                               1.6666666666666666e-01}) -
       Point{-4.0000000000000000e+00, 2.5999999999999996e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 5.0000000000000000e-01,
                               3.3333333333333331e-01}) -
       Point{-3.4000000000000004e+00, 3.4999999999999991e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 5.0000000000000000e-01,
                               5.0000000000000000e-01}) -
       Point{-3.0000000000000000e+00, 5.0000000000000000e+00,
             5.0000000000000000e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 6.6666666666666663e-01,
                               0.0000000000000000e+00}) -
       Point{-4.0000000000000000e+00, 2.3333333333333330e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 6.6666666666666663e-01,
                               1.6666666666666666e-01}) -
       Point{-3.4000000000000004e+00, 2.9999999999999996e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 6.6666666666666663e-01,
                               3.3333333333333331e-01}) -
       Point{-3.0000000000000000e+00, 3.9999999999999991e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 8.3333333333333337e-01,
                               0.0000000000000000e+00}) -
       Point{-3.3999999999999999e+00, 2.6666666666666670e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 8.3333333333333337e-01,
                               1.6666666666666666e-01}) -
       Point{-3.0000000000000000e+00, 3.4000000000000004e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{0.0000000000000000e+00, 1.0000000000000000e+00,
                               0.0000000000000000e+00}) -
       Point{-3.0000000000000000e+00, 3.0000000000000000e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 0.0000000000000000e+00,
                               0.0000000000000000e+00}) -
       Point{-1.0000000000000000e+00, 1.0000000000000000e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 0.0000000000000000e+00,
                               1.6666666666666666e-01}) -
       Point{-1.5000000000000002e+01, 1.3999999999999999e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 0.0000000000000000e+00,
                               3.3333333333333331e-01}) -
       Point{-8.0000000000000000e+00, 1.9999999999999996e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 0.0000000000000000e+00,
                               5.0000000000000000e-01}) -
       Point{-5.6666666666666670e+00, 3.0000000000000000e+00,
             5.0000000000000000e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 0.0000000000000000e+00,
                               6.6666666666666663e-01}) -
       Point{-4.5000000000000000e+00, 4.9999999999999991e+00,
             6.6666666666666663e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 0.0000000000000000e+00,
                               8.3333333333333337e-01}) -
       Point{-3.8000000000000003e+00, 1.1000000000000004e+01,
             8.3333333333333337e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 1.6666666666666666e-01,
                               0.0000000000000000e+00}) -
       Point{-1.5000000000000002e+01, 1.3333333333333335e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 1.6666666666666666e-01,
                               1.6666666666666666e-01}) -
       Point{-8.0000000000000000e+00, 1.8000000000000003e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 1.6666666666666666e-01,
                               3.3333333333333331e-01}) -
       Point{-5.6666666666666670e+00, 2.5000000000000000e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 1.6666666666666666e-01,
                               5.0000000000000000e-01}) -
       Point{-4.5000000000000000e+00, 3.6666666666666670e+00,
             5.0000000000000000e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 1.6666666666666666e-01,
                               6.6666666666666663e-01}) -
       Point{-3.8000000000000003e+00, 6.0000000000000000e+00,
             6.6666666666666663e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 3.3333333333333331e-01,
                               0.0000000000000000e+00}) -
       Point{-8.0000000000000000e+00, 1.6666666666666665e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 3.3333333333333331e-01,
                               1.6666666666666666e-01}) -
       Point{-5.6666666666666670e+00, 2.1999999999999997e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 3.3333333333333331e-01,
                               3.3333333333333331e-01}) -
       Point{-4.5000000000000000e+00, 2.9999999999999996e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 3.3333333333333331e-01,
                               5.0000000000000000e-01}) -
       Point{-3.8000000000000003e+00, 4.3333333333333330e+00,
             5.0000000000000000e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 5.0000000000000000e-01,
                               0.0000000000000000e+00}) -
       Point{-5.6666666666666670e+00, 2.0000000000000000e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 5.0000000000000000e-01,
                               1.6666666666666666e-01}) -
       Point{-4.5000000000000000e+00, 2.5999999999999996e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 5.0000000000000000e-01,
                               3.3333333333333331e-01}) -
       Point{-3.8000000000000003e+00, 3.4999999999999991e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 6.6666666666666663e-01,
                               0.0000000000000000e+00}) -
       Point{-4.5000000000000000e+00, 2.3333333333333330e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 6.6666666666666663e-01,
                               1.6666666666666666e-01}) -
       Point{-3.8000000000000003e+00, 2.9999999999999996e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.6666666666666666e-01, 8.3333333333333337e-01,
                               0.0000000000000000e+00}) -
       Point{-3.8000000000000003e+00, 2.6666666666666670e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 0.0000000000000000e+00,
                               0.0000000000000000e+00}) -
       Point{-1.0000000000000000e+00, 1.0000000000000000e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 0.0000000000000000e+00,
                               1.6666666666666666e-01}) -
       Point{-1.7000000000000000e+01, 1.3999999999999999e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 0.0000000000000000e+00,
                               3.3333333333333331e-01}) -
       Point{-9.0000000000000000e+00, 1.9999999999999996e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 0.0000000000000000e+00,
                               5.0000000000000000e-01}) -
       Point{-6.3333333333333330e+00, 3.0000000000000000e+00,
             5.0000000000000000e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 0.0000000000000000e+00,
                               6.6666666666666663e-01}) -
       Point{-5.0000000000000000e+00, 4.9999999999999991e+00,
             6.6666666666666663e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 1.6666666666666666e-01,
                               0.0000000000000000e+00}) -
       Point{-1.7000000000000000e+01, 1.3333333333333335e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 1.6666666666666666e-01,
                               1.6666666666666666e-01}) -
       Point{-9.0000000000000000e+00, 1.8000000000000003e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 1.6666666666666666e-01,
                               3.3333333333333331e-01}) -
       Point{-6.3333333333333330e+00, 2.5000000000000000e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 1.6666666666666666e-01,
                               5.0000000000000000e-01}) -
       Point{-5.0000000000000000e+00, 3.6666666666666670e+00,
             5.0000000000000000e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 3.3333333333333331e-01,
                               0.0000000000000000e+00}) -
       Point{-9.0000000000000000e+00, 1.6666666666666665e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 3.3333333333333331e-01,
                               1.6666666666666666e-01}) -
       Point{-6.3333333333333330e+00, 2.1999999999999997e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 3.3333333333333331e-01,
                               3.3333333333333331e-01}) -
       Point{-5.0000000000000000e+00, 2.9999999999999996e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 5.0000000000000000e-01,
                               0.0000000000000000e+00}) -
       Point{-6.3333333333333330e+00, 2.0000000000000000e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 5.0000000000000000e-01,
                               1.6666666666666666e-01}) -
       Point{-5.0000000000000000e+00, 2.5999999999999996e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{3.3333333333333331e-01, 6.6666666666666663e-01,
                               0.0000000000000000e+00}) -
       Point{-5.0000000000000000e+00, 2.3333333333333330e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{5.0000000000000000e-01, 0.0000000000000000e+00,
                               0.0000000000000000e+00}) -
       Point{-1.0000000000000000e+00, 1.0000000000000000e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{5.0000000000000000e-01, 0.0000000000000000e+00,
                               1.6666666666666666e-01}) -
       Point{-1.9000000000000000e+01, 1.3999999999999999e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{5.0000000000000000e-01, 0.0000000000000000e+00,
                               3.3333333333333331e-01}) -
       Point{-1.0000000000000000e+01, 1.9999999999999996e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{5.0000000000000000e-01, 0.0000000000000000e+00,
                               5.0000000000000000e-01}) -
       Point{-7.0000000000000000e+00, 3.0000000000000000e+00,
             5.0000000000000000e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{5.0000000000000000e-01, 1.6666666666666666e-01,
                               0.0000000000000000e+00}) -
       Point{-1.9000000000000000e+01, 1.3333333333333335e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{5.0000000000000000e-01, 1.6666666666666666e-01,
                               1.6666666666666666e-01}) -
       Point{-1.0000000000000000e+01, 1.8000000000000003e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{5.0000000000000000e-01, 1.6666666666666666e-01,
                               3.3333333333333331e-01}) -
       Point{-7.0000000000000000e+00, 2.5000000000000000e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{5.0000000000000000e-01, 3.3333333333333331e-01,
                               0.0000000000000000e+00}) -
       Point{-1.0000000000000000e+01, 1.6666666666666665e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{5.0000000000000000e-01, 3.3333333333333331e-01,
                               1.6666666666666666e-01}) -
       Point{-7.0000000000000000e+00, 2.1999999999999997e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{5.0000000000000000e-01, 5.0000000000000000e-01,
                               0.0000000000000000e+00}) -
       Point{-7.0000000000000000e+00, 2.0000000000000000e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{6.6666666666666663e-01, 0.0000000000000000e+00,
                               0.0000000000000000e+00}) -
       Point{-1.0000000000000000e+00, 1.0000000000000000e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{6.6666666666666663e-01, 0.0000000000000000e+00,
                               1.6666666666666666e-01}) -
       Point{-2.1000000000000000e+01, 1.3999999999999999e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{6.6666666666666663e-01, 0.0000000000000000e+00,
                               3.3333333333333331e-01}) -
       Point{-1.1000000000000000e+01, 1.9999999999999996e+00,
             3.3333333333333331e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{6.6666666666666663e-01, 1.6666666666666666e-01,
                               0.0000000000000000e+00}) -
       Point{-2.1000000000000000e+01, 1.3333333333333335e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{6.6666666666666663e-01, 1.6666666666666666e-01,
                               1.6666666666666666e-01}) -
       Point{-1.1000000000000000e+01, 1.8000000000000003e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{6.6666666666666663e-01, 3.3333333333333331e-01,
                               0.0000000000000000e+00}) -
       Point{-1.1000000000000000e+01, 1.6666666666666665e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{8.3333333333333337e-01, 0.0000000000000000e+00,
                               0.0000000000000000e+00}) -
       Point{-1.0000000000000000e+00, 1.0000000000000000e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{8.3333333333333337e-01, 0.0000000000000000e+00,
                               1.6666666666666666e-01}) -
       Point{-2.3000000000000004e+01, 1.3999999999999999e+00,
             1.6666666666666666e-01})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{8.3333333333333337e-01, 1.6666666666666666e-01,
                               0.0000000000000000e+00}) -
       Point{-2.3000000000000004e+01, 1.3333333333333335e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
  EXPECT_TRUE(
      (internal::rst2abc(Point{1.0000000000000000e+00, 0.0000000000000000e+00,
                               0.0000000000000000e+00}) -
       Point{-1.0000000000000000e+00, 1.0000000000000000e+00,
             0.0000000000000000e+00})
          .norm() < 1e-15);
}

}  // namespace fe

}  // namespace vulpes