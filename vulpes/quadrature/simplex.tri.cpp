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

#include "vulpes/quadrature/simplex.hpp"

#include <cassert>
#include <cstddef>

#include "vulpes/quadrature/qrule.hpp"

namespace vulpes {
namespace qrule {

/**
 * @brief Get the tabled quadrature rule of selected degree for a triangle
 *
 * We mainly use the Witherden-Vincent rules due to their high numerical
 * precision. Values are computed using
 * [Polyquad](https://github.com/MatteoCaldana/Polyquad). Tables are available
 * as supplementary data to the paper
 * [link](https://ars.els-cdn.com/content/image/1-s2.0-S0898122115001224-mmc1.zip).
 * All the rules are PI.
 *
 * We tested them with all the monomials, they are accurate up to 38 digits.
 *
 * *F.D: Witherden, P.E. Vincent. the identification of symmetric quadrature
 * rules for finite element methods'. Computers and Mathematics with
 * Applications 69 (2015) 1232-1241.
 * [DOI 10.1016/j.camwa.2015.03.017](https://doi.org/10.1016/j.camwa.2015.03.017)*
 *
 * Since the Witherden-Vincent rules lack a formula of order three, for this
 * specific case we use the (internal) Hillion rule. To ensure the best accuracy
 * we apply few iterations of gradient descent in arbitrary precision to the
 * rule (the loss function is the error on the integrations of the monomials,
 * symmetry of the formula is preserved).
 *
 * *P. Hillion, 'Numerical Integration on a Triangle', International Journal for
 * Numerical Methods in Engineering, Vol. 11, (1977), pp.797-815.*
 */
const QuadratureRule<mpf_class, 2>& getTriangleTabledQuadrature(
    std::size_t deg) {
  assert(
      deg > 0 && deg <= num_triangle_tabled_rules &&
      "Tabled rule not available for this degree");
  static constexpr int mpf_precision = 256;
  static const QuadratureRule<mpf_class, 2> rules[] = {
      // Witherden and Vincent, degree 1
      {
          {
              {{mpf_class(
                    "-0.33333333333333333333333333333333333333", mpf_precision),
                mpf_class(
                    "-0.33333333333333333333333333333333333333",
                    mpf_precision)},
               2},
          },
          1,
      },
      // Witherden and Vincent, degree 2
      {
          {
              {{mpf_class(
                    "-0.66666666666666666666666666666666666667", mpf_precision),
                mpf_class(
                    "0.33333333333333333333333333333333333333", mpf_precision)},
               mpf_class(
                   "0.66666666666666666666666666666666666667", mpf_precision)},
              {{mpf_class(
                    "0.33333333333333333333333333333333333333", mpf_precision),
                mpf_class(
                    "-0.66666666666666666666666666666666666667",
                    mpf_precision)},
               mpf_class(
                   "0.66666666666666666666666666666666666667", mpf_precision)},
              {{mpf_class(
                    "-0.66666666666666666666666666666666666667", mpf_precision),
                mpf_class(
                    "-0.66666666666666666666666666666666666667",
                    mpf_precision)},
               mpf_class(
                   "0.66666666666666666666666666666666666667", mpf_precision)},
          },
          2,
      },
      // Hillion I, degree 3
      // a gradient descent on monomials residual in multiple precision
      // with enforcing of the symmetry was applied to enhance accuracy
      // to about 1e-18
      {
          {
              {{mpf_class("3.32780492029402717028e-01", mpf_precision),
                mpf_class("-6.42882543472767181437e-01", mpf_precision)},
               mpf_class("6.36082763487954452008e-01", mpf_precision)},
              {{mpf_class("-6.42882543472767181437e-01", mpf_precision),
                mpf_class("3.32780492029402717028e-01", mpf_precision)},
               mpf_class("6.36082763487954452008e-01", mpf_precision)},
              {{mpf_class("-4.39960169001852017366e-01", mpf_precision),
                mpf_class("-8.49937779554783760205e-01", mpf_precision)},
               mpf_class("3.63917236512045547998e-01", mpf_precision)},
              {{mpf_class("-8.49937779554783760205e-01", mpf_precision),
                mpf_class("-4.39960169001852017366e-01", mpf_precision)},
               mpf_class("3.63917236512045547998e-01", mpf_precision)},
          },
          3,
      },
      // Witherden and Vincent, degree 4
      {
          {
              {{mpf_class(
                    "-0.1081030181680702273633414922338960232", mpf_precision),
                mpf_class(
                    "-0.7837939636638595452733170155322079536", mpf_precision)},
               mpf_class(
                   "0.44676317935602293139001401686624560874", mpf_precision)},
              {{mpf_class(
                    "-0.7837939636638595452733170155322079536", mpf_precision),
                mpf_class(
                    "-0.1081030181680702273633414922338960232", mpf_precision)},
               mpf_class(
                   "0.44676317935602293139001401686624560874", mpf_precision)},
              {{mpf_class(
                    "-0.1081030181680702273633414922338960232", mpf_precision),
                mpf_class(
                    "-0.1081030181680702273633414922338960232", mpf_precision)},
               mpf_class(
                   "0.44676317935602293139001401686624560874", mpf_precision)},
              {{mpf_class(
                    "-0.81684757298045851308085707319559698429", mpf_precision),
                mpf_class(
                    "0.63369514596091702616171414639119396858", mpf_precision)},
               mpf_class(
                   "0.21990348731064373527665264980042105793", mpf_precision)},
              {{mpf_class(
                    "0.63369514596091702616171414639119396858", mpf_precision),
                mpf_class(
                    "-0.81684757298045851308085707319559698429",
                    mpf_precision)},
               mpf_class(
                   "0.21990348731064373527665264980042105793", mpf_precision)},
              {{mpf_class(
                    "-0.81684757298045851308085707319559698429", mpf_precision),
                mpf_class(
                    "-0.81684757298045851308085707319559698429",
                    mpf_precision)},
               mpf_class(
                   "0.21990348731064373527665264980042105793", mpf_precision)},
          },
          4,
      },
      // Witherden and Vincent, degree 5
      {
          {
              {{mpf_class(
                    "-0.33333333333333333333333333333333333333", mpf_precision),
                mpf_class(
                    "-0.33333333333333333333333333333333333333",
                    mpf_precision)},
               mpf_class("0.45", mpf_precision)},
              {{mpf_class(
                    "-0.79742698535308732239802527616975234389", mpf_precision),
                mpf_class(
                    "0.59485397070617464479605055233950468778", mpf_precision)},
               mpf_class(
                   "0.25187836108965430519136789100036266732", mpf_precision)},
              {{mpf_class(
                    "0.59485397070617464479605055233950468778", mpf_precision),
                mpf_class(
                    "-0.79742698535308732239802527616975234389",
                    mpf_precision)},
               mpf_class(
                   "0.25187836108965430519136789100036266732", mpf_precision)},
              {{mpf_class(
                    "-0.79742698535308732239802527616975234389", mpf_precision),
                mpf_class(
                    "-0.79742698535308732239802527616975234389",
                    mpf_precision)},
               mpf_class(
                   "0.25187836108965430519136789100036266732", mpf_precision)},
              {{mpf_class(
                    "-0.059715871789769820459117580973104798968",
                    mpf_precision),
                mpf_class(
                    "-0.88056825642046035908176483805379040206",
                    mpf_precision)},
               mpf_class(
                   "0.26478830557701236147529877566630399935", mpf_precision)},
              {{mpf_class(
                    "-0.88056825642046035908176483805379040206", mpf_precision),
                mpf_class(
                    "-0.059715871789769820459117580973104798968",
                    mpf_precision)},
               mpf_class(
                   "0.26478830557701236147529877566630399935", mpf_precision)},
              {{mpf_class(
                    "-0.059715871789769820459117580973104798968",
                    mpf_precision),
                mpf_class(
                    "-0.059715871789769820459117580973104798968",
                    mpf_precision)},
               mpf_class(
                   "0.26478830557701236147529877566630399935", mpf_precision)},
          },
          5,
      },
      // Witherden and Vincent, degree 6
      {
          {
              {{mpf_class(
                    "-0.87382197101699554331933679425836168532", mpf_precision),
                mpf_class(
                    "0.74764394203399108663867358851672337064", mpf_precision)},
               mpf_class(
                   "0.10168981274041363384187361821373796809", mpf_precision)},
              {{mpf_class(
                    "0.74764394203399108663867358851672337064", mpf_precision),
                mpf_class(
                    "-0.87382197101699554331933679425836168532",
                    mpf_precision)},
               mpf_class(
                   "0.10168981274041363384187361821373796809", mpf_precision)},
              {{mpf_class(
                    "-0.87382197101699554331933679425836168532", mpf_precision),
                mpf_class(
                    "-0.87382197101699554331933679425836168532",
                    mpf_precision)},
               mpf_class(
                   "0.10168981274041363384187361821373796809", mpf_precision)},
              {{mpf_class(
                    "-0.50142650965817915741672289378596184782", mpf_precision),
                mpf_class(
                    "0.0028530193163583148334457875719236956481",
                    mpf_precision)},
               mpf_class(
                   "0.23357255145275873205057922277115888265", mpf_precision)},
              {{mpf_class(
                    "0.0028530193163583148334457875719236956481",
                    mpf_precision),
                mpf_class(
                    "-0.50142650965817915741672289378596184782",
                    mpf_precision)},
               mpf_class(
                   "0.23357255145275873205057922277115888265", mpf_precision)},
              {{mpf_class(
                    "-0.50142650965817915741672289378596184782", mpf_precision),
                mpf_class(
                    "-0.50142650965817915741672289378596184782",
                    mpf_precision)},
               mpf_class(
                   "0.23357255145275873205057922277115888265", mpf_precision)},
              {{mpf_class(
                    "-0.89370990031036610529350065673720370601", mpf_precision),
                mpf_class(
                    "0.27300499824279729446028518882409939961", mpf_precision)},
               mpf_class(
                   "0.16570215123674715038710691284088490796", mpf_precision)},
              {{mpf_class(
                    "0.27300499824279729446028518882409939961", mpf_precision),
                mpf_class(
                    "-0.89370990031036610529350065673720370601",
                    mpf_precision)},
               mpf_class(
                   "0.16570215123674715038710691284088490796", mpf_precision)},
              {{mpf_class(
                    "-0.37929509793243118916678453208689569359", mpf_precision),
                mpf_class(
                    "0.27300499824279729446028518882409939961", mpf_precision)},
               mpf_class(
                   "0.16570215123674715038710691284088490796", mpf_precision)},
              {{mpf_class(
                    "0.27300499824279729446028518882409939961", mpf_precision),
                mpf_class(
                    "-0.37929509793243118916678453208689569359",
                    mpf_precision)},
               mpf_class(
                   "0.16570215123674715038710691284088490796", mpf_precision)},
              {{mpf_class(
                    "-0.37929509793243118916678453208689569359", mpf_precision),
                mpf_class(
                    "-0.89370990031036610529350065673720370601",
                    mpf_precision)},
               mpf_class(
                   "0.16570215123674715038710691284088490796", mpf_precision)},
              {{mpf_class(
                    "-0.89370990031036610529350065673720370601", mpf_precision),
                mpf_class(
                    "-0.37929509793243118916678453208689569359",
                    mpf_precision)},
               mpf_class(
                   "0.16570215123674715038710691284088490796", mpf_precision)},
          },
          6,
      },
      // Witherden and Vincent, degree 7
      {
          {
              {{mpf_class(
                    "-0.93253870289082430257005654739836752385", mpf_precision),
                mpf_class(
                    "0.8650774057816486051401130947967350477", mpf_precision)},
               mpf_class(
                   "0.033090100221584262071955896945834891238", mpf_precision)},
              {{mpf_class(
                    "0.8650774057816486051401130947967350477", mpf_precision),
                mpf_class(
                    "-0.93253870289082430257005654739836752385",
                    mpf_precision)},
               mpf_class(
                   "0.033090100221584262071955896945834891238", mpf_precision)},
              {{mpf_class(
                    "-0.93253870289082430257005654739836752385", mpf_precision),
                mpf_class(
                    "-0.93253870289082430257005654739836752385",
                    mpf_precision)},
               mpf_class(
                   "0.033090100221584262071955896945834891238", mpf_precision)},
              {{mpf_class(
                    "-0.51684523480919288209962646032443600082", mpf_precision),
                mpf_class(
                    "0.033690469618385764199252920648872001638",
                    mpf_precision)},
               mpf_class(
                   "0.25588834246031114556580247036929262133", mpf_precision)},
              {{mpf_class(
                    "0.033690469618385764199252920648872001638", mpf_precision),
                mpf_class(
                    "-0.51684523480919288209962646032443600082",
                    mpf_precision)},
               mpf_class(
                   "0.25588834246031114556580247036929262133", mpf_precision)},
              {{mpf_class(
                    "-0.51684523480919288209962646032443600082", mpf_precision),
                mpf_class(
                    "-0.51684523480919288209962646032443600082",
                    mpf_precision)},
               mpf_class(
                   "0.25588834246031114556580247036929262133", mpf_precision)},
              {{mpf_class(
                    "-0.051380614990563531580838528101628435036",
                    mpf_precision),
                mpf_class(
                    "-0.89723877001887293683832294379674312993",
                    mpf_precision)},
               mpf_class(
                   "0.15417329237197213566964304166748277293", mpf_precision)},
              {{mpf_class(
                    "-0.89723877001887293683832294379674312993", mpf_precision),
                mpf_class(
                    "-0.051380614990563531580838528101628435036",
                    mpf_precision)},
               mpf_class(
                   "0.15417329237197213566964304166748277293", mpf_precision)},
              {{mpf_class(
                    "-0.051380614990563531580838528101628435036",
                    mpf_precision),
                mpf_class(
                    "-0.051380614990563531580838528101628435036",
                    mpf_precision)},
               mpf_class(
                   "0.15417329237197213566964304166748277293", mpf_precision)},
              {{mpf_class(
                    "-0.90592671069480953331718004928623004897", mpf_precision),
                mpf_class(
                    "0.50856008110010635471247864925623992738", mpf_precision)},
               mpf_class(
                   "0.11175746580639956167963262884202819059", mpf_precision)},
              {{mpf_class(
                    "0.50856008110010635471247864925623992738", mpf_precision),
                mpf_class(
                    "-0.90592671069480953331718004928623004897",
                    mpf_precision)},
               mpf_class(
                   "0.11175746580639956167963262884202819059", mpf_precision)},
              {{mpf_class(
                    "-0.60263337040529682139529859997000987842", mpf_precision),
                mpf_class(
                    "0.50856008110010635471247864925623992738", mpf_precision)},
               mpf_class(
                   "0.11175746580639956167963262884202819059", mpf_precision)},
              {{mpf_class(
                    "0.50856008110010635471247864925623992738", mpf_precision),
                mpf_class(
                    "-0.60263337040529682139529859997000987842",
                    mpf_precision)},
               mpf_class(
                   "0.11175746580639956167963262884202819059", mpf_precision)},
              {{mpf_class(
                    "-0.60263337040529682139529859997000987842", mpf_precision),
                mpf_class(
                    "-0.90592671069480953331718004928623004897",
                    mpf_precision)},
               mpf_class(
                   "0.11175746580639956167963262884202819059", mpf_precision)},
              {{mpf_class(
                    "-0.90592671069480953331718004928623004897", mpf_precision),
                mpf_class(
                    "-0.60263337040529682139529859997000987842",
                    mpf_precision)},
               mpf_class(
                   "0.11175746580639956167963262884202819059", mpf_precision)},
          },
          7,
      },
      // Witherden and Vincent, degree 8
      {
          {
              {{mpf_class(
                    "-0.33333333333333333333333333333333333333", mpf_precision),
                mpf_class(
                    "-0.33333333333333333333333333333333333333",
                    mpf_precision)},
               mpf_class(
                   "0.2886312153555743365021822209781292496", mpf_precision)},
              {{mpf_class(
                    "-0.081414823414553687942368971011661355879",
                    mpf_precision),
                mpf_class(
                    "-0.83717035317089262411526205797667728824",
                    mpf_precision)},
               mpf_class(
                   "0.1901832685345692495877922087771686332", mpf_precision)},
              {{mpf_class(
                    "-0.83717035317089262411526205797667728824", mpf_precision),
                mpf_class(
                    "-0.081414823414553687942368971011661355879",
                    mpf_precision)},
               mpf_class(
                   "0.1901832685345692495877922087771686332", mpf_precision)},
              {{mpf_class(
                    "-0.081414823414553687942368971011661355879",
                    mpf_precision),
                mpf_class(
                    "-0.081414823414553687942368971011661355879",
                    mpf_precision)},
               mpf_class(
                   "0.1901832685345692495877922087771686332", mpf_precision)},
              {{mpf_class(
                    "-0.65886138449647958675541299701707099796", mpf_precision),
                mpf_class(
                    "0.31772276899295917351082599403414199593", mpf_precision)},
               mpf_class(
                   "0.20643474106943650056358310058425806003", mpf_precision)},
              {{mpf_class(
                    "0.31772276899295917351082599403414199593", mpf_precision),
                mpf_class(
                    "-0.65886138449647958675541299701707099796",
                    mpf_precision)},
               mpf_class(
                   "0.20643474106943650056358310058425806003", mpf_precision)},
              {{mpf_class(
                    "-0.65886138449647958675541299701707099796", mpf_precision),
                mpf_class(
                    "-0.65886138449647958675541299701707099796",
                    mpf_precision)},
               mpf_class(
                   "0.20643474106943650056358310058425806003", mpf_precision)},
              {{mpf_class(
                    "-0.89890554336593804908315289880680210631", mpf_precision),
                mpf_class(
                    "0.79781108673187609816630579761360421262", mpf_precision)},
               mpf_class(
                   "0.064916995246396160621851856683561193593", mpf_precision)},
              {{mpf_class(
                    "0.79781108673187609816630579761360421262", mpf_precision),
                mpf_class(
                    "-0.89890554336593804908315289880680210631",
                    mpf_precision)},
               mpf_class(
                   "0.064916995246396160621851856683561193593", mpf_precision)},
              {{mpf_class(
                    "-0.89890554336593804908315289880680210631", mpf_precision),
                mpf_class(
                    "-0.89890554336593804908315289880680210631",
                    mpf_precision)},
               mpf_class(
                   "0.064916995246396160621851856683561193593", mpf_precision)},
              {{mpf_class(
                    "-0.98321044518008478932557233092141110162", mpf_precision),
                mpf_class(
                    "0.45698478591080856248200075835212392604", mpf_precision)},
               mpf_class(
                   "0.05446062834886998852968938014781784832", mpf_precision)},
              {{mpf_class(
                    "0.45698478591080856248200075835212392604", mpf_precision),
                mpf_class(
                    "-0.98321044518008478932557233092141110162",
                    mpf_precision)},
               mpf_class(
                   "0.05446062834886998852968938014781784832", mpf_precision)},
              {{mpf_class(
                    "-0.47377434073072377315642842743071282442", mpf_precision),
                mpf_class(
                    "0.45698478591080856248200075835212392604", mpf_precision)},
               mpf_class(
                   "0.05446062834886998852968938014781784832", mpf_precision)},
              {{mpf_class(
                    "0.45698478591080856248200075835212392604", mpf_precision),
                mpf_class(
                    "-0.47377434073072377315642842743071282442",
                    mpf_precision)},
               mpf_class(
                   "0.05446062834886998852968938014781784832", mpf_precision)},
              {{mpf_class(
                    "-0.47377434073072377315642842743071282442", mpf_precision),
                mpf_class(
                    "-0.98321044518008478932557233092141110162",
                    mpf_precision)},
               mpf_class(
                   "0.05446062834886998852968938014781784832", mpf_precision)},
              {{mpf_class(
                    "-0.98321044518008478932557233092141110162", mpf_precision),
                mpf_class(
                    "-0.47377434073072377315642842743071282442",
                    mpf_precision)},
               mpf_class(
                   "0.05446062834886998852968938014781784832", mpf_precision)},
          },
          8,
      },
      // Witherden and Vincent, degree 9
      {
          {
              {{mpf_class(
                    "-0.33333333333333333333333333333333333333", mpf_precision),
                mpf_class(
                    "-0.33333333333333333333333333333333333333",
                    mpf_precision)},
               mpf_class(
                   "0.19427159256559766763848396501457725948", mpf_precision)},
              {{mpf_class(
                    "-0.12582081701412672546013927112929005464", mpf_precision),
                mpf_class(
                    "-0.74835836597174654907972145774141989072",
                    mpf_precision)},
               mpf_class(
                   "0.15565508200954855863347871259880791224", mpf_precision)},
              {{mpf_class(
                    "-0.74835836597174654907972145774141989072", mpf_precision),
                mpf_class(
                    "-0.12582081701412672546013927112929005464",
                    mpf_precision)},
               mpf_class(
                   "0.15565508200954855863347871259880791224", mpf_precision)},
              {{mpf_class(
                    "-0.12582081701412672546013927112929005464", mpf_precision),
                mpf_class(
                    "-0.12582081701412672546013927112929005464",
                    mpf_precision)},
               mpf_class(
                   "0.15565508200954855863347871259880791224", mpf_precision)},
              {{mpf_class(
                    "-0.62359292876193453951807743906532886378", mpf_precision),
                mpf_class(
                    "0.24718585752386907903615487813065772755", mpf_precision)},
               mpf_class(
                   "0.1592954778544205060657835485280905465", mpf_precision)},
              {{mpf_class(
                    "0.24718585752386907903615487813065772755", mpf_precision),
                mpf_class(
                    "-0.62359292876193453951807743906532886378",
                    mpf_precision)},
               mpf_class(
                   "0.1592954778544205060657835485280905465", mpf_precision)},
              {{mpf_class(
                    "-0.62359292876193453951807743906532886378", mpf_precision),
                mpf_class(
                    "-0.62359292876193453951807743906532886378",
                    mpf_precision)},
               mpf_class(
                   "0.1592954778544205060657835485280905465", mpf_precision)},
              {{mpf_class(
                    "-0.020634961602524744432586150327614401262",
                    mpf_precision),
                mpf_class(
                    "-0.95873007679495051113482769934477119748",
                    mpf_precision)},
               mpf_class(
                   "0.062669400454278141073709662574418630986", mpf_precision)},
              {{mpf_class(
                    "-0.95873007679495051113482769934477119748", mpf_precision),
                mpf_class(
                    "-0.020634961602524744432586150327614401262",
                    mpf_precision)},
               mpf_class(
                   "0.062669400454278141073709662574418630986", mpf_precision)},
              {{mpf_class(
                    "-0.020634961602524744432586150327614401262",
                    mpf_precision),
                mpf_class(
                    "-0.020634961602524744432586150327614401262",
                    mpf_precision)},
               mpf_class(
                   "0.062669400454278141073709662574418630986", mpf_precision)},
              {{mpf_class(
                    "-0.91054097321109458026978682006744727", mpf_precision),
                mpf_class(
                    "0.82108194642218916053957364013489454", mpf_precision)},
               mpf_class(
                   "0.051155351317396062523357597117999647955", mpf_precision)},
              {{mpf_class(
                    "0.82108194642218916053957364013489454", mpf_precision),
                mpf_class(
                    "-0.91054097321109458026978682006744727", mpf_precision)},
               mpf_class(
                   "0.051155351317396062523357597117999647955", mpf_precision)},
              {{mpf_class(
                    "-0.91054097321109458026978682006744727", mpf_precision),
                mpf_class(
                    "-0.91054097321109458026978682006744727", mpf_precision)},
               mpf_class(
                   "0.051155351317396062523357597117999647955", mpf_precision)},
              {{mpf_class(
                    "-0.92632317589052743273036480243322979538", mpf_precision),
                mpf_class(
                    "0.48239719756899604138015974704684765487", mpf_precision)},
               mpf_class(
                   "0.086567078754578754578754578754578754579", mpf_precision)},
              {{mpf_class(
                    "0.48239719756899604138015974704684765487", mpf_precision),
                mpf_class(
                    "-0.92632317589052743273036480243322979538",
                    mpf_precision)},
               mpf_class(
                   "0.086567078754578754578754578754578754579", mpf_precision)},
              {{mpf_class(
                    "-0.55607402167846860864979494461361785949", mpf_precision),
                mpf_class(
                    "0.48239719756899604138015974704684765487", mpf_precision)},
               mpf_class(
                   "0.086567078754578754578754578754578754579", mpf_precision)},
              {{mpf_class(
                    "0.48239719756899604138015974704684765487", mpf_precision),
                mpf_class(
                    "-0.55607402167846860864979494461361785949",
                    mpf_precision)},
               mpf_class(
                   "0.086567078754578754578754578754578754579", mpf_precision)},
              {{mpf_class(
                    "-0.55607402167846860864979494461361785949", mpf_precision),
                mpf_class(
                    "-0.92632317589052743273036480243322979538",
                    mpf_precision)},
               mpf_class(
                   "0.086567078754578754578754578754578754579", mpf_precision)},
              {{mpf_class(
                    "-0.92632317589052743273036480243322979538", mpf_precision),
                mpf_class(
                    "-0.55607402167846860864979494461361785949",
                    mpf_precision)},
               mpf_class(
                   "0.086567078754578754578754578754578754579", mpf_precision)},
          },
          9,
      },
      // Witherden and Vincent, degree 10
      {
          {
              {{mpf_class(
                    "-0.33333333333333333333333333333333333333", mpf_precision),
                mpf_class(
                    "-0.33333333333333333333333333333333333333",
                    mpf_precision)},
               mpf_class(
                   "0.16348665829257193285623736996835522439", mpf_precision)},
              {{mpf_class(
                    "-0.93588925356611297413803082132702052207", mpf_precision),
                mpf_class(
                    "0.87177850713222594827606164265404104414", mpf_precision)},
               mpf_class(
                   "0.026705937626299132551145956798137306994", mpf_precision)},
              {{mpf_class(
                    "0.87177850713222594827606164265404104414", mpf_precision),
                mpf_class(
                    "-0.93588925356611297413803082132702052207",
                    mpf_precision)},
               mpf_class(
                   "0.026705937626299132551145956798137306994", mpf_precision)},
              {{mpf_class(
                    "-0.93588925356611297413803082132702052207", mpf_precision),
                mpf_class(
                    "-0.93588925356611297413803082132702052207",
                    mpf_precision)},
               mpf_class(
                   "0.026705937626299132551145956798137306994", mpf_precision)},
              {{mpf_class(
                    "-0.71567779788687122981567579361808335656", mpf_precision),
                mpf_class(
                    "0.43135559577374245963135158723616671312", mpf_precision)},
               mpf_class(
                   "0.0919159272094894560275758192650956328", mpf_precision)},
              {{mpf_class(
                    "0.43135559577374245963135158723616671312", mpf_precision),
                mpf_class(
                    "-0.71567779788687122981567579361808335656",
                    mpf_precision)},
               mpf_class(
                   "0.0919159272094894560275758192650956328", mpf_precision)},
              {{mpf_class(
                    "-0.71567779788687122981567579361808335656", mpf_precision),
                mpf_class(
                    "-0.71567779788687122981567579361808335656",
                    mpf_precision)},
               mpf_class(
                   "0.0919159272094894560275758192650956328", mpf_precision)},
              {{mpf_class(
                    "-0.35637400942232915754980487802790257253", mpf_precision),
                mpf_class(
                    "0.060108237854688056554191347891388233782",
                    mpf_precision)},
               mpf_class(
                   "0.12780981279284809086579746752530664373", mpf_precision)},
              {{mpf_class(
                    "0.060108237854688056554191347891388233782", mpf_precision),
                mpf_class(
                    "-0.35637400942232915754980487802790257253",
                    mpf_precision)},
               mpf_class(
                   "0.12780981279284809086579746752530664373", mpf_precision)},
              {{mpf_class(
                    "-0.70373422843235889900438646986348566125", mpf_precision),
                mpf_class(
                    "0.060108237854688056554191347891388233782",
                    mpf_precision)},
               mpf_class(
                   "0.12780981279284809086579746752530664373", mpf_precision)},
              {{mpf_class(
                    "0.060108237854688056554191347891388233782", mpf_precision),
                mpf_class(
                    "-0.70373422843235889900438646986348566125",
                    mpf_precision)},
               mpf_class(
                   "0.12780981279284809086579746752530664373", mpf_precision)},
              {{mpf_class(
                    "-0.70373422843235889900438646986348566125", mpf_precision),
                mpf_class(
                    "-0.35637400942232915754980487802790257253",
                    mpf_precision)},
               mpf_class(
                   "0.12780981279284809086579746752530664373", mpf_precision)},
              {{mpf_class(
                    "-0.35637400942232915754980487802790257253", mpf_precision),
                mpf_class(
                    "-0.70373422843235889900438646986348566125",
                    mpf_precision)},
               mpf_class(
                   "0.12780981279284809086579746752530664373", mpf_precision)},
              {{mpf_class(
                    "-0.94076022102254046473232746114791439895", mpf_precision),
                mpf_class(
                    "0.20246665736691849090948578691737561875", mpf_precision)},
               mpf_class(
                   "0.068369296325918857257383168082684580517", mpf_precision)},
              {{mpf_class(
                    "0.20246665736691849090948578691737561875", mpf_precision),
                mpf_class(
                    "-0.94076022102254046473232746114791439895",
                    mpf_precision)},
               mpf_class(
                   "0.068369296325918857257383168082684580517", mpf_precision)},
              {{mpf_class(
                    "-0.2617064363443780261771583257694612198", mpf_precision),
                mpf_class(
                    "0.20246665736691849090948578691737561875", mpf_precision)},
               mpf_class(
                   "0.068369296325918857257383168082684580517", mpf_precision)},
              {{mpf_class(
                    "0.20246665736691849090948578691737561875", mpf_precision),
                mpf_class(
                    "-0.2617064363443780261771583257694612198", mpf_precision)},
               mpf_class(
                   "0.068369296325918857257383168082684580517", mpf_precision)},
              {{mpf_class(
                    "-0.2617064363443780261771583257694612198", mpf_precision),
                mpf_class(
                    "-0.94076022102254046473232746114791439895",
                    mpf_precision)},
               mpf_class(
                   "0.068369296325918857257383168082684580517", mpf_precision)},
              {{mpf_class(
                    "-0.94076022102254046473232746114791439895", mpf_precision),
                mpf_class(
                    "-0.2617064363443780261771583257694612198", mpf_precision)},
               mpf_class(
                   "0.068369296325918857257383168082684580517", mpf_precision)},
              {{mpf_class(
                    "-0.94326466932012312149912848884373958881", mpf_precision),
                mpf_class(
                    "0.61586120184575813015989980576348821814", mpf_precision)},
               mpf_class(
                   "0.050595515414576768778085581365666435125", mpf_precision)},
              {{mpf_class(
                    "0.61586120184575813015989980576348821814", mpf_precision),
                mpf_class(
                    "-0.94326466932012312149912848884373958881",
                    mpf_precision)},
               mpf_class(
                   "0.050595515414576768778085581365666435125", mpf_precision)},
              {{mpf_class(
                    "-0.67259653252563500866077131691974862932", mpf_precision),
                mpf_class(
                    "0.61586120184575813015989980576348821814", mpf_precision)},
               mpf_class(
                   "0.050595515414576768778085581365666435125", mpf_precision)},
              {{mpf_class(
                    "0.61586120184575813015989980576348821814", mpf_precision),
                mpf_class(
                    "-0.67259653252563500866077131691974862932",
                    mpf_precision)},
               mpf_class(
                   "0.050595515414576768778085581365666435125", mpf_precision)},
              {{mpf_class(
                    "-0.67259653252563500866077131691974862932", mpf_precision),
                mpf_class(
                    "-0.94326466932012312149912848884373958881",
                    mpf_precision)},
               mpf_class(
                   "0.050595515414576768778085581365666435125", mpf_precision)},
              {{mpf_class(
                    "-0.94326466932012312149912848884373958881", mpf_precision),
                mpf_class(
                    "-0.67259653252563500866077131691974862932",
                    mpf_precision)},
               mpf_class(
                   "0.050595515414576768778085581365666435125", mpf_precision)},
          },
          10,
      },
      // Witherden and Vincent, degree 11
      {
          {
              {{mpf_class(
                    "-0.33333333333333333333333333333333333333", mpf_precision),
                mpf_class(
                    "-0.33333333333333333333333333333333333333",
                    mpf_precision)},
               mpf_class(
                   "0.17152235946444843427639825073065398895", mpf_precision)},
              {{mpf_class(
                    "-0.94302916477125618104036726638981901865", mpf_precision),
                mpf_class(
                    "0.8860583295425123620807345327796380373", mpf_precision)},
               mpf_class(
                   "0.020863741025789391746056984197324633703", mpf_precision)},
              {{mpf_class(
                    "0.8860583295425123620807345327796380373", mpf_precision),
                mpf_class(
                    "-0.94302916477125618104036726638981901865",
                    mpf_precision)},
               mpf_class(
                   "0.020863741025789391746056984197324633703", mpf_precision)},
              {{mpf_class(
                    "-0.94302916477125618104036726638981901865", mpf_precision),
                mpf_class(
                    "-0.94302916477125618104036726638981901865",
                    mpf_precision)},
               mpf_class(
                   "0.020863741025789391746056984197324633703", mpf_precision)},
              {{mpf_class(
                    "-0.57956008659364348598387546330841477973", mpf_precision),
                mpf_class(
                    "0.15912017318728697196775092661682955946", mpf_precision)},
               mpf_class(
                   "0.14103136822343315668414771834585673963", mpf_precision)},
              {{mpf_class(
                    "0.15912017318728697196775092661682955946", mpf_precision),
                mpf_class(
                    "-0.57956008659364348598387546330841477973",
                    mpf_precision)},
               mpf_class(
                   "0.14103136822343315668414771834585673963", mpf_precision)},
              {{mpf_class(
                    "-0.57956008659364348598387546330841477973", mpf_precision),
                mpf_class(
                    "-0.57956008659364348598387546330841477973",
                    mpf_precision)},
               mpf_class(
                   "0.14103136822343315668414771834585673963", mpf_precision)},
              {{mpf_class(
                    "-0.79472903457550713910176986023011167594", mpf_precision),
                mpf_class(
                    "0.58945806915101427820353972046022335189", mpf_precision)},
               mpf_class(
                   "0.077261518474038644953267609178802298293", mpf_precision)},
              {{mpf_class(
                    "0.58945806915101427820353972046022335189", mpf_precision),
                mpf_class(
                    "-0.79472903457550713910176986023011167594",
                    mpf_precision)},
               mpf_class(
                   "0.077261518474038644953267609178802298293", mpf_precision)},
              {{mpf_class(
                    "-0.79472903457550713910176986023011167594", mpf_precision),
                mpf_class(
                    "-0.79472903457550713910176986023011167594",
                    mpf_precision)},
               mpf_class(
                   "0.077261518474038644953267609178802298293", mpf_precision)},
              {{mpf_class(
                    "-0.0082161980682181738701197619927680147278",
                    mpf_precision),
                mpf_class(
                    "-0.98356760386356365225976047601446397054",
                    mpf_precision)},
               mpf_class(
                   "0.03321254610917073915275167855011212173", mpf_precision)},
              {{mpf_class(
                    "-0.98356760386356365225976047601446397054", mpf_precision),
                mpf_class(
                    "-0.0082161980682181738701197619927680147278",
                    mpf_precision)},
               mpf_class(
                   "0.03321254610917073915275167855011212173", mpf_precision)},
              {{mpf_class(
                    "-0.0082161980682181738701197619927680147278",
                    mpf_precision),
                mpf_class(
                    "-0.0082161980682181738701197619927680147278",
                    mpf_precision)},
               mpf_class(
                   "0.03321254610917073915275167855011212173", mpf_precision)},
              {{mpf_class(
                    "-0.12306814647129561795332827431496109166", mpf_precision),
                mpf_class(
                    "-0.75386370705740876409334345137007781667",
                    mpf_precision)},
               mpf_class(
                   "0.13463230815893660239567441124657557177", mpf_precision)},
              {{mpf_class(
                    "-0.75386370705740876409334345137007781667", mpf_precision),
                mpf_class(
                    "-0.12306814647129561795332827431496109166",
                    mpf_precision)},
               mpf_class(
                   "0.13463230815893660239567441124657557177", mpf_precision)},
              {{mpf_class(
                    "-0.12306814647129561795332827431496109166", mpf_precision),
                mpf_class(
                    "-0.12306814647129561795332827431496109166",
                    mpf_precision)},
               mpf_class(
                   "0.13463230815893660239567441124657557177", mpf_precision)},
              {{mpf_class(
                    "-0.70135042269583522760854842424565295474", mpf_precision),
                mpf_class(
                    "0.68669956732370632439798287279764986108", mpf_precision)},
               mpf_class(
                   "0.020580579145906554986161254967959059438", mpf_precision)},
              {{mpf_class(
                    "0.68669956732370632439798287279764986108", mpf_precision),
                mpf_class(
                    "-0.70135042269583522760854842424565295474",
                    mpf_precision)},
               mpf_class(
                   "0.020580579145906554986161254967959059438", mpf_precision)},
              {{mpf_class(
                    "-0.98534914462787109678943444855199690633", mpf_precision),
                mpf_class(
                    "0.68669956732370632439798287279764986108", mpf_precision)},
               mpf_class(
                   "0.020580579145906554986161254967959059438", mpf_precision)},
              {{mpf_class(
                    "0.68669956732370632439798287279764986108", mpf_precision),
                mpf_class(
                    "-0.98534914462787109678943444855199690633",
                    mpf_precision)},
               mpf_class(
                   "0.020580579145906554986161254967959059438", mpf_precision)},
              {{mpf_class(
                    "-0.98534914462787109678943444855199690633", mpf_precision),
                mpf_class(
                    "-0.70135042269583522760854842424565295474",
                    mpf_precision)},
               mpf_class(
                   "0.020580579145906554986161254967959059438", mpf_precision)},
              {{mpf_class(
                    "-0.70135042269583522760854842424565295474", mpf_precision),
                mpf_class(
                    "-0.98534914462787109678943444855199690633",
                    mpf_precision)},
               mpf_class(
                   "0.020580579145906554986161254967959059438", mpf_precision)},
              {{mpf_class(
                    "-0.90797899966914008822008044741026548976", mpf_precision),
                mpf_class(
                    "0.3288167483937283948070953526650315723", mpf_precision)},
               mpf_class(
                   "0.080664953281001105168489835817596259842", mpf_precision)},
              {{mpf_class(
                    "0.3288167483937283948070953526650315723", mpf_precision),
                mpf_class(
                    "-0.90797899966914008822008044741026548976",
                    mpf_precision)},
               mpf_class(
                   "0.080664953281001105168489835817596259842", mpf_precision)},
              {{mpf_class(
                    "-0.42083774872458830658701490525476608254", mpf_precision),
                mpf_class(
                    "0.3288167483937283948070953526650315723", mpf_precision)},
               mpf_class(
                   "0.080664953281001105168489835817596259842", mpf_precision)},
              {{mpf_class(
                    "0.3288167483937283948070953526650315723", mpf_precision),
                mpf_class(
                    "-0.42083774872458830658701490525476608254",
                    mpf_precision)},
               mpf_class(
                   "0.080664953281001105168489835817596259842", mpf_precision)},
              {{mpf_class(
                    "-0.42083774872458830658701490525476608254", mpf_precision),
                mpf_class(
                    "-0.90797899966914008822008044741026548976",
                    mpf_precision)},
               mpf_class(
                   "0.080664953281001105168489835817596259842", mpf_precision)},
              {{mpf_class(
                    "-0.90797899966914008822008044741026548976", mpf_precision),
                mpf_class(
                    "-0.42083774872458830658701490525476608254",
                    mpf_precision)},
               mpf_class(
                   "0.080664953281001105168489835817596259842", mpf_precision)},
          },
          11,
      },
      // Witherden and Vincent, degree 12
      {
          {
              {{mpf_class(
                    "-0.023592498108916896443983752262370486151",
                    mpf_precision),
                mpf_class(
                    "-0.9528150037821662071120324954752590277", mpf_precision)},
               mpf_class(
                   "0.048533676162904066301435945151216167798", mpf_precision)},
              {{mpf_class(
                    "-0.9528150037821662071120324954752590277", mpf_precision),
                mpf_class(
                    "-0.023592498108916896443983752262370486151",
                    mpf_precision)},
               mpf_class(
                   "0.048533676162904066301435945151216167798", mpf_precision)},
              {{mpf_class(
                    "-0.023592498108916896443983752262370486151",
                    mpf_precision),
                mpf_class(
                    "-0.023592498108916896443983752262370486151",
                    mpf_precision)},
               mpf_class(
                   "0.048533676162904066301435945151216167798", mpf_precision)},
              {{mpf_class(
                    "-0.78148434468129141883250537599138250938", mpf_precision),
                mpf_class(
                    "0.56296868936258283766501075198276501876", mpf_precision)},
               mpf_class(
                   "0.056972104137755089999388947815030892501", mpf_precision)},
              {{mpf_class(
                    "0.56296868936258283766501075198276501876", mpf_precision),
                mpf_class(
                    "-0.78148434468129141883250537599138250938",
                    mpf_precision)},
               mpf_class(
                   "0.056972104137755089999388947815030892501", mpf_precision)},
              {{mpf_class(
                    "-0.78148434468129141883250537599138250938", mpf_precision),
                mpf_class(
                    "-0.78148434468129141883250537599138250938",
                    mpf_precision)},
               mpf_class(
                   "0.056972104137755089999388947815030892501", mpf_precision)},
              {{mpf_class(
                    "-0.45707498597014783024400810395490980293", mpf_precision),
                mpf_class(
                    "-0.08585002805970433951198379209018039414",
                    mpf_precision)},
               mpf_class(
                   "0.12508242639180552093864756289103967826", mpf_precision)},
              {{mpf_class(
                    "-0.08585002805970433951198379209018039414", mpf_precision),
                mpf_class(
                    "-0.45707498597014783024400810395490980293",
                    mpf_precision)},
               mpf_class(
                   "0.12508242639180552093864756289103967826", mpf_precision)},
              {{mpf_class(
                    "-0.45707498597014783024400810395490980293", mpf_precision),
                mpf_class(
                    "-0.45707498597014783024400810395490980293",
                    mpf_precision)},
               mpf_class(
                   "0.12508242639180552093864756289103967826", mpf_precision)},
              {{mpf_class(
                    "-0.9507072731273288104665376055713308436", mpf_precision),
                mpf_class(
                    "0.90141454625465762093307521114266168719", mpf_precision)},
               mpf_class(
                   "0.015863285019947276918629575811719468968", mpf_precision)},
              {{mpf_class(
                    "0.90141454625465762093307521114266168719", mpf_precision),
                mpf_class(
                    "-0.9507072731273288104665376055713308436", mpf_precision)},
               mpf_class(
                   "0.015863285019947276918629575811719468968", mpf_precision)},
              {{mpf_class(
                    "-0.9507072731273288104665376055713308436", mpf_precision),
                mpf_class(
                    "-0.9507072731273288104665376055713308436", mpf_precision)},
               mpf_class(
                   "0.015863285019947276918629575811719468968", mpf_precision)},
              {{mpf_class(
                    "-0.11977670268281377797309259385418361789", mpf_precision),
                mpf_class(
                    "-0.76044659463437244405381481229163276421",
                    mpf_precision)},
               mpf_class(
                   "0.099836669856121884238103444121988601916", mpf_precision)},
              {{mpf_class(
                    "-0.76044659463437244405381481229163276421", mpf_precision),
                mpf_class(
                    "-0.11977670268281377797309259385418361789",
                    mpf_precision)},
               mpf_class(
                   "0.099836669856121884238103444121988601916", mpf_precision)},
              {{mpf_class(
                    "-0.11977670268281377797309259385418361789", mpf_precision),
                mpf_class(
                    "-0.11977670268281377797309259385418361789",
                    mpf_precision)},
               mpf_class(
                   "0.099836669856121884238103444121988601916", mpf_precision)},
              {{mpf_class(
                    "-0.41668864052331807893217237613211876563", mpf_precision),
                mpf_class(
                    "0.3706203278127837999688893722742605014", mpf_precision)},
               mpf_class(
                   "0.043567170077215115865262872678583643728", mpf_precision)},
              {{mpf_class(
                    "0.3706203278127837999688893722742605014", mpf_precision),
                mpf_class(
                    "-0.41668864052331807893217237613211876563",
                    mpf_precision)},
               mpf_class(
                   "0.043567170077215115865262872678583643728", mpf_precision)},
              {{mpf_class(
                    "-0.95393168728946572103671699614214173577", mpf_precision),
                mpf_class(
                    "0.3706203278127837999688893722742605014", mpf_precision)},
               mpf_class(
                   "0.043567170077215115865262872678583643728", mpf_precision)},
              {{mpf_class(
                    "0.3706203278127837999688893722742605014", mpf_precision),
                mpf_class(
                    "-0.95393168728946572103671699614214173577",
                    mpf_precision)},
               mpf_class(
                   "0.043567170077215115865262872678583643728", mpf_precision)},
              {{mpf_class(
                    "-0.95393168728946572103671699614214173577", mpf_precision),
                mpf_class(
                    "-0.41668864052331807893217237613211876563",
                    mpf_precision)},
               mpf_class(
                   "0.043567170077215115865262872678583643728", mpf_precision)},
              {{mpf_class(
                    "-0.41668864052331807893217237613211876563", mpf_precision),
                mpf_class(
                    "-0.95393168728946572103671699614214173577",
                    mpf_precision)},
               mpf_class(
                   "0.043567170077215115865262872678583643728", mpf_precision)},
              {{mpf_class(
                    "-0.7674079606441468267385037317005977222", mpf_precision),
                mpf_class(
                    "0.25649950336711213367579227673445839675", mpf_precision)},
               mpf_class(
                   "0.08645472731882842109826654183371845927", mpf_precision)},
              {{mpf_class(
                    "0.25649950336711213367579227673445839675", mpf_precision),
                mpf_class(
                    "-0.7674079606441468267385037317005977222", mpf_precision)},
               mpf_class(
                   "0.08645472731882842109826654183371845927", mpf_precision)},
              {{mpf_class(
                    "-0.48909154272296530693728854503386067454", mpf_precision),
                mpf_class(
                    "0.25649950336711213367579227673445839675", mpf_precision)},
               mpf_class(
                   "0.08645472731882842109826654183371845927", mpf_precision)},
              {{mpf_class(
                    "0.25649950336711213367579227673445839675", mpf_precision),
                mpf_class(
                    "-0.48909154272296530693728854503386067454",
                    mpf_precision)},
               mpf_class(
                   "0.08645472731882842109826654183371845927", mpf_precision)},
              {{mpf_class(
                    "-0.48909154272296530693728854503386067454", mpf_precision),
                mpf_class(
                    "-0.7674079606441468267385037317005977222", mpf_precision)},
               mpf_class(
                   "0.08645472731882842109826654183371845927", mpf_precision)},
              {{mpf_class(
                    "-0.7674079606441468267385037317005977222", mpf_precision),
                mpf_class(
                    "-0.48909154272296530693728854503386067454",
                    mpf_precision)},
               mpf_class(
                   "0.08645472731882842109826654183371845927", mpf_precision)},
              {{mpf_class(
                    "0.70267558502048008323600722086411689719", mpf_precision),
                mpf_class(
                    "-0.74544056553282126242431625050523532213",
                    mpf_precision)},
               mpf_class(
                   "0.030167355153022877171701180925533825614", mpf_precision)},
              {{mpf_class(
                    "-0.74544056553282126242431625050523532213", mpf_precision),
                mpf_class(
                    "0.70267558502048008323600722086411689719", mpf_precision)},
               mpf_class(
                   "0.030167355153022877171701180925533825614", mpf_precision)},
              {{mpf_class(
                    "-0.95723501948765882081169097035888157506", mpf_precision),
                mpf_class(
                    "-0.74544056553282126242431625050523532213",
                    mpf_precision)},
               mpf_class(
                   "0.030167355153022877171701180925533825614", mpf_precision)},
              {{mpf_class(
                    "-0.74544056553282126242431625050523532213", mpf_precision),
                mpf_class(
                    "-0.95723501948765882081169097035888157506",
                    mpf_precision)},
               mpf_class(
                   "0.030167355153022877171701180925533825614", mpf_precision)},
              {{mpf_class(
                    "-0.95723501948765882081169097035888157506", mpf_precision),
                mpf_class(
                    "0.70267558502048008323600722086411689719", mpf_precision)},
               mpf_class(
                   "0.030167355153022877171701180925533825614", mpf_precision)},
              {{mpf_class(
                    "0.70267558502048008323600722086411689719", mpf_precision),
                mpf_class(
                    "-0.95723501948765882081169097035888157506",
                    mpf_precision)},
               mpf_class(
                   "0.030167355153022877171701180925533825614", mpf_precision)},
          },
          12,
      },
      // Witherden and Vincent, degree 13
      {
          {
              {{mpf_class(
                    "-0.33333333333333333333333333333333333333", mpf_precision),
                mpf_class(
                    "-0.33333333333333333333333333333333333333",
                    mpf_precision)},
               mpf_class(
                   "0.13592007317366328856354884936176975902", mpf_precision)},
              {{mpf_class(
                    "-0.02184610709492130019862056181959122469", mpf_precision),
                mpf_class(
                    "-0.95630778581015739960275887636081755062",
                    mpf_precision)},
               mpf_class(
                   "0.047988803857789461547421598901919307449", mpf_precision)},
              {{mpf_class(
                    "-0.95630778581015739960275887636081755062", mpf_precision),
                mpf_class(
                    "-0.02184610709492130019862056181959122469",
                    mpf_precision)},
               mpf_class(
                   "0.047988803857789461547421598901919307449", mpf_precision)},
              {{mpf_class(
                    "-0.02184610709492130019862056181959122469", mpf_precision),
                mpf_class(
                    "-0.02184610709492130019862056181959122469",
                    mpf_precision)},
               mpf_class(
                   "0.047988803857789461547421598901919307449", mpf_precision)},
              {{mpf_class(
                    "-0.55725542741633419869037489058984184448", mpf_precision),
                mpf_class(
                    "0.11451085483266839738074978117968368896", mpf_precision)},
               mpf_class(
                   "0.11655697023839996280953416702667961903", mpf_precision)},
              {{mpf_class(
                    "0.11451085483266839738074978117968368896", mpf_precision),
                mpf_class(
                    "-0.55725542741633419869037489058984184448",
                    mpf_precision)},
               mpf_class(
                   "0.11655697023839996280953416702667961903", mpf_precision)},
              {{mpf_class(
                    "-0.55725542741633419869037489058984184448", mpf_precision),
                mpf_class(
                    "-0.55725542741633419869037489058984184448",
                    mpf_precision)},
               mpf_class(
                   "0.11655697023839996280953416702667961903", mpf_precision)},
              {{mpf_class(
                    "-0.14611717148039918795837492993725157719", mpf_precision),
                mpf_class(
                    "-0.70776565703920162408325014012549684562",
                    mpf_precision)},
               mpf_class(
                   "0.11120393506090665741451493202092293506", mpf_precision)},
              {{mpf_class(
                    "-0.70776565703920162408325014012549684562", mpf_precision),
                mpf_class(
                    "-0.14611717148039918795837492993725157719",
                    mpf_precision)},
               mpf_class(
                   "0.11120393506090665741451493202092293506", mpf_precision)},
              {{mpf_class(
                    "-0.14611717148039918795837492993725157719", mpf_precision),
                mpf_class(
                    "-0.14611717148039918795837492993725157719",
                    mpf_precision)},
               mpf_class(
                   "0.11120393506090665741451493202092293506", mpf_precision)},
              {{mpf_class(
                    "-0.9569806377823136322614173729318958348", mpf_precision),
                mpf_class(
                    "0.91396127556462726452283474586379166961", mpf_precision)},
               mpf_class(
                   "0.012104674207078343683585600064581648939", mpf_precision)},
              {{mpf_class(
                    "0.91396127556462726452283474586379166961", mpf_precision),
                mpf_class(
                    "-0.9569806377823136322614173729318958348", mpf_precision)},
               mpf_class(
                   "0.012104674207078343683585600064581648939", mpf_precision)},
              {{mpf_class(
                    "-0.9569806377823136322614173729318958348", mpf_precision),
                mpf_class(
                    "-0.9569806377823136322614173729318958348", mpf_precision)},
               mpf_class(
                   "0.012104674207078343683585600064581648939", mpf_precision)},
              {{mpf_class(
                    "-0.82420903393560535081381299499933379777", mpf_precision),
                mpf_class(
                    "0.49701423179990439034603719157741930009", mpf_precision)},
               mpf_class(
                   "0.048358079623187638274891491146121518585", mpf_precision)},
              {{mpf_class(
                    "0.49701423179990439034603719157741930009", mpf_precision),
                mpf_class(
                    "-0.82420903393560535081381299499933379777",
                    mpf_precision)},
               mpf_class(
                   "0.048358079623187638274891491146121518585", mpf_precision)},
              {{mpf_class(
                    "-0.67280519786429903953222419657808550232", mpf_precision),
                mpf_class(
                    "0.49701423179990439034603719157741930009", mpf_precision)},
               mpf_class(
                   "0.048358079623187638274891491146121518585", mpf_precision)},
              {{mpf_class(
                    "0.49701423179990439034603719157741930009", mpf_precision),
                mpf_class(
                    "-0.67280519786429903953222419657808550232",
                    mpf_precision)},
               mpf_class(
                   "0.048358079623187638274891491146121518585", mpf_precision)},
              {{mpf_class(
                    "-0.67280519786429903953222419657808550232", mpf_precision),
                mpf_class(
                    "-0.82420903393560535081381299499933379777",
                    mpf_precision)},
               mpf_class(
                   "0.048358079623187638274891491146121518585", mpf_precision)},
              {{mpf_class(
                    "-0.82420903393560535081381299499933379777", mpf_precision),
                mpf_class(
                    "-0.67280519786429903953222419657808550232",
                    mpf_precision)},
               mpf_class(
                   "0.048358079623187638274891491146121518585", mpf_precision)},
              {{mpf_class(
                    "-0.77815591439307320917426090955665095644", mpf_precision),
                mpf_class(
                    "0.72941554059088555060509190179138636667", mpf_precision)},
               mpf_class(
                   "0.029930802210331334526491714265806876009", mpf_precision)},
              {{mpf_class(
                    "0.72941554059088555060509190179138636667", mpf_precision),
                mpf_class(
                    "-0.77815591439307320917426090955665095644",
                    mpf_precision)},
               mpf_class(
                   "0.029930802210331334526491714265806876009", mpf_precision)},
              {{mpf_class(
                    "-0.95125962619781234143083099223473541023", mpf_precision),
                mpf_class(
                    "0.72941554059088555060509190179138636667", mpf_precision)},
               mpf_class(
                   "0.029930802210331334526491714265806876009", mpf_precision)},
              {{mpf_class(
                    "0.72941554059088555060509190179138636667", mpf_precision),
                mpf_class(
                    "-0.95125962619781234143083099223473541023",
                    mpf_precision)},
               mpf_class(
                   "0.029930802210331334526491714265806876009", mpf_precision)},
              {{mpf_class(
                    "-0.95125962619781234143083099223473541023", mpf_precision),
                mpf_class(
                    "-0.77815591439307320917426090955665095644",
                    mpf_precision)},
               mpf_class(
                   "0.029930802210331334526491714265806876009", mpf_precision)},
              {{mpf_class(
                    "-0.77815591439307320917426090955665095644", mpf_precision),
                mpf_class(
                    "-0.95125962619781234143083099223473541023",
                    mpf_precision)},
               mpf_class(
                   "0.029930802210331334526491714265806876009", mpf_precision)},
              {{mpf_class(
                    "-0.38311647821576445068305629491750938056", mpf_precision),
                mpf_class(
                    "0.24709199110735114163170870637247317166", mpf_precision)},
               mpf_class(
                   "0.069282552281696740931973657021836440891", mpf_precision)},
              {{mpf_class(
                    "0.24709199110735114163170870637247317166", mpf_precision),
                mpf_class(
                    "-0.38311647821576445068305629491750938056",
                    mpf_precision)},
               mpf_class(
                   "0.069282552281696740931973657021836440891", mpf_precision)},
              {{mpf_class(
                    "-0.8639755128915866909486524114549637911", mpf_precision),
                mpf_class(
                    "0.24709199110735114163170870637247317166", mpf_precision)},
               mpf_class(
                   "0.069282552281696740931973657021836440891", mpf_precision)},
              {{mpf_class(
                    "0.24709199110735114163170870637247317166", mpf_precision),
                mpf_class(
                    "-0.8639755128915866909486524114549637911", mpf_precision)},
               mpf_class(
                   "0.069282552281696740931973657021836440891", mpf_precision)},
              {{mpf_class(
                    "-0.8639755128915866909486524114549637911", mpf_precision),
                mpf_class(
                    "-0.38311647821576445068305629491750938056",
                    mpf_precision)},
               mpf_class(
                   "0.069282552281696740931973657021836440891", mpf_precision)},
              {{mpf_class(
                    "-0.38311647821576445068305629491750938056", mpf_precision),
                mpf_class(
                    "-0.8639755128915866909486524114549637911", mpf_precision)},
               mpf_class(
                   "0.069282552281696740931973657021836440891", mpf_precision)},
              {{mpf_class(
                    "-0.98974722179523526288134119331774178805", mpf_precision),
                mpf_class(
                    "0.44471558624837593052124026460956809725", mpf_precision)},
               mpf_class(
                   "0.019181362007086525445190180332221782772", mpf_precision)},
              {{mpf_class(
                    "0.44471558624837593052124026460956809725", mpf_precision),
                mpf_class(
                    "-0.98974722179523526288134119331774178805",
                    mpf_precision)},
               mpf_class(
                   "0.019181362007086525445190180332221782772", mpf_precision)},
              {{mpf_class(
                    "-0.4549683644531406676398990712918263092", mpf_precision),
                mpf_class(
                    "0.44471558624837593052124026460956809725", mpf_precision)},
               mpf_class(
                   "0.019181362007086525445190180332221782772", mpf_precision)},
              {{mpf_class(
                    "0.44471558624837593052124026460956809725", mpf_precision),
                mpf_class(
                    "-0.4549683644531406676398990712918263092", mpf_precision)},
               mpf_class(
                   "0.019181362007086525445190180332221782772", mpf_precision)},
              {{mpf_class(
                    "-0.4549683644531406676398990712918263092", mpf_precision),
                mpf_class(
                    "-0.98974722179523526288134119331774178805",
                    mpf_precision)},
               mpf_class(
                   "0.019181362007086525445190180332221782772", mpf_precision)},
              {{mpf_class(
                    "-0.98974722179523526288134119331774178805", mpf_precision),
                mpf_class(
                    "-0.4549683644531406676398990712918263092", mpf_precision)},
               mpf_class(
                   "0.019181362007086525445190180332221782772", mpf_precision)},
          },
          13,
      },
      // Witherden and Vincent, degree 14
      {
          {
              {{mpf_class(
                    "-0.64558893517491312608677861906988184783", mpf_precision),
                mpf_class(
                    "0.29117787034982625217355723813976369567", mpf_precision)},
               mpf_class(
                   "0.084325177473986035076460874648372259691", mpf_precision)},
              {{mpf_class(
                    "0.29117787034982625217355723813976369567", mpf_precision),
                mpf_class(
                    "-0.64558893517491312608677861906988184783",
                    mpf_precision)},
               mpf_class(
                   "0.084325177473986035076460874648372259691", mpf_precision)},
              {{mpf_class(
                    "-0.64558893517491312608677861906988184783", mpf_precision),
                mpf_class(
                    "-0.64558893517491312608677861906988184783",
                    mpf_precision)},
               mpf_class(
                   "0.084325177473986035076460874648372259691", mpf_precision)},
              {{mpf_class(
                    "-0.16471056131909215498111835562871312178", mpf_precision),
                mpf_class(
                    "-0.67057887736181569003776328874257375644",
                    mpf_precision)},
               mpf_class(
                   "0.065576707088250701282621957477250686472", mpf_precision)},
              {{mpf_class(
                    "-0.67057887736181569003776328874257375644", mpf_precision),
                mpf_class(
                    "-0.16471056131909215498111835562871312178",
                    mpf_precision)},
               mpf_class(
                   "0.065576707088250701282621957477250686472", mpf_precision)},
              {{mpf_class(
                    "-0.16471056131909215498111835562871312178", mpf_precision),
                mpf_class(
                    "-0.16471056131909215498111835562871312178",
                    mpf_precision)},
               mpf_class(
                   "0.065576707088250701282621957477250686472", mpf_precision)},
              {{mpf_class(
                    "-0.87640023381825479746504234312612842323", mpf_precision),
                mpf_class(
                    "0.75280046763650959493008468625225684647", mpf_precision)},
               mpf_class(
                   "0.028867399339553335203419842961306633228", mpf_precision)},
              {{mpf_class(
                    "0.75280046763650959493008468625225684647", mpf_precision),
                mpf_class(
                    "-0.87640023381825479746504234312612842323",
                    mpf_precision)},
               mpf_class(
                   "0.028867399339553335203419842961306633228", mpf_precision)},
              {{mpf_class(
                    "-0.87640023381825479746504234312612842323", mpf_precision),
                mpf_class(
                    "-0.87640023381825479746504234312612842323",
                    mpf_precision)},
               mpf_class(
                   "0.028867399339553335203419842961306633228", mpf_precision)},
              {{mpf_class(
                    "-0.022072179275642722645247959095219528414",
                    mpf_precision),
                mpf_class(
                    "-0.95585564144871455470950408180956094317",
                    mpf_precision)},
               mpf_class(
                   "0.043767162738857781281689891926651943066", mpf_precision)},
              {{mpf_class(
                    "-0.95585564144871455470950408180956094317", mpf_precision),
                mpf_class(
                    "-0.022072179275642722645247959095219528414",
                    mpf_precision)},
               mpf_class(
                   "0.043767162738857781281689891926651943066", mpf_precision)},
              {{mpf_class(
                    "-0.022072179275642722645247959095219528414",
                    mpf_precision),
                mpf_class(
                    "-0.022072179275642722645247959095219528414",
                    mpf_precision)},
               mpf_class(
                   "0.043767162738857781281689891926651943066", mpf_precision)},
              {{mpf_class(
                    "-0.45304494338232268049011143347460288761", mpf_precision),
                mpf_class(
                    "-0.093910113235354639019777133050794224782",
                    mpf_precision)},
               mpf_class(
                   "0.10354820901458317262956982033279280483", mpf_precision)},
              {{mpf_class(
                    "-0.093910113235354639019777133050794224782",
                    mpf_precision),
                mpf_class(
                    "-0.45304494338232268049011143347460288761",
                    mpf_precision)},
               mpf_class(
                   "0.10354820901458317262956982033279280483", mpf_precision)},
              {{mpf_class(
                    "-0.45304494338232268049011143347460288761", mpf_precision),
                mpf_class(
                    "-0.45304494338232268049011143347460288761",
                    mpf_precision)},
               mpf_class(
                   "0.10354820901458317262956982033279280483", mpf_precision)},
              {{mpf_class(
                    "-0.96121807750259790364349980989094097785", mpf_precision),
                mpf_class(
                    "0.9224361550051958072869996197818819557", mpf_precision)},
               mpf_class(
                   "0.009846807204800163363652047018084309531", mpf_precision)},
              {{mpf_class(
                    "0.9224361550051958072869996197818819557", mpf_precision),
                mpf_class(
                    "-0.96121807750259790364349980989094097785",
                    mpf_precision)},
               mpf_class(
                   "0.009846807204800163363652047018084309531", mpf_precision)},
              {{mpf_class(
                    "-0.96121807750259790364349980989094097785", mpf_precision),
                mpf_class(
                    "-0.96121807750259790364349980989094097785",
                    mpf_precision)},
               mpf_class(
                   "0.009846807204800163363652047018084309531", mpf_precision)},
              {{mpf_class(
                    "-0.40325423572748449405833696388077454282", mpf_precision),
                mpf_class(
                    "0.37396033561617567471725430804062611952", mpf_precision)},
               mpf_class(
                   "0.028872616227067680992177383998031606893", mpf_precision)},
              {{mpf_class(
                    "0.37396033561617567471725430804062611952", mpf_precision),
                mpf_class(
                    "-0.40325423572748449405833696388077454282",
                    mpf_precision)},
               mpf_class(
                   "0.028872616227067680992177383998031606893", mpf_precision)},
              {{mpf_class(
                    "-0.97070609988869118065891734415985157669", mpf_precision),
                mpf_class(
                    "0.37396033561617567471725430804062611952", mpf_precision)},
               mpf_class(
                   "0.028872616227067680992177383998031606893", mpf_precision)},
              {{mpf_class(
                    "0.37396033561617567471725430804062611952", mpf_precision),
                mpf_class(
                    "-0.97070609988869118065891734415985157669",
                    mpf_precision)},
               mpf_class(
                   "0.028872616227067680992177383998031606893", mpf_precision)},
              {{mpf_class(
                    "-0.97070609988869118065891734415985157669", mpf_precision),
                mpf_class(
                    "-0.40325423572748449405833696388077454282",
                    mpf_precision)},
               mpf_class(
                   "0.028872616227067680992177383998031606893", mpf_precision)},
              {{mpf_class(
                    "-0.40325423572748449405833696388077454282", mpf_precision),
                mpf_class(
                    "-0.97070609988869118065891734415985157669",
                    mpf_precision)},
               mpf_class(
                   "0.028872616227067680992177383998031606893", mpf_precision)},
              {{mpf_class(
                    "-0.88575048519270412192864575156217057937", mpf_precision),
                mpf_class(
                    "0.54121710954999296517806654833485591265", mpf_precision)},
               mpf_class(
                   "0.049331506425127347925750490367272456636", mpf_precision)},
              {{mpf_class(
                    "0.54121710954999296517806654833485591265", mpf_precision),
                mpf_class(
                    "-0.88575048519270412192864575156217057937",
                    mpf_precision)},
               mpf_class(
                   "0.049331506425127347925750490367272456636", mpf_precision)},
              {{mpf_class(
                    "-0.65546662435728884324942079677268533329", mpf_precision),
                mpf_class(
                    "0.54121710954999296517806654833485591265", mpf_precision)},
               mpf_class(
                   "0.049331506425127347925750490367272456636", mpf_precision)},
              {{mpf_class(
                    "0.54121710954999296517806654833485591265", mpf_precision),
                mpf_class(
                    "-0.65546662435728884324942079677268533329",
                    mpf_precision)},
               mpf_class(
                   "0.049331506425127347925750490367272456636", mpf_precision)},
              {{mpf_class(
                    "-0.65546662435728884324942079677268533329", mpf_precision),
                mpf_class(
                    "-0.88575048519270412192864575156217057937",
                    mpf_precision)},
               mpf_class(
                   "0.049331506425127347925750490367272456636", mpf_precision)},
              {{mpf_class(
                    "-0.88575048519270412192864575156217057937", mpf_precision),
                mpf_class(
                    "-0.65546662435728884324942079677268533329",
                    mpf_precision)},
               mpf_class(
                   "0.049331506425127347925750490367272456636", mpf_precision)},
              {{mpf_class(
                    "-0.32627708040730999651188960582214922188", mpf_precision),
                mpf_class(
                    "0.14044458169336634699539242672470851928", mpf_precision)},
               mpf_class(
                   "0.077143021574121366456978055620821718469", mpf_precision)},
              {{mpf_class(
                    "0.14044458169336634699539242672470851928", mpf_precision),
                mpf_class(
                    "-0.32627708040730999651188960582214922188",
                    mpf_precision)},
               mpf_class(
                   "0.077143021574121366456978055620821718469", mpf_precision)},
              {{mpf_class(
                    "-0.8141675012860563504835028209025592974", mpf_precision),
                mpf_class(
                    "0.14044458169336634699539242672470851928", mpf_precision)},
               mpf_class(
                   "0.077143021574121366456978055620821718469", mpf_precision)},
              {{mpf_class(
                    "0.14044458169336634699539242672470851928", mpf_precision),
                mpf_class(
                    "-0.8141675012860563504835028209025592974", mpf_precision)},
               mpf_class(
                   "0.077143021574121366456978055620821718469", mpf_precision)},
              {{mpf_class(
                    "-0.8141675012860563504835028209025592974", mpf_precision),
                mpf_class(
                    "-0.32627708040730999651188960582214922188",
                    mpf_precision)},
               mpf_class(
                   "0.077143021574121366456978055620821718469", mpf_precision)},
              {{mpf_class(
                    "-0.32627708040730999651188960582214922188", mpf_precision),
                mpf_class(
                    "-0.8141675012860563504835028209025592974", mpf_precision)},
               mpf_class(
                   "0.077143021574121366456978055620821718469", mpf_precision)},
              {{mpf_class(
                    "-0.99746333813425594982550719780901461465", mpf_precision),
                mpf_class(
                    "0.75951434274034225902914327394920365201", mpf_precision)},
               mpf_class(
                   "0.010020457677001343539720186164978232925", mpf_precision)},
              {{mpf_class(
                    "0.75951434274034225902914327394920365201", mpf_precision),
                mpf_class(
                    "-0.99746333813425594982550719780901461465",
                    mpf_precision)},
               mpf_class(
                   "0.010020457677001343539720186164978232925", mpf_precision)},
              {{mpf_class(
                    "-0.76205100460608630920363607614018903735", mpf_precision),
                mpf_class(
                    "0.75951434274034225902914327394920365201", mpf_precision)},
               mpf_class(
                   "0.010020457677001343539720186164978232925", mpf_precision)},
              {{mpf_class(
                    "0.75951434274034225902914327394920365201", mpf_precision),
                mpf_class(
                    "-0.76205100460608630920363607614018903735",
                    mpf_precision)},
               mpf_class(
                   "0.010020457677001343539720186164978232925", mpf_precision)},
              {{mpf_class(
                    "-0.76205100460608630920363607614018903735", mpf_precision),
                mpf_class(
                    "-0.99746333813425594982550719780901461465",
                    mpf_precision)},
               mpf_class(
                   "0.010020457677001343539720186164978232925", mpf_precision)},
              {{mpf_class(
                    "-0.99746333813425594982550719780901461465", mpf_precision),
                mpf_class(
                    "-0.76205100460608630920363607614018903735",
                    mpf_precision)},
               mpf_class(
                   "0.010020457677001343539720186164978232925", mpf_precision)},
          },
          14,
      },
      // Witherden and Vincent, degree 15
      {
          {
              {{mpf_class(
                    "-0.33333333333333333333333333333333333333", mpf_precision),
                mpf_class(
                    "-0.33333333333333333333333333333333333333",
                    mpf_precision)},
               mpf_class(
                   "0.08867077476436815077519868131406480795", mpf_precision)},
              {{mpf_class(
                    "-0.18927557173204904426648777856049828207", mpf_precision),
                mpf_class(
                    "-0.62144885653590191146702444287900343586",
                    mpf_precision)},
               mpf_class(
                   "0.085427563142921134082725838745668360696", mpf_precision)},
              {{mpf_class(
                    "-0.62144885653590191146702444287900343586", mpf_precision),
                mpf_class(
                    "-0.18927557173204904426648777856049828207",
                    mpf_precision)},
               mpf_class(
                   "0.085427563142921134082725838745668360696", mpf_precision)},
              {{mpf_class(
                    "-0.18927557173204904426648777856049828207", mpf_precision),
                mpf_class(
                    "-0.18927557173204904426648777856049828207",
                    mpf_precision)},
               mpf_class(
                   "0.085427563142921134082725838745668360696", mpf_precision)},
              {{mpf_class(
                    "-0.85965289420002796503128049571314279073", mpf_precision),
                mpf_class(
                    "0.71930578840005593006256099142628558146", mpf_precision)},
               mpf_class(
                   "0.03288947512525032753736001737701825892", mpf_precision)},
              {{mpf_class(
                    "0.71930578840005593006256099142628558146", mpf_precision),
                mpf_class(
                    "-0.85965289420002796503128049571314279073",
                    mpf_precision)},
               mpf_class(
                   "0.03288947512525032753736001737701825892", mpf_precision)},
              {{mpf_class(
                    "-0.85965289420002796503128049571314279073", mpf_precision),
                mpf_class(
                    "-0.85965289420002796503128049571314279073",
                    mpf_precision)},
               mpf_class(
                   "0.03288947512525032753736001737701825892", mpf_precision)},
              {{mpf_class(
                    "-0.051658637123960416042618609451788188253",
                    mpf_precision),
                mpf_class(
                    "-0.89668272575207916791476278109642362349",
                    mpf_precision)},
               mpf_class(
                   "0.034792296001526829115453101768509506658", mpf_precision)},
              {{mpf_class(
                    "-0.89668272575207916791476278109642362349", mpf_precision),
                mpf_class(
                    "-0.051658637123960416042618609451788188253",
                    mpf_precision)},
               mpf_class(
                   "0.034792296001526829115453101768509506658", mpf_precision)},
              {{mpf_class(
                    "-0.051658637123960416042618609451788188253",
                    mpf_precision),
                mpf_class(
                    "-0.051658637123960416042618609451788188253",
                    mpf_precision)},
               mpf_class(
                   "0.034792296001526829115453101768509506658", mpf_precision)},
              {{mpf_class(
                    "-0.54724257315930080341854883783076139455", mpf_precision),
                mpf_class(
                    "0.094485146318601606837097675661522789095",
                    mpf_precision)},
               mpf_class(
                   "0.093566723457419264712537789561548478374", mpf_precision)},
              {{mpf_class(
                    "0.094485146318601606837097675661522789095", mpf_precision),
                mpf_class(
                    "-0.54724257315930080341854883783076139455",
                    mpf_precision)},
               mpf_class(
                   "0.093566723457419264712537789561548478374", mpf_precision)},
              {{mpf_class(
                    "-0.54724257315930080341854883783076139455", mpf_precision),
                mpf_class(
                    "-0.54724257315930080341854883783076139455",
                    mpf_precision)},
               mpf_class(
                   "0.093566723457419264712537789561548478374", mpf_precision)},
              {{mpf_class(
                    "-0.010006086461747631524400704632178282105",
                    mpf_precision),
                mpf_class(
                    "-0.97998782707650473695119859073564343579",
                    mpf_precision)},
               mpf_class(
                   "0.019147692364920172413138507253187117414", mpf_precision)},
              {{mpf_class(
                    "-0.97998782707650473695119859073564343579", mpf_precision),
                mpf_class(
                    "-0.010006086461747631524400704632178282105",
                    mpf_precision)},
               mpf_class(
                   "0.019147692364920172413138507253187117414", mpf_precision)},
              {{mpf_class(
                    "-0.010006086461747631524400704632178282105",
                    mpf_precision),
                mpf_class(
                    "-0.010006086461747631524400704632178282105",
                    mpf_precision)},
               mpf_class(
                   "0.019147692364920172413138507253187117414", mpf_precision)},
              {{mpf_class(
                    "-0.96837654749802270888209653243226493969", mpf_precision),
                mpf_class(
                    "0.93675309499604541776419306486452987938", mpf_precision)},
               mpf_class(
                   "0.0059215492758107511385526052767298787739",
                   mpf_precision)},
              {{mpf_class(
                    "0.93675309499604541776419306486452987938", mpf_precision),
                mpf_class(
                    "-0.96837654749802270888209653243226493969",
                    mpf_precision)},
               mpf_class(
                   "0.0059215492758107511385526052767298787739",
                   mpf_precision)},
              {{mpf_class(
                    "-0.96837654749802270888209653243226493969", mpf_precision),
                mpf_class(
                    "-0.96837654749802270888209653243226493969",
                    mpf_precision)},
               mpf_class(
                   "0.0059215492758107511385526052767298787739",
                   mpf_precision)},
              {{mpf_class(
                    "-0.9632477752286378160779112088372081634", mpf_precision),
                mpf_class(
                    "0.33395128960373617989264707840742420014", mpf_precision)},
               mpf_class(
                   "0.031205145661151929503549831657000846318", mpf_precision)},
              {{mpf_class(
                    "0.33395128960373617989264707840742420014", mpf_precision),
                mpf_class(
                    "-0.9632477752286378160779112088372081634", mpf_precision)},
               mpf_class(
                   "0.031205145661151929503549831657000846318", mpf_precision)},
              {{mpf_class(
                    "-0.37070351437509836381473586957021603674", mpf_precision),
                mpf_class(
                    "0.33395128960373617989264707840742420014", mpf_precision)},
               mpf_class(
                   "0.031205145661151929503549831657000846318", mpf_precision)},
              {{mpf_class(
                    "0.33395128960373617989264707840742420014", mpf_precision),
                mpf_class(
                    "-0.37070351437509836381473586957021603674",
                    mpf_precision)},
               mpf_class(
                   "0.031205145661151929503549831657000846318", mpf_precision)},
              {{mpf_class(
                    "-0.37070351437509836381473586957021603674", mpf_precision),
                mpf_class(
                    "-0.9632477752286378160779112088372081634", mpf_precision)},
               mpf_class(
                   "0.031205145661151929503549831657000846318", mpf_precision)},
              {{mpf_class(
                    "-0.9632477752286378160779112088372081634", mpf_precision),
                mpf_class(
                    "-0.37070351437509836381473586957021603674",
                    mpf_precision)},
               mpf_class(
                   "0.031205145661151929503549831657000846318", mpf_precision)},
              {{mpf_class(
                    "-0.98172152592538320992689636501802696381", mpf_precision),
                mpf_class(
                    "0.83982431545247212980572119059358474792", mpf_precision)},
               mpf_class(
                   "0.0080597067440361992367286698217130156564",
                   mpf_precision)},
              {{mpf_class(
                    "0.83982431545247212980572119059358474792", mpf_precision),
                mpf_class(
                    "-0.98172152592538320992689636501802696381",
                    mpf_precision)},
               mpf_class(
                   "0.0080597067440361992367286698217130156564",
                   mpf_precision)},
              {{mpf_class(
                    "-0.85810278952708891987882482557555778411", mpf_precision),
                mpf_class(
                    "0.83982431545247212980572119059358474792", mpf_precision)},
               mpf_class(
                   "0.0080597067440361992367286698217130156564",
                   mpf_precision)},
              {{mpf_class(
                    "0.83982431545247212980572119059358474792", mpf_precision),
                mpf_class(
                    "-0.85810278952708891987882482557555778411",
                    mpf_precision)},
               mpf_class(
                   "0.0080597067440361992367286698217130156564",
                   mpf_precision)},
              {{mpf_class(
                    "-0.85810278952708891987882482557555778411", mpf_precision),
                mpf_class(
                    "-0.98172152592538320992689636501802696381",
                    mpf_precision)},
               mpf_class(
                   "0.0080597067440361992367286698217130156564",
                   mpf_precision)},
              {{mpf_class(
                    "-0.98172152592538320992689636501802696381", mpf_precision),
                mpf_class(
                    "-0.85810278952708891987882482557555778411",
                    mpf_precision)},
               mpf_class(
                   "0.0080597067440361992367286698217130156564",
                   mpf_precision)},
              {{mpf_class(
                    "-0.6189288210472121331386195006280717197", mpf_precision),
                mpf_class(
                    "0.43044471386290140376795873756746088333", mpf_precision)},
               mpf_class(
                   "0.057441173850402680461331283343301712008", mpf_precision)},
              {{mpf_class(
                    "0.43044471386290140376795873756746088333", mpf_precision),
                mpf_class(
                    "-0.6189288210472121331386195006280717197", mpf_precision)},
               mpf_class(
                   "0.057441173850402680461331283343301712008", mpf_precision)},
              {{mpf_class(
                    "-0.81151589281568927062933923693938916363", mpf_precision),
                mpf_class(
                    "0.43044471386290140376795873756746088333", mpf_precision)},
               mpf_class(
                   "0.057441173850402680461331283343301712008", mpf_precision)},
              {{mpf_class(
                    "0.43044471386290140376795873756746088333", mpf_precision),
                mpf_class(
                    "-0.81151589281568927062933923693938916363",
                    mpf_precision)},
               mpf_class(
                   "0.057441173850402680461331283343301712008", mpf_precision)},
              {{mpf_class(
                    "-0.81151589281568927062933923693938916363", mpf_precision),
                mpf_class(
                    "-0.6189288210472121331386195006280717197", mpf_precision)},
               mpf_class(
                   "0.057441173850402680461331283343301712008", mpf_precision)},
              {{mpf_class(
                    "-0.6189288210472121331386195006280717197", mpf_precision),
                mpf_class(
                    "-0.81151589281568927062933923693938916363",
                    mpf_precision)},
               mpf_class(
                   "0.057441173850402680461331283343301712008", mpf_precision)},
              {{mpf_class(
                    "-0.66386270955517128907044482283274107879", mpf_precision),
                mpf_class(
                    "0.62658528209883853982451662602671593723", mpf_precision)},
               mpf_class(
                   "0.023345242363151690679154011088673171842", mpf_precision)},
              {{mpf_class(
                    "0.62658528209883853982451662602671593723", mpf_precision),
                mpf_class(
                    "-0.66386270955517128907044482283274107879",
                    mpf_precision)},
               mpf_class(
                   "0.023345242363151690679154011088673171842", mpf_precision)},
              {{mpf_class(
                    "-0.96272257254366725075407180319397485844", mpf_precision),
                mpf_class(
                    "0.62658528209883853982451662602671593723", mpf_precision)},
               mpf_class(
                   "0.023345242363151690679154011088673171842", mpf_precision)},
              {{mpf_class(
                    "0.62658528209883853982451662602671593723", mpf_precision),
                mpf_class(
                    "-0.96272257254366725075407180319397485844",
                    mpf_precision)},
               mpf_class(
                   "0.023345242363151690679154011088673171842", mpf_precision)},
              {{mpf_class(
                    "-0.96272257254366725075407180319397485844", mpf_precision),
                mpf_class(
                    "-0.66386270955517128907044482283274107879",
                    mpf_precision)},
               mpf_class(
                   "0.023345242363151690679154011088673171842", mpf_precision)},
              {{mpf_class(
                    "-0.66386270955517128907044482283274107879", mpf_precision),
                mpf_class(
                    "-0.96272257254366725075407180319397485844",
                    mpf_precision)},
               mpf_class(
                   "0.023345242363151690679154011088673171842", mpf_precision)},
              {{mpf_class(
                    "-0.32209877704944562157081399065909603587", mpf_precision),
                mpf_class(
                    "0.13050532975422842890370386873351257506", mpf_precision)},
               mpf_class(
                   "0.062630952569938568823485827212302985766", mpf_precision)},
              {{mpf_class(
                    "0.13050532975422842890370386873351257506", mpf_precision),
                mpf_class(
                    "-0.32209877704944562157081399065909603587",
                    mpf_precision)},
               mpf_class(
                   "0.062630952569938568823485827212302985766", mpf_precision)},
              {{mpf_class(
                    "-0.80840655270478280733288987807441653919", mpf_precision),
                mpf_class(
                    "0.13050532975422842890370386873351257506", mpf_precision)},
               mpf_class(
                   "0.062630952569938568823485827212302985766", mpf_precision)},
              {{mpf_class(
                    "0.13050532975422842890370386873351257506", mpf_precision),
                mpf_class(
                    "-0.80840655270478280733288987807441653919",
                    mpf_precision)},
               mpf_class(
                   "0.062630952569938568823485827212302985766", mpf_precision)},
              {{mpf_class(
                    "-0.80840655270478280733288987807441653919", mpf_precision),
                mpf_class(
                    "-0.32209877704944562157081399065909603587",
                    mpf_precision)},
               mpf_class(
                   "0.062630952569938568823485827212302985766", mpf_precision)},
              {{mpf_class(
                    "-0.32209877704944562157081399065909603587", mpf_precision),
                mpf_class(
                    "-0.80840655270478280733288987807441653919",
                    mpf_precision)},
               mpf_class(
                   "0.062630952569938568823485827212302985766", mpf_precision)},
          },
          15,
      },
      // Witherden and Vincent, degree 16
      {
          {
              {{mpf_class(
                    "-0.33333333333333333333333333333333333333", mpf_precision),
                mpf_class(
                    "-0.33333333333333333333333333333333333333",
                    mpf_precision)},
               mpf_class(
                   "0.090529132147637585798682804751497905871", mpf_precision)},
              {{mpf_class(
                    "-0.508019859065716531056564440465839641", mpf_precision),
                mpf_class(
                    "0.016039718131433062113128880931679281991",
                    mpf_precision)},
               mpf_class(
                   "0.082185846287397899082859837743846349856", mpf_precision)},
              {{mpf_class(
                    "0.016039718131433062113128880931679281991", mpf_precision),
                mpf_class(
                    "-0.508019859065716531056564440465839641", mpf_precision)},
               mpf_class(
                   "0.082185846287397899082859837743846349856", mpf_precision)},
              {{mpf_class(
                    "-0.508019859065716531056564440465839641", mpf_precision),
                mpf_class(
                    "-0.508019859065716531056564440465839641", mpf_precision)},
               mpf_class(
                   "0.082185846287397899082859837743846349856", mpf_precision)},
              {{mpf_class(
                    "-0.1688302062291589735580386476319745286", mpf_precision),
                mpf_class(
                    "-0.6623395875416820528839227047360509428", mpf_precision)},
               mpf_class(
                   "0.081423666624850718504727604609892231433", mpf_precision)},
              {{mpf_class(
                    "-0.6623395875416820528839227047360509428", mpf_precision),
                mpf_class(
                    "-0.1688302062291589735580386476319745286", mpf_precision)},
               mpf_class(
                   "0.081423666624850718504727604609892231433", mpf_precision)},
              {{mpf_class(
                    "-0.1688302062291589735580386476319745286", mpf_precision),
                mpf_class(
                    "-0.1688302062291589735580386476319745286", mpf_precision)},
               mpf_class(
                   "0.081423666624850718504727604609892231433", mpf_precision)},
              {{mpf_class(
                    "-0.82928886682659935648935022895726939779", mpf_precision),
                mpf_class(
                    "0.65857773365319871297870045791453879558", mpf_precision)},
               mpf_class(
                   "0.029563269380448807960364375206438726749", mpf_precision)},
              {{mpf_class(
                    "0.65857773365319871297870045791453879558", mpf_precision),
                mpf_class(
                    "-0.82928886682659935648935022895726939779",
                    mpf_precision)},
               mpf_class(
                   "0.029563269380448807960364375206438726749", mpf_precision)},
              {{mpf_class(
                    "-0.82928886682659935648935022895726939779", mpf_precision),
                mpf_class(
                    "-0.82928886682659935648935022895726939779",
                    mpf_precision)},
               mpf_class(
                   "0.029563269380448807960364375206438726749", mpf_precision)},
              {{mpf_class(
                    "-0.67616271161745754624623346597531512883", mpf_precision),
                mpf_class(
                    "0.35232542323491509249246693195063025766", mpf_precision)},
               mpf_class(
                   "0.058836819397976195721222704445565411515", mpf_precision)},
              {{mpf_class(
                    "0.35232542323491509249246693195063025766", mpf_precision),
                mpf_class(
                    "-0.67616271161745754624623346597531512883",
                    mpf_precision)},
               mpf_class(
                   "0.058836819397976195721222704445565411515", mpf_precision)},
              {{mpf_class(
                    "-0.67616271161745754624623346597531512883", mpf_precision),
                mpf_class(
                    "-0.67616271161745754624623346597531512883",
                    mpf_precision)},
               mpf_class(
                   "0.058836819397976195721222704445565411515", mpf_precision)},
              {{mpf_class(
                    "-5.3815663675432935238750288859902834282e-109",
                    mpf_precision),
                -1},
               mpf_class(
                   "0.0088370926243011378507684635783092181714",
                   mpf_precision)},
              {{-1, mpf_class(
                        "-5.3815663675432935238750288859902834282e-109",
                        mpf_precision)},
               mpf_class(
                   "0.0088370926243011378507684635783092181714",
                   mpf_precision)},
              {{mpf_class(
                    "-5.3815663675432935238750288859902834282e-109",
                    mpf_precision),
                mpf_class(
                    "-5.3815663675432935238750288859902834282e-109",
                    mpf_precision)},
               mpf_class(
                   "0.0088370926243011378507684635783092181714",
                   mpf_precision)},
              {{mpf_class(
                    "-0.049438544908115791823484418930976089946",
                    mpf_precision),
                mpf_class(
                    "-0.90112291018376841635303116213804782011",
                    mpf_precision)},
               mpf_class(
                   "0.051948666596554316640604583694066880977", mpf_precision)},
              {{mpf_class(
                    "-0.90112291018376841635303116213804782011", mpf_precision),
                mpf_class(
                    "-0.049438544908115791823484418930976089946",
                    mpf_precision)},
               mpf_class(
                   "0.051948666596554316640604583694066880977", mpf_precision)},
              {{mpf_class(
                    "-0.049438544908115791823484418930976089946",
                    mpf_precision),
                mpf_class(
                    "-0.049438544908115791823484418930976089946",
                    mpf_precision)},
               mpf_class(
                   "0.051948666596554316640604583694066880977", mpf_precision)},
              {{mpf_class(
                    "-0.89048965017059377421655257720683258971", mpf_precision),
                mpf_class(
                    "0.50834012288953561570997807325829055003", mpf_precision)},
               mpf_class(
                   "0.037876544928831397939092427613418818028", mpf_precision)},
              {{mpf_class(
                    "0.50834012288953561570997807325829055003", mpf_precision),
                mpf_class(
                    "-0.89048965017059377421655257720683258971",
                    mpf_precision)},
               mpf_class(
                   "0.037876544928831397939092427613418818028", mpf_precision)},
              {{mpf_class(
                    "-0.61785047271894184149342549605145796032", mpf_precision),
                mpf_class(
                    "0.50834012288953561570997807325829055003", mpf_precision)},
               mpf_class(
                   "0.037876544928831397939092427613418818028", mpf_precision)},
              {{mpf_class(
                    "0.50834012288953561570997807325829055003", mpf_precision),
                mpf_class(
                    "-0.61785047271894184149342549605145796032",
                    mpf_precision)},
               mpf_class(
                   "0.037876544928831397939092427613418818028", mpf_precision)},
              {{mpf_class(
                    "-0.61785047271894184149342549605145796032", mpf_precision),
                mpf_class(
                    "-0.89048965017059377421655257720683258971",
                    mpf_precision)},
               mpf_class(
                   "0.037876544928831397939092427613418818028", mpf_precision)},
              {{mpf_class(
                    "-0.89048965017059377421655257720683258971", mpf_precision),
                mpf_class(
                    "-0.61785047271894184149342549605145796032",
                    mpf_precision)},
               mpf_class(
                   "0.037876544928831397939092427613418818028", mpf_precision)},
              {{mpf_class(
                    "-0.95359314446237258192502291745679921363", mpf_precision),
                mpf_class(
                    "0.93648873606191735836919518841625197884", mpf_precision)},
               mpf_class(
                   "0.0033089334296700963847916278962044308229",
                   mpf_precision)},
              {{mpf_class(
                    "0.93648873606191735836919518841625197884", mpf_precision),
                mpf_class(
                    "-0.95359314446237258192502291745679921363",
                    mpf_precision)},
               mpf_class(
                   "0.0033089334296700963847916278962044308229",
                   mpf_precision)},
              {{mpf_class(
                    "-0.98289559159954477644417227095945276521", mpf_precision),
                mpf_class(
                    "0.93648873606191735836919518841625197884", mpf_precision)},
               mpf_class(
                   "0.0033089334296700963847916278962044308229",
                   mpf_precision)},
              {{mpf_class(
                    "0.93648873606191735836919518841625197884", mpf_precision),
                mpf_class(
                    "-0.98289559159954477644417227095945276521",
                    mpf_precision)},
               mpf_class(
                   "0.0033089334296700963847916278962044308229",
                   mpf_precision)},
              {{mpf_class(
                    "-0.98289559159954477644417227095945276521", mpf_precision),
                mpf_class(
                    "-0.95359314446237258192502291745679921363",
                    mpf_precision)},
               mpf_class(
                   "0.0033089334296700963847916278962044308229",
                   mpf_precision)},
              {{mpf_class(
                    "-0.95359314446237258192502291745679921363", mpf_precision),
                mpf_class(
                    "-0.98289559159954477644417227095945276521",
                    mpf_precision)},
               mpf_class(
                   "0.0033089334296700963847916278962044308229",
                   mpf_precision)},
              {{mpf_class(
                    "-0.96213644343918817003656945894522367429", mpf_precision),
                mpf_class(
                    "0.29860739649089281625925299156381596948", mpf_precision)},
               mpf_class(
                   "0.030017203568571612165136964521714949941", mpf_precision)},
              {{mpf_class(
                    "0.29860739649089281625925299156381596948", mpf_precision),
                mpf_class(
                    "-0.96213644343918817003656945894522367429",
                    mpf_precision)},
               mpf_class(
                   "0.030017203568571612165136964521714949941", mpf_precision)},
              {{mpf_class(
                    "-0.3364709530517046462226835326185922952", mpf_precision),
                mpf_class(
                    "0.29860739649089281625925299156381596948", mpf_precision)},
               mpf_class(
                   "0.030017203568571612165136964521714949941", mpf_precision)},
              {{mpf_class(
                    "0.29860739649089281625925299156381596948", mpf_precision),
                mpf_class(
                    "-0.3364709530517046462226835326185922952", mpf_precision)},
               mpf_class(
                   "0.030017203568571612165136964521714949941", mpf_precision)},
              {{mpf_class(
                    "-0.3364709530517046462226835326185922952", mpf_precision),
                mpf_class(
                    "-0.96213644343918817003656945894522367429",
                    mpf_precision)},
               mpf_class(
                   "0.030017203568571612165136964521714949941", mpf_precision)},
              {{mpf_class(
                    "-0.96213644343918817003656945894522367429", mpf_precision),
                mpf_class(
                    "-0.3364709530517046462226835326185922952", mpf_precision)},
               mpf_class(
                   "0.030017203568571612165136964521714949941", mpf_precision)},
              {{mpf_class(
                    "-0.96193974051260510241812957568503652064", mpf_precision),
                mpf_class(
                    "0.80054740654085925227401383438774365525", mpf_precision)},
               mpf_class(
                   "0.015895187866784997621199196218108093516", mpf_precision)},
              {{mpf_class(
                    "0.80054740654085925227401383438774365525", mpf_precision),
                mpf_class(
                    "-0.96193974051260510241812957568503652064",
                    mpf_precision)},
               mpf_class(
                   "0.015895187866784997621199196218108093516", mpf_precision)},
              {{mpf_class(
                    "-0.83860766602825414985588425870270713461", mpf_precision),
                mpf_class(
                    "0.80054740654085925227401383438774365525", mpf_precision)},
               mpf_class(
                   "0.015895187866784997621199196218108093516", mpf_precision)},
              {{mpf_class(
                    "0.80054740654085925227401383438774365525", mpf_precision),
                mpf_class(
                    "-0.83860766602825414985588425870270713461",
                    mpf_precision)},
               mpf_class(
                   "0.015895187866784997621199196218108093516", mpf_precision)},
              {{mpf_class(
                    "-0.83860766602825414985588425870270713461", mpf_precision),
                mpf_class(
                    "-0.96193974051260510241812957568503652064",
                    mpf_precision)},
               mpf_class(
                   "0.015895187866784997621199196218108093516", mpf_precision)},
              {{mpf_class(
                    "-0.96193974051260510241812957568503652064", mpf_precision),
                mpf_class(
                    "-0.83860766602825414985588425870270713461",
                    mpf_precision)},
               mpf_class(
                   "0.015895187866784997621199196218108093516", mpf_precision)},
              {{mpf_class(
                    "-0.79478761952120380739655029677085645407", mpf_precision),
                mpf_class(
                    "0.17829768112849583758057340125685564327", mpf_precision)},
               mpf_class(
                   "0.063967220158740137569628123287866229484", mpf_precision)},
              {{mpf_class(
                    "0.17829768112849583758057340125685564327", mpf_precision),
                mpf_class(
                    "-0.79478761952120380739655029677085645407",
                    mpf_precision)},
               mpf_class(
                   "0.063967220158740137569628123287866229484", mpf_precision)},
              {{mpf_class(
                    "-0.3835100616072920301840231044859991892", mpf_precision),
                mpf_class(
                    "0.17829768112849583758057340125685564327", mpf_precision)},
               mpf_class(
                   "0.063967220158740137569628123287866229484", mpf_precision)},
              {{mpf_class(
                    "0.17829768112849583758057340125685564327", mpf_precision),
                mpf_class(
                    "-0.3835100616072920301840231044859991892", mpf_precision)},
               mpf_class(
                   "0.063967220158740137569628123287866229484", mpf_precision)},
              {{mpf_class(
                    "-0.3835100616072920301840231044859991892", mpf_precision),
                mpf_class(
                    "-0.79478761952120380739655029677085645407",
                    mpf_precision)},
               mpf_class(
                   "0.063967220158740137569628123287866229484", mpf_precision)},
              {{mpf_class(
                    "-0.79478761952120380739655029677085645407", mpf_precision),
                mpf_class(
                    "-0.3835100616072920301840231044859991892", mpf_precision)},
               mpf_class(
                   "0.063967220158740137569628123287866229484", mpf_precision)},
              {{mpf_class(
                    "-0.988127299966355460185036064778683968", mpf_precision),
                mpf_class(
                    "0.61324373499879128490286065261412937757", mpf_precision)},
               mpf_class(
                   "0.010782374233697622806764075031711751212", mpf_precision)},
              {{mpf_class(
                    "0.61324373499879128490286065261412937757", mpf_precision),
                mpf_class(
                    "-0.988127299966355460185036064778683968", mpf_precision)},
               mpf_class(
                   "0.010782374233697622806764075031711751212", mpf_precision)},
              {{mpf_class(
                    "-0.62511643503243582471782458783544540958", mpf_precision),
                mpf_class(
                    "0.61324373499879128490286065261412937757", mpf_precision)},
               mpf_class(
                   "0.010782374233697622806764075031711751212", mpf_precision)},
              {{mpf_class(
                    "0.61324373499879128490286065261412937757", mpf_precision),
                mpf_class(
                    "-0.62511643503243582471782458783544540958",
                    mpf_precision)},
               mpf_class(
                   "0.010782374233697622806764075031711751212", mpf_precision)},
              {{mpf_class(
                    "-0.62511643503243582471782458783544540958", mpf_precision),
                mpf_class(
                    "-0.988127299966355460185036064778683968", mpf_precision)},
               mpf_class(
                   "0.010782374233697622806764075031711751212", mpf_precision)},
              {{mpf_class(
                    "-0.988127299966355460185036064778683968", mpf_precision),
                mpf_class(
                    "-0.62511643503243582471782458783544540958",
                    mpf_precision)},
               mpf_class(
                   "0.010782374233697622806764075031711751212", mpf_precision)},
          },
          16,
      },
      // Witherden and Vincent, degree 17
      {
          {
              {{mpf_class(
                    "-0.16579311127680159678975416725600076679", mpf_precision),
                mpf_class(
                    "-0.66841377744639680642049166548799846641",
                    mpf_precision)},
               mpf_class(
                   "0.054621853056204215047557695108059484685", mpf_precision)},
              {{mpf_class(
                    "-0.66841377744639680642049166548799846641", mpf_precision),
                mpf_class(
                    "-0.16579311127680159678975416725600076679",
                    mpf_precision)},
               mpf_class(
                   "0.054621853056204215047557695108059484685", mpf_precision)},
              {{mpf_class(
                    "-0.16579311127680159678975416725600076679", mpf_precision),
                mpf_class(
                    "-0.16579311127680159678975416725600076679",
                    mpf_precision)},
               mpf_class(
                   "0.054621853056204215047557695108059484685", mpf_precision)},
              {{mpf_class(
                    "-0.97048901667849209319369164139840939816", mpf_precision),
                mpf_class(
                    "0.94097803335698418638738328279681879631", mpf_precision)},
               mpf_class(
                   "0.0055477751552752843092249851846592899136",
                   mpf_precision)},
              {{mpf_class(
                    "0.94097803335698418638738328279681879631", mpf_precision),
                mpf_class(
                    "-0.97048901667849209319369164139840939816",
                    mpf_precision)},
               mpf_class(
                   "0.0055477751552752843092249851846592899136",
                   mpf_precision)},
              {{mpf_class(
                    "-0.97048901667849209319369164139840939816", mpf_precision),
                mpf_class(
                    "-0.97048901667849209319369164139840939816",
                    mpf_precision)},
               mpf_class(
                   "0.0055477751552752843092249851846592899136",
                   mpf_precision)},
              {{mpf_class(
                    "-0.068804256762219396208216818306124542516",
                    mpf_precision),
                mpf_class(
                    "-0.86239148647556120758356636338775091497",
                    mpf_precision)},
               mpf_class(
                   "0.050038901900994715594115060352765454535", mpf_precision)},
              {{mpf_class(
                    "-0.86239148647556120758356636338775091497", mpf_precision),
                mpf_class(
                    "-0.068804256762219396208216818306124542516",
                    mpf_precision)},
               mpf_class(
                   "0.050038901900994715594115060352765454535", mpf_precision)},
              {{mpf_class(
                    "-0.068804256762219396208216818306124542516",
                    mpf_precision),
                mpf_class(
                    "-0.068804256762219396208216818306124542516",
                    mpf_precision)},
               mpf_class(
                   "0.050038901900994715594115060352765454535", mpf_precision)},
              {{mpf_class(
                    "-0.63928376746725875962831385554123912213", mpf_precision),
                mpf_class(
                    "0.27856753493451751925662771108247824427", mpf_precision)},
               mpf_class(
                   "0.052625261176035969912068830347159305457", mpf_precision)},
              {{mpf_class(
                    "0.27856753493451751925662771108247824427", mpf_precision),
                mpf_class(
                    "-0.63928376746725875962831385554123912213",
                    mpf_precision)},
               mpf_class(
                   "0.052625261176035969912068830347159305457", mpf_precision)},
              {{mpf_class(
                    "-0.63928376746725875962831385554123912213", mpf_precision),
                mpf_class(
                    "-0.63928376746725875962831385554123912213",
                    mpf_precision)},
               mpf_class(
                   "0.052625261176035969912068830347159305457", mpf_precision)},
              {{mpf_class(
                    "-0.86669187304080614048646650320300230601", mpf_precision),
                mpf_class(
                    "0.73338374608161228097293300640600461202", mpf_precision)},
               mpf_class(
                   "0.024918001604610884190500085730827367033", mpf_precision)},
              {{mpf_class(
                    "0.73338374608161228097293300640600461202", mpf_precision),
                mpf_class(
                    "-0.86669187304080614048646650320300230601",
                    mpf_precision)},
               mpf_class(
                   "0.024918001604610884190500085730827367033", mpf_precision)},
              {{mpf_class(
                    "-0.86669187304080614048646650320300230601", mpf_precision),
                mpf_class(
                    "-0.86669187304080614048646650320300230601",
                    mpf_precision)},
               mpf_class(
                   "0.024918001604610884190500085730827367033", mpf_precision)},
              {{mpf_class(
                    "-0.42858699512682674399632424251061595821", mpf_precision),
                mpf_class(
                    "-0.14282600974634651200735151497876808358",
                    mpf_precision)},
               mpf_class(
                   "0.075432474305590560032857611935910459517", mpf_precision)},
              {{mpf_class(
                    "-0.14282600974634651200735151497876808358", mpf_precision),
                mpf_class(
                    "-0.42858699512682674399632424251061595821",
                    mpf_precision)},
               mpf_class(
                   "0.075432474305590560032857611935910459517", mpf_precision)},
              {{mpf_class(
                    "-0.42858699512682674399632424251061595821", mpf_precision),
                mpf_class(
                    "-0.42858699512682674399632424251061595821",
                    mpf_precision)},
               mpf_class(
                   "0.075432474305590560032857611935910459517", mpf_precision)},
              {{mpf_class(
                    "-0.96796471527576140631518537573347042693", mpf_precision),
                mpf_class(
                    "0.6495801403301760488685812163616402457", mpf_precision)},
               mpf_class(
                   "0.015956600411859186648565244290131049809", mpf_precision)},
              {{mpf_class(
                    "0.6495801403301760488685812163616402457", mpf_precision),
                mpf_class(
                    "-0.96796471527576140631518537573347042693",
                    mpf_precision)},
               mpf_class(
                   "0.015956600411859186648565244290131049809", mpf_precision)},
              {{mpf_class(
                    "-0.68161542505441464255339584062816981878", mpf_precision),
                mpf_class(
                    "0.6495801403301760488685812163616402457", mpf_precision)},
               mpf_class(
                   "0.015956600411859186648565244290131049809", mpf_precision)},
              {{mpf_class(
                    "0.6495801403301760488685812163616402457", mpf_precision),
                mpf_class(
                    "-0.68161542505441464255339584062816981878",
                    mpf_precision)},
               mpf_class(
                   "0.015956600411859186648565244290131049809", mpf_precision)},
              {{mpf_class(
                    "-0.68161542505441464255339584062816981878", mpf_precision),
                mpf_class(
                    "-0.96796471527576140631518537573347042693",
                    mpf_precision)},
               mpf_class(
                   "0.015956600411859186648565244290131049809", mpf_precision)},
              {{mpf_class(
                    "-0.96796471527576140631518537573347042693", mpf_precision),
                mpf_class(
                    "-0.68161542505441464255339584062816981878",
                    mpf_precision)},
               mpf_class(
                   "0.015956600411859186648565244290131049809", mpf_precision)},
              {{mpf_class(
                    "-0.38743681650762691692938101229025325485", mpf_precision),
                mpf_class(
                    "0.25273806077290452413744460559562465037", mpf_precision)},
               mpf_class(
                   "0.044975545093382132884644311560338005954", mpf_precision)},
              {{mpf_class(
                    "0.25273806077290452413744460559562465037", mpf_precision),
                mpf_class(
                    "-0.38743681650762691692938101229025325485",
                    mpf_precision)},
               mpf_class(
                   "0.044975545093382132884644311560338005954", mpf_precision)},
              {{mpf_class(
                    "-0.86530124426527760720806359330537139552", mpf_precision),
                mpf_class(
                    "0.25273806077290452413744460559562465037", mpf_precision)},
               mpf_class(
                   "0.044975545093382132884644311560338005954", mpf_precision)},
              {{mpf_class(
                    "0.25273806077290452413744460559562465037", mpf_precision),
                mpf_class(
                    "-0.86530124426527760720806359330537139552",
                    mpf_precision)},
               mpf_class(
                   "0.044975545093382132884644311560338005954", mpf_precision)},
              {{mpf_class(
                    "-0.86530124426527760720806359330537139552", mpf_precision),
                mpf_class(
                    "-0.38743681650762691692938101229025325485",
                    mpf_precision)},
               mpf_class(
                   "0.044975545093382132884644311560338005954", mpf_precision)},
              {{mpf_class(
                    "-0.38743681650762691692938101229025325485", mpf_precision),
                mpf_class(
                    "-0.86530124426527760720806359330537139552",
                    mpf_precision)},
               mpf_class(
                   "0.044975545093382132884644311560338005954", mpf_precision)},
              {{mpf_class(
                    "-0.97354065447982621338596657330178882606", mpf_precision),
                mpf_class(
                    "0.14258973588936810370129822339191719484", mpf_precision)},
               mpf_class(
                   "0.020796879911679072927257130756176547979", mpf_precision)},
              {{mpf_class(
                    "0.14258973588936810370129822339191719484", mpf_precision),
                mpf_class(
                    "-0.97354065447982621338596657330178882606",
                    mpf_precision)},
               mpf_class(
                   "0.020796879911679072927257130756176547979", mpf_precision)},
              {{mpf_class(
                    "-0.16904908140954189031533165009012836878", mpf_precision),
                mpf_class(
                    "0.14258973588936810370129822339191719484", mpf_precision)},
               mpf_class(
                   "0.020796879911679072927257130756176547979", mpf_precision)},
              {{mpf_class(
                    "0.14258973588936810370129822339191719484", mpf_precision),
                mpf_class(
                    "-0.16904908140954189031533165009012836878",
                    mpf_precision)},
               mpf_class(
                   "0.020796879911679072927257130756176547979", mpf_precision)},
              {{mpf_class(
                    "-0.16904908140954189031533165009012836878", mpf_precision),
                mpf_class(
                    "-0.97354065447982621338596657330178882606",
                    mpf_precision)},
               mpf_class(
                   "0.020796879911679072927257130756176547979", mpf_precision)},
              {{mpf_class(
                    "-0.97354065447982621338596657330178882606", mpf_precision),
                mpf_class(
                    "-0.16904908140954189031533165009012836878",
                    mpf_precision)},
               mpf_class(
                   "0.020796879911679072927257130756176547979", mpf_precision)},
              {{mpf_class(
                    "-0.84391531886343515165733825896137376978", mpf_precision),
                mpf_class(
                    "0.50647029187291623779285479822871979869", mpf_precision)},
               mpf_class(
                   "0.041115796640909034992011659162843848261", mpf_precision)},
              {{mpf_class(
                    "0.50647029187291623779285479822871979869", mpf_precision),
                mpf_class(
                    "-0.84391531886343515165733825896137376978",
                    mpf_precision)},
               mpf_class(
                   "0.041115796640909034992011659162843848261", mpf_precision)},
              {{mpf_class(
                    "-0.66255497300948108613551653926734602891", mpf_precision),
                mpf_class(
                    "0.50647029187291623779285479822871979869", mpf_precision)},
               mpf_class(
                   "0.041115796640909034992011659162843848261", mpf_precision)},
              {{mpf_class(
                    "0.50647029187291623779285479822871979869", mpf_precision),
                mpf_class(
                    "-0.66255497300948108613551653926734602891",
                    mpf_precision)},
               mpf_class(
                   "0.041115796640909034992011659162843848261", mpf_precision)},
              {{mpf_class(
                    "-0.66255497300948108613551653926734602891", mpf_precision),
                mpf_class(
                    "-0.84391531886343515165733825896137376978",
                    mpf_precision)},
               mpf_class(
                   "0.041115796640909034992011659162843848261", mpf_precision)},
              {{mpf_class(
                    "-0.84391531886343515165733825896137376978", mpf_precision),
                mpf_class(
                    "-0.66255497300948108613551653926734602891",
                    mpf_precision)},
               mpf_class(
                   "0.041115796640909034992011659162843848261", mpf_precision)},
              {{mpf_class(
                    "-0.9737282583319946100667927211400606547", mpf_precision),
                mpf_class(
                    "0.43014451822128492303184924075272604399", mpf_precision)},
               mpf_class(
                   "0.017384429002002383137547850880991473289", mpf_precision)},
              {{mpf_class(
                    "0.43014451822128492303184924075272604399", mpf_precision),
                mpf_class(
                    "-0.9737282583319946100667927211400606547", mpf_precision)},
               mpf_class(
                   "0.017384429002002383137547850880991473289", mpf_precision)},
              {{mpf_class(
                    "-0.45641625988929031296505651961266538929", mpf_precision),
                mpf_class(
                    "0.43014451822128492303184924075272604399", mpf_precision)},
               mpf_class(
                   "0.017384429002002383137547850880991473289", mpf_precision)},
              {{mpf_class(
                    "0.43014451822128492303184924075272604399", mpf_precision),
                mpf_class(
                    "-0.45641625988929031296505651961266538929",
                    mpf_precision)},
               mpf_class(
                   "0.017384429002002383137547850880991473289", mpf_precision)},
              {{mpf_class(
                    "-0.45641625988929031296505651961266538929", mpf_precision),
                mpf_class(
                    "-0.9737282583319946100667927211400606547", mpf_precision)},
               mpf_class(
                   "0.017384429002002383137547850880991473289", mpf_precision)},
              {{mpf_class(
                    "-0.9737282583319946100667927211400606547", mpf_precision),
                mpf_class(
                    "-0.45641625988929031296505651961266538929",
                    mpf_precision)},
               mpf_class(
                   "0.017384429002002383137547850880991473289", mpf_precision)},
              {{mpf_class(
                    "-0.9768496481936387693039157631967710822", mpf_precision),
                mpf_class(
                    "0.83183870659563391675486447827828667924", mpf_precision)},
               mpf_class(
                   "0.0091686968034717336858992147415592016162",
                   mpf_precision)},
              {{mpf_class(
                    "0.83183870659563391675486447827828667924", mpf_precision),
                mpf_class(
                    "-0.9768496481936387693039157631967710822", mpf_precision)},
               mpf_class(
                   "0.0091686968034717336858992147415592016162",
                   mpf_precision)},
              {{mpf_class(
                    "-0.85498905840199514745094871508151559704", mpf_precision),
                mpf_class(
                    "0.83183870659563391675486447827828667924", mpf_precision)},
               mpf_class(
                   "0.0091686968034717336858992147415592016162",
                   mpf_precision)},
              {{mpf_class(
                    "0.83183870659563391675486447827828667924", mpf_precision),
                mpf_class(
                    "-0.85498905840199514745094871508151559704",
                    mpf_precision)},
               mpf_class(
                   "0.0091686968034717336858992147415592016162",
                   mpf_precision)},
              {{mpf_class(
                    "-0.85498905840199514745094871508151559704", mpf_precision),
                mpf_class(
                    "-0.9768496481936387693039157631967710822", mpf_precision)},
               mpf_class(
                   "0.0091686968034717336858992147415592016162",
                   mpf_precision)},
              {{mpf_class(
                    "-0.9768496481936387693039157631967710822", mpf_precision),
                mpf_class(
                    "-0.85498905840199514745094871508151559704",
                    mpf_precision)},
               mpf_class(
                   "0.0091686968034717336858992147415592016162",
                   mpf_precision)},
              {{mpf_class(
                    "-0.68498904414626018994477816895259857135", mpf_precision),
                mpf_class(
                    "0.086551159192319548209296799380484667575",
                    mpf_precision)},
               mpf_class(
                   "0.052343251870673974514245787611602525856", mpf_precision)},
              {{mpf_class(
                    "0.086551159192319548209296799380484667575", mpf_precision),
                mpf_class(
                    "-0.68498904414626018994477816895259857135",
                    mpf_precision)},
               mpf_class(
                   "0.052343251870673974514245787611602525856", mpf_precision)},
              {{mpf_class(
                    "-0.40156211504605935826451863042788609622", mpf_precision),
                mpf_class(
                    "0.086551159192319548209296799380484667575",
                    mpf_precision)},
               mpf_class(
                   "0.052343251870673974514245787611602525856", mpf_precision)},
              {{mpf_class(
                    "0.086551159192319548209296799380484667575", mpf_precision),
                mpf_class(
                    "-0.40156211504605935826451863042788609622",
                    mpf_precision)},
               mpf_class(
                   "0.052343251870673974514245787611602525856", mpf_precision)},
              {{mpf_class(
                    "-0.40156211504605935826451863042788609622", mpf_precision),
                mpf_class(
                    "-0.68498904414626018994477816895259857135",
                    mpf_precision)},
               mpf_class(
                   "0.052343251870673974514245787611602525856", mpf_precision)},
              {{mpf_class(
                    "-0.68498904414626018994477816895259857135", mpf_precision),
                mpf_class(
                    "-0.40156211504605935826451863042788609622",
                    mpf_precision)},
               mpf_class(
                   "0.052343251870673974514245787611602525856", mpf_precision)},
          },
          17,
      },
      // Witherden and Vincent, degree 18
      {
          {
              {{mpf_class(
                    "-0.33333333333333333333333333333333333333", mpf_precision),
                mpf_class(
                    "-0.33333333333333333333333333333333333333",
                    mpf_precision)},
               mpf_class(
                   "0.072711470602853332335988402976151320416", mpf_precision)},
              {{mpf_class(
                    "-0.20008874386484753663926775646038722347", mpf_precision),
                mpf_class(
                    "-0.59982251227030492672146448707922555305",
                    mpf_precision)},
               mpf_class(
                   "0.066608940066780270570831020513249877437", mpf_precision)},
              {{mpf_class(
                    "-0.59982251227030492672146448707922555305", mpf_precision),
                mpf_class(
                    "-0.20008874386484753663926775646038722347",
                    mpf_precision)},
               mpf_class(
                   "0.066608940066780270570831020513249877437", mpf_precision)},
              {{mpf_class(
                    "-0.20008874386484753663926775646038722347", mpf_precision),
                mpf_class(
                    "-0.20008874386484753663926775646038722347",
                    mpf_precision)},
               mpf_class(
                   "0.066608940066780270570831020513249877437", mpf_precision)},
              {{mpf_class(
                    "-0.024839396850260875373628934599793544657",
                    mpf_precision),
                mpf_class(
                    "-0.95032120629947824925274213080041291069",
                    mpf_precision)},
               mpf_class(
                   "0.024093295267999420236853581306803869378", mpf_precision)},
              {{mpf_class(
                    "-0.95032120629947824925274213080041291069", mpf_precision),
                mpf_class(
                    "-0.024839396850260875373628934599793544657",
                    mpf_precision)},
               mpf_class(
                   "0.024093295267999420236853581306803869378", mpf_precision)},
              {{mpf_class(
                    "-0.024839396850260875373628934599793544657",
                    mpf_precision),
                mpf_class(
                    "-0.024839396850260875373628934599793544657",
                    mpf_precision)},
               mpf_class(
                   "0.024093295267999420236853581306803869378", mpf_precision)},
              {{mpf_class(
                    "-0.076380987187101537262574124416325864243",
                    mpf_precision),
                mpf_class(
                    "-0.84723802562579692547485175116734827151",
                    mpf_precision)},
               mpf_class(
                   "0.037898343013557732052184724503582760819", mpf_precision)},
              {{mpf_class(
                    "-0.84723802562579692547485175116734827151", mpf_precision),
                mpf_class(
                    "-0.076380987187101537262574124416325864243",
                    mpf_precision)},
               mpf_class(
                   "0.037898343013557732052184724503582760819", mpf_precision)},
              {{mpf_class(
                    "-0.076380987187101537262574124416325864243",
                    mpf_precision),
                mpf_class(
                    "-0.076380987187101537262574124416325864243",
                    mpf_precision)},
               mpf_class(
                   "0.037898343013557732052184724503582760819", mpf_precision)},
              {{mpf_class(
                    "-0.51547059497145607559012153340572104878", mpf_precision),
                mpf_class(
                    "0.030941189942912151180243066811442097565",
                    mpf_precision)},
               mpf_class(
                   "0.072950178817887274068289295917294690431", mpf_precision)},
              {{mpf_class(
                    "0.030941189942912151180243066811442097565", mpf_precision),
                mpf_class(
                    "-0.51547059497145607559012153340572104878",
                    mpf_precision)},
               mpf_class(
                   "0.072950178817887274068289295917294690431", mpf_precision)},
              {{mpf_class(
                    "-0.51547059497145607559012153340572104878", mpf_precision),
                mpf_class(
                    "-0.51547059497145607559012153340572104878",
                    mpf_precision)},
               mpf_class(
                   "0.072950178817887274068289295917294690431", mpf_precision)},
              {{mpf_class(
                    "-0.92233948782262881057955835940173820882", mpf_precision),
                mpf_class(
                    "0.84467897564525762115911671880347641764", mpf_precision)},
               mpf_class(
                   "0.014258652039437941355528309610938991063", mpf_precision)},
              {{mpf_class(
                    "0.84467897564525762115911671880347641764", mpf_precision),
                mpf_class(
                    "-0.92233948782262881057955835940173820882",
                    mpf_precision)},
               mpf_class(
                   "0.014258652039437941355528309610938991063", mpf_precision)},
              {{mpf_class(
                    "-0.92233948782262881057955835940173820882", mpf_precision),
                mpf_class(
                    "-0.92233948782262881057955835940173820882",
                    mpf_precision)},
               mpf_class(
                   "0.014258652039437941355528309610938991063", mpf_precision)},
              {{mpf_class(
                    "-0.81610451575671360652823121099663693088", mpf_precision),
                mpf_class(
                    "0.63220903151342721305646242199327386177", mpf_precision)},
               mpf_class(
                   "0.033118319904006498336116111979261819383", mpf_precision)},
              {{mpf_class(
                    "0.63220903151342721305646242199327386177", mpf_precision),
                mpf_class(
                    "-0.81610451575671360652823121099663693088",
                    mpf_precision)},
               mpf_class(
                   "0.033118319904006498336116111979261819383", mpf_precision)},
              {{mpf_class(
                    "-0.81610451575671360652823121099663693088", mpf_precision),
                mpf_class(
                    "-0.81610451575671360652823121099663693088",
                    mpf_precision)},
               mpf_class(
                   "0.033118319904006498336116111979261819383", mpf_precision)},
              {{mpf_class(
                    "-0.90839016828027843774281581498808452091", mpf_precision),
                mpf_class(
                    "0.54074475242935042645861991501168424548", mpf_precision)},
               mpf_class(
                   "0.02751923246988441047583904641836977339", mpf_precision)},
              {{mpf_class(
                    "0.54074475242935042645861991501168424548", mpf_precision),
                mpf_class(
                    "-0.90839016828027843774281581498808452091",
                    mpf_precision)},
               mpf_class(
                   "0.02751923246988441047583904641836977339", mpf_precision)},
              {{mpf_class(
                    "-0.63235458414907198871580410002359972457", mpf_precision),
                mpf_class(
                    "0.54074475242935042645861991501168424548", mpf_precision)},
               mpf_class(
                   "0.02751923246988441047583904641836977339", mpf_precision)},
              {{mpf_class(
                    "0.54074475242935042645861991501168424548", mpf_precision),
                mpf_class(
                    "-0.63235458414907198871580410002359972457",
                    mpf_precision)},
               mpf_class(
                   "0.02751923246988441047583904641836977339", mpf_precision)},
              {{mpf_class(
                    "-0.63235458414907198871580410002359972457", mpf_precision),
                mpf_class(
                    "-0.90839016828027843774281581498808452091",
                    mpf_precision)},
               mpf_class(
                   "0.02751923246988441047583904641836977339", mpf_precision)},
              {{mpf_class(
                    "-0.90839016828027843774281581498808452091", mpf_precision),
                mpf_class(
                    "-0.63235458414907198871580410002359972457",
                    mpf_precision)},
               mpf_class(
                   "0.02751923246988441047583904641836977339", mpf_precision)},
              {{mpf_class(
                    "-0.58730148513232413316130962964884514978", mpf_precision),
                mpf_class(
                    "0.3419079703884690263223113955340021876", mpf_precision)},
               mpf_class(
                   "0.047563821800305659903183394223175954568", mpf_precision)},
              {{mpf_class(
                    "0.3419079703884690263223113955340021876", mpf_precision),
                mpf_class(
                    "-0.58730148513232413316130962964884514978",
                    mpf_precision)},
               mpf_class(
                   "0.047563821800305659903183394223175954568", mpf_precision)},
              {{mpf_class(
                    "-0.75460648525614489316100176588515703782", mpf_precision),
                mpf_class(
                    "0.3419079703884690263223113955340021876", mpf_precision)},
               mpf_class(
                   "0.047563821800305659903183394223175954568", mpf_precision)},
              {{mpf_class(
                    "0.3419079703884690263223113955340021876", mpf_precision),
                mpf_class(
                    "-0.75460648525614489316100176588515703782",
                    mpf_precision)},
               mpf_class(
                   "0.047563821800305659903183394223175954568", mpf_precision)},
              {{mpf_class(
                    "-0.75460648525614489316100176588515703782", mpf_precision),
                mpf_class(
                    "-0.58730148513232413316130962964884514978",
                    mpf_precision)},
               mpf_class(
                   "0.047563821800305659903183394223175954568", mpf_precision)},
              {{mpf_class(
                    "-0.58730148513232413316130962964884514978", mpf_precision),
                mpf_class(
                    "-0.75460648525614489316100176588515703782",
                    mpf_precision)},
               mpf_class(
                   "0.047563821800305659903183394223175954568", mpf_precision)},
              {{mpf_class(
                    "-0.99220477793305323492615661731437867596", mpf_precision),
                mpf_class(
                    "0.20083790926851382953172593624080189463", mpf_precision)},
               mpf_class(
                   "0.0090610690045141307984091089591295584041",
                   mpf_precision)},
              {{mpf_class(
                    "0.20083790926851382953172593624080189463", mpf_precision),
                mpf_class(
                    "-0.99220477793305323492615661731437867596",
                    mpf_precision)},
               mpf_class(
                   "0.0090610690045141307984091089591295584041",
                   mpf_precision)},
              {{mpf_class(
                    "-0.20863313133546059460556931892642321867", mpf_precision),
                mpf_class(
                    "0.20083790926851382953172593624080189463", mpf_precision)},
               mpf_class(
                   "0.0090610690045141307984091089591295584041",
                   mpf_precision)},
              {{mpf_class(
                    "0.20083790926851382953172593624080189463", mpf_precision),
                mpf_class(
                    "-0.20863313133546059460556931892642321867",
                    mpf_precision)},
               mpf_class(
                   "0.0090610690045141307984091089591295584041",
                   mpf_precision)},
              {{mpf_class(
                    "-0.20863313133546059460556931892642321867", mpf_precision),
                mpf_class(
                    "-0.99220477793305323492615661731437867596",
                    mpf_precision)},
               mpf_class(
                   "0.0090610690045141307984091089591295584041",
                   mpf_precision)},
              {{mpf_class(
                    "-0.99220477793305323492615661731437867596", mpf_precision),
                mpf_class(
                    "-0.20863313133546059460556931892642321867",
                    mpf_precision)},
               mpf_class(
                   "0.0090610690045141307984091089591295584041",
                   mpf_precision)},
              {{mpf_class(
                    "-0.97307596651711002157127978980742349944", mpf_precision),
                mpf_class(
                    "0.7566843789350434355117007033556566479", mpf_precision)},
               mpf_class(
                   "0.013680220239214362980455516076649575226", mpf_precision)},
              {{mpf_class(
                    "0.7566843789350434355117007033556566479", mpf_precision),
                mpf_class(
                    "-0.97307596651711002157127978980742349944",
                    mpf_precision)},
               mpf_class(
                   "0.013680220239214362980455516076649575226", mpf_precision)},
              {{mpf_class(
                    "-0.78360841241793341394042091354823314847", mpf_precision),
                mpf_class(
                    "0.7566843789350434355117007033556566479", mpf_precision)},
               mpf_class(
                   "0.013680220239214362980455516076649575226", mpf_precision)},
              {{mpf_class(
                    "0.7566843789350434355117007033556566479", mpf_precision),
                mpf_class(
                    "-0.78360841241793341394042091354823314847",
                    mpf_precision)},
               mpf_class(
                   "0.013680220239214362980455516076649575226", mpf_precision)},
              {{mpf_class(
                    "-0.78360841241793341394042091354823314847", mpf_precision),
                mpf_class(
                    "-0.97307596651711002157127978980742349944",
                    mpf_precision)},
               mpf_class(
                   "0.013680220239214362980455516076649575226", mpf_precision)},
              {{mpf_class(
                    "-0.97307596651711002157127978980742349944", mpf_precision),
                mpf_class(
                    "-0.78360841241793341394042091354823314847",
                    mpf_precision)},
               mpf_class(
                   "0.013680220239214362980455516076649575226", mpf_precision)},
              {{mpf_class(
                    "-0.91947943306018387371123279519490851215", mpf_precision),
                mpf_class(
                    "0.27997618400942918982209258667637955233", mpf_precision)},
               mpf_class(
                   "0.035494978204040810232789924461690967346", mpf_precision)},
              {{mpf_class(
                    "0.27997618400942918982209258667637955233", mpf_precision),
                mpf_class(
                    "-0.91947943306018387371123279519490851215",
                    mpf_precision)},
               mpf_class(
                   "0.035494978204040810232789924461690967346", mpf_precision)},
              {{mpf_class(
                    "-0.36049675094924531611085979148147104018", mpf_precision),
                mpf_class(
                    "0.27997618400942918982209258667637955233", mpf_precision)},
               mpf_class(
                   "0.035494978204040810232789924461690967346", mpf_precision)},
              {{mpf_class(
                    "0.27997618400942918982209258667637955233", mpf_precision),
                mpf_class(
                    "-0.36049675094924531611085979148147104018",
                    mpf_precision)},
               mpf_class(
                   "0.035494978204040810232789924461690967346", mpf_precision)},
              {{mpf_class(
                    "-0.36049675094924531611085979148147104018", mpf_precision),
                mpf_class(
                    "-0.91947943306018387371123279519490851215",
                    mpf_precision)},
               mpf_class(
                   "0.035494978204040810232789924461690967346", mpf_precision)},
              {{mpf_class(
                    "-0.91947943306018387371123279519490851215", mpf_precision),
                mpf_class(
                    "-0.36049675094924531611085979148147104018",
                    mpf_precision)},
               mpf_class(
                   "0.035494978204040810232789924461690967346", mpf_precision)},
              {{mpf_class(
                    "-0.98940332962678046939842579820752941279", mpf_precision),
                mpf_class(
                    "0.51785895971039698809029890766872251942", mpf_precision)},
               mpf_class(
                   "0.010021321749159443407741271393882052956", mpf_precision)},
              {{mpf_class(
                    "0.51785895971039698809029890766872251942", mpf_precision),
                mpf_class(
                    "-0.98940332962678046939842579820752941279",
                    mpf_precision)},
               mpf_class(
                   "0.010021321749159443407741271393882052956", mpf_precision)},
              {{mpf_class(
                    "-0.52845563008361651869187310946119310664", mpf_precision),
                mpf_class(
                    "0.51785895971039698809029890766872251942", mpf_precision)},
               mpf_class(
                   "0.010021321749159443407741271393882052956", mpf_precision)},
              {{mpf_class(
                    "0.51785895971039698809029890766872251942", mpf_precision),
                mpf_class(
                    "-0.52845563008361651869187310946119310664",
                    mpf_precision)},
               mpf_class(
                   "0.010021321749159443407741271393882052956", mpf_precision)},
              {{mpf_class(
                    "-0.52845563008361651869187310946119310664", mpf_precision),
                mpf_class(
                    "-0.98940332962678046939842579820752941279",
                    mpf_precision)},
               mpf_class(
                   "0.010021321749159443407741271393882052956", mpf_precision)},
              {{mpf_class(
                    "-0.98940332962678046939842579820752941279", mpf_precision),
                mpf_class(
                    "-0.52845563008361651869187310946119310664",
                    mpf_precision)},
               mpf_class(
                   "0.010021321749159443407741271393882052956", mpf_precision)},
              {{mpf_class(
                    "-0.99890327991591536201516398045062601334", mpf_precision),
                mpf_class(
                    "0.94472145792559133356359726011634553554", mpf_precision)},
               mpf_class(
                   "0.0024458962539221795584360481949957423674",
                   mpf_precision)},
              {{mpf_class(
                    "0.94472145792559133356359726011634553554", mpf_precision),
                mpf_class(
                    "-0.99890327991591536201516398045062601334",
                    mpf_precision)},
               mpf_class(
                   "0.0024458962539221795584360481949957423674",
                   mpf_precision)},
              {{mpf_class(
                    "-0.9458181780096759715484332796657195222", mpf_precision),
                mpf_class(
                    "0.94472145792559133356359726011634553554", mpf_precision)},
               mpf_class(
                   "0.0024458962539221795584360481949957423674",
                   mpf_precision)},
              {{mpf_class(
                    "0.94472145792559133356359726011634553554", mpf_precision),
                mpf_class(
                    "-0.9458181780096759715484332796657195222", mpf_precision)},
               mpf_class(
                   "0.0024458962539221795584360481949957423674",
                   mpf_precision)},
              {{mpf_class(
                    "-0.9458181780096759715484332796657195222", mpf_precision),
                mpf_class(
                    "-0.99890327991591536201516398045062601334",
                    mpf_precision)},
               mpf_class(
                   "0.0024458962539221795584360481949957423674",
                   mpf_precision)},
              {{mpf_class(
                    "-0.99890327991591536201516398045062601334", mpf_precision),
                mpf_class(
                    "-0.9458181780096759715484332796657195222", mpf_precision)},
               mpf_class(
                   "0.0024458962539221795584360481949957423674",
                   mpf_precision)},
              {{mpf_class(
                    "-0.75882460967215071364642989357871249414", mpf_precision),
                mpf_class(
                    "0.091837550772389199617388042151854332785",
                    mpf_precision)},
               mpf_class(
                   "0.050964350623648878943912767860515151418", mpf_precision)},
              {{mpf_class(
                    "0.091837550772389199617388042151854332785", mpf_precision),
                mpf_class(
                    "-0.75882460967215071364642989357871249414",
                    mpf_precision)},
               mpf_class(
                   "0.050964350623648878943912767860515151418", mpf_precision)},
              {{mpf_class(
                    "-0.33301294110023848597095814857314183865", mpf_precision),
                mpf_class(
                    "0.091837550772389199617388042151854332785",
                    mpf_precision)},
               mpf_class(
                   "0.050964350623648878943912767860515151418", mpf_precision)},
              {{mpf_class(
                    "0.091837550772389199617388042151854332785", mpf_precision),
                mpf_class(
                    "-0.33301294110023848597095814857314183865",
                    mpf_precision)},
               mpf_class(
                   "0.050964350623648878943912767860515151418", mpf_precision)},
              {{mpf_class(
                    "-0.33301294110023848597095814857314183865", mpf_precision),
                mpf_class(
                    "-0.75882460967215071364642989357871249414",
                    mpf_precision)},
               mpf_class(
                   "0.050964350623648878943912767860515151418", mpf_precision)},
              {{mpf_class(
                    "-0.75882460967215071364642989357871249414", mpf_precision),
                mpf_class(
                    "-0.33301294110023848597095814857314183865",
                    mpf_precision)},
               mpf_class(
                   "0.050964350623648878943912767860515151418", mpf_precision)},
          },
          18,
      },
      // Witherden and Vincent, degree 19
      {
          {
              {{mpf_class(
                    "-0.33333333333333333333333333333333333333", mpf_precision),
                mpf_class(
                    "-0.33333333333333333333333333333333333333",
                    mpf_precision)},
               mpf_class(
                   "0.068938795408024669812026416913714150021", mpf_precision)},
              {{mpf_class(
                    "-0.89495221929758206597048698795512662293", mpf_precision),
                mpf_class(
                    "0.78990443859516413194097397591025324585", mpf_precision)},
               mpf_class(
                   "0.014218513195596261075438194944381222518", mpf_precision)},
              {{mpf_class(
                    "0.78990443859516413194097397591025324585", mpf_precision),
                mpf_class(
                    "-0.89495221929758206597048698795512662293",
                    mpf_precision)},
               mpf_class(
                   "0.014218513195596261075438194944381222518", mpf_precision)},
              {{mpf_class(
                    "-0.89495221929758206597048698795512662293", mpf_precision),
                mpf_class(
                    "-0.89495221929758206597048698795512662293",
                    mpf_precision)},
               mpf_class(
                   "0.014218513195596261075438194944381222518", mpf_precision)},
              {{mpf_class(
                    "-0.014974649917326261006204672820750524368",
                    mpf_precision),
                mpf_class(
                    "-0.97005070016534747798759065435849895126",
                    mpf_precision)},
               mpf_class(
                   "0.020643510285888563379375271511299695768", mpf_precision)},
              {{mpf_class(
                    "-0.97005070016534747798759065435849895126", mpf_precision),
                mpf_class(
                    "-0.014974649917326261006204672820750524368",
                    mpf_precision)},
               mpf_class(
                   "0.020643510285888563379375271511299695768", mpf_precision)},
              {{mpf_class(
                    "-0.014974649917326261006204672820750524368",
                    mpf_precision),
                mpf_class(
                    "-0.014974649917326261006204672820750524368",
                    mpf_precision)},
               mpf_class(
                   "0.020643510285888563379375271511299695768", mpf_precision)},
              {{mpf_class(
                    "-0.77710225335395724709458940859057135024", mpf_precision),
                mpf_class(
                    "0.55420450670791449418917881718114270048", mpf_precision)},
               mpf_class(
                   "0.030468702186036599162431617970615364518", mpf_precision)},
              {{mpf_class(
                    "0.55420450670791449418917881718114270048", mpf_precision),
                mpf_class(
                    "-0.77710225335395724709458940859057135024",
                    mpf_precision)},
               mpf_class(
                   "0.030468702186036599162431617970615364518", mpf_precision)},
              {{mpf_class(
                    "-0.77710225335395724709458940859057135024", mpf_precision),
                mpf_class(
                    "-0.77710225335395724709458940859057135024",
                    mpf_precision)},
               mpf_class(
                   "0.030468702186036599162431617970615364518", mpf_precision)},
              {{mpf_class(
                    "-0.08161159792091268505961214209837404408", mpf_precision),
                mpf_class(
                    "-0.83677680415817462988077571580325191184",
                    mpf_precision)},
               mpf_class(
                   "0.045967180053483212460620337545594040128", mpf_precision)},
              {{mpf_class(
                    "-0.83677680415817462988077571580325191184", mpf_precision),
                mpf_class(
                    "-0.08161159792091268505961214209837404408",
                    mpf_precision)},
               mpf_class(
                   "0.045967180053483212460620337545594040128", mpf_precision)},
              {{mpf_class(
                    "-0.08161159792091268505961214209837404408", mpf_precision),
                mpf_class(
                    "-0.08161159792091268505961214209837404408",
                    mpf_precision)},
               mpf_class(
                   "0.045967180053483212460620337545594040128", mpf_precision)},
              {{mpf_class(
                    "-0.19206055489619760678392498292764093084", mpf_precision),
                mpf_class(
                    "-0.61587889020760478643215003414471813831",
                    mpf_precision)},
               mpf_class(
                   "0.063075069786309950153050389763287229858", mpf_precision)},
              {{mpf_class(
                    "-0.61587889020760478643215003414471813831", mpf_precision),
                mpf_class(
                    "-0.19206055489619760678392498292764093084",
                    mpf_precision)},
               mpf_class(
                   "0.063075069786309950153050389763287229858", mpf_precision)},
              {{mpf_class(
                    "-0.19206055489619760678392498292764093084", mpf_precision),
                mpf_class(
                    "-0.19206055489619760678392498292764093084",
                    mpf_precision)},
               mpf_class(
                   "0.063075069786309950153050389763287229858", mpf_precision)},
              {{mpf_class(
                    "-0.64365979043647137831445631799854042799", mpf_precision),
                mpf_class(
                    "0.28731958087294275662891263599708085598", mpf_precision)},
               mpf_class(
                   "0.04930382969638170658102716032808733157", mpf_precision)},
              {{mpf_class(
                    "0.28731958087294275662891263599708085598", mpf_precision),
                mpf_class(
                    "-0.64365979043647137831445631799854042799",
                    mpf_precision)},
               mpf_class(
                   "0.04930382969638170658102716032808733157", mpf_precision)},
              {{mpf_class(
                    "-0.64365979043647137831445631799854042799", mpf_precision),
                mpf_class(
                    "-0.64365979043647137831445631799854042799",
                    mpf_precision)},
               mpf_class(
                   "0.04930382969638170658102716032808733157", mpf_precision)},
              {{mpf_class(
                    "-0.97672107763242110615802660011074523649", mpf_precision),
                mpf_class(
                    "0.95344215526484221231605320022149047297", mpf_precision)},
               mpf_class(
                   "0.0035306455528856953194485177898948363749",
                   mpf_precision)},
              {{mpf_class(
                    "0.95344215526484221231605320022149047297", mpf_precision),
                mpf_class(
                    "-0.97672107763242110615802660011074523649",
                    mpf_precision)},
               mpf_class(
                   "0.0035306455528856953194485177898948363749",
                   mpf_precision)},
              {{mpf_class(
                    "-0.97672107763242110615802660011074523649", mpf_precision),
                mpf_class(
                    "-0.97672107763242110615802660011074523649",
                    mpf_precision)},
               mpf_class(
                   "0.0035306455528856953194485177898948363749",
                   mpf_precision)},
              {{mpf_class(
                    "-0.48967673417278460498250110195791340279", mpf_precision),
                mpf_class(
                    "-0.020646531654430790034997796084173194424",
                    mpf_precision)},
               mpf_class(
                   "0.063506038732006153941897444999340725061", mpf_precision)},
              {{mpf_class(
                    "-0.020646531654430790034997796084173194424",
                    mpf_precision),
                mpf_class(
                    "-0.48967673417278460498250110195791340279",
                    mpf_precision)},
               mpf_class(
                   "0.063506038732006153941897444999340725061", mpf_precision)},
              {{mpf_class(
                    "-0.48967673417278460498250110195791340279", mpf_precision),
                mpf_class(
                    "-0.48967673417278460498250110195791340279",
                    mpf_precision)},
               mpf_class(
                   "0.063506038732006153941897444999340725061", mpf_precision)},
              {{mpf_class(
                    "-0.73860464746393519086078211530574473521", mpf_precision),
                mpf_class(
                    "0.6603129288005507482114383730999627094", mpf_precision)},
               mpf_class(
                   "0.019390968973710091597859466457133882581", mpf_precision)},
              {{mpf_class(
                    "0.6603129288005507482114383730999627094", mpf_precision),
                mpf_class(
                    "-0.73860464746393519086078211530574473521",
                    mpf_precision)},
               mpf_class(
                   "0.019390968973710091597859466457133882581", mpf_precision)},
              {{mpf_class(
                    "-0.92170828133661555735065625779421797419", mpf_precision),
                mpf_class(
                    "0.6603129288005507482114383730999627094", mpf_precision)},
               mpf_class(
                   "0.019390968973710091597859466457133882581", mpf_precision)},
              {{mpf_class(
                    "0.6603129288005507482114383730999627094", mpf_precision),
                mpf_class(
                    "-0.92170828133661555735065625779421797419",
                    mpf_precision)},
               mpf_class(
                   "0.019390968973710091597859466457133882581", mpf_precision)},
              {{mpf_class(
                    "-0.92170828133661555735065625779421797419", mpf_precision),
                mpf_class(
                    "-0.73860464746393519086078211530574473521",
                    mpf_precision)},
               mpf_class(
                   "0.019390968973710091597859466457133882581", mpf_precision)},
              {{mpf_class(
                    "-0.73860464746393519086078211530574473521", mpf_precision),
                mpf_class(
                    "-0.92170828133661555735065625779421797419",
                    mpf_precision)},
               mpf_class(
                   "0.019390968973710091597859466457133882581", mpf_precision)},
              {{mpf_class(
                    "-0.37736474038091749444973870042603089225", mpf_precision),
                mpf_class(
                    "0.11873961144060182831770759671302796842", mpf_precision)},
               mpf_class(
                   "0.052692643954781466370362997690064596362", mpf_precision)},
              {{mpf_class(
                    "0.11873961144060182831770759671302796842", mpf_precision),
                mpf_class(
                    "-0.37736474038091749444973870042603089225",
                    mpf_precision)},
               mpf_class(
                   "0.052692643954781466370362997690064596362", mpf_precision)},
              {{mpf_class(
                    "-0.74137487105968433386796889628699707617", mpf_precision),
                mpf_class(
                    "0.11873961144060182831770759671302796842", mpf_precision)},
               mpf_class(
                   "0.052692643954781466370362997690064596362", mpf_precision)},
              {{mpf_class(
                    "0.11873961144060182831770759671302796842", mpf_precision),
                mpf_class(
                    "-0.74137487105968433386796889628699707617",
                    mpf_precision)},
               mpf_class(
                   "0.052692643954781466370362997690064596362", mpf_precision)},
              {{mpf_class(
                    "-0.74137487105968433386796889628699707617", mpf_precision),
                mpf_class(
                    "-0.37736474038091749444973870042603089225",
                    mpf_precision)},
               mpf_class(
                   "0.052692643954781466370362997690064596362", mpf_precision)},
              {{mpf_class(
                    "-0.37736474038091749444973870042603089225", mpf_precision),
                mpf_class(
                    "-0.74137487105968433386796889628699707617",
                    mpf_precision)},
               mpf_class(
                   "0.052692643954781466370362997690064596362", mpf_precision)},
              {{mpf_class(
                    "-0.99586214820679038477978859628118904207", mpf_precision),
                mpf_class(
                    "0.26662658625756826609373531798200113825", mpf_precision)},
               mpf_class(
                   "0.006564153103671638511890683462332859992", mpf_precision)},
              {{mpf_class(
                    "0.26662658625756826609373531798200113825", mpf_precision),
                mpf_class(
                    "-0.99586214820679038477978859628118904207",
                    mpf_precision)},
               mpf_class(
                   "0.006564153103671638511890683462332859992", mpf_precision)},
              {{mpf_class(
                    "-0.27076443805077788131394672170081209618", mpf_precision),
                mpf_class(
                    "0.26662658625756826609373531798200113825", mpf_precision)},
               mpf_class(
                   "0.006564153103671638511890683462332859992", mpf_precision)},
              {{mpf_class(
                    "0.26662658625756826609373531798200113825", mpf_precision),
                mpf_class(
                    "-0.27076443805077788131394672170081209618",
                    mpf_precision)},
               mpf_class(
                   "0.006564153103671638511890683462332859992", mpf_precision)},
              {{mpf_class(
                    "-0.27076443805077788131394672170081209618", mpf_precision),
                mpf_class(
                    "-0.99586214820679038477978859628118904207",
                    mpf_precision)},
               mpf_class(
                   "0.006564153103671638511890683462332859992", mpf_precision)},
              {{mpf_class(
                    "-0.99586214820679038477978859628118904207", mpf_precision),
                mpf_class(
                    "-0.27076443805077788131394672170081209618",
                    mpf_precision)},
               mpf_class(
                   "0.006564153103671638511890683462332859992", mpf_precision)},
              {{mpf_class(
                    "-0.85087941079674664292586974917469643186", mpf_precision),
                mpf_class(
                    "0.40800963993208421976175838156331845374", mpf_precision)},
               mpf_class(
                   "0.036215889862424900129305127397133399259", mpf_precision)},
              {{mpf_class(
                    "0.40800963993208421976175838156331845374", mpf_precision),
                mpf_class(
                    "-0.85087941079674664292586974917469643186",
                    mpf_precision)},
               mpf_class(
                   "0.036215889862424900129305127397133399259", mpf_precision)},
              {{mpf_class(
                    "-0.55713022913533757683588863238862202188", mpf_precision),
                mpf_class(
                    "0.40800963993208421976175838156331845374", mpf_precision)},
               mpf_class(
                   "0.036215889862424900129305127397133399259", mpf_precision)},
              {{mpf_class(
                    "0.40800963993208421976175838156331845374", mpf_precision),
                mpf_class(
                    "-0.55713022913533757683588863238862202188",
                    mpf_precision)},
               mpf_class(
                   "0.036215889862424900129305127397133399259", mpf_precision)},
              {{mpf_class(
                    "-0.55713022913533757683588863238862202188", mpf_precision),
                mpf_class(
                    "-0.85087941079674664292586974917469643186",
                    mpf_precision)},
               mpf_class(
                   "0.036215889862424900129305127397133399259", mpf_precision)},
              {{mpf_class(
                    "-0.85087941079674664292586974917469643186", mpf_precision),
                mpf_class(
                    "-0.55713022913533757683588863238862202188",
                    mpf_precision)},
               mpf_class(
                   "0.036215889862424900129305127397133399259", mpf_precision)},
              {{mpf_class(
                    "-0.98998542348529101773301781123483422136", mpf_precision),
                mpf_class(
                    "0.70513390875377839935650663034800986154", mpf_precision)},
               mpf_class(
                   "0.0058526302069404008122936576981139743993",
                   mpf_precision)},
              {{mpf_class(
                    "0.70513390875377839935650663034800986154", mpf_precision),
                mpf_class(
                    "-0.98998542348529101773301781123483422136",
                    mpf_precision)},
               mpf_class(
                   "0.0058526302069404008122936576981139743993",
                   mpf_precision)},
              {{mpf_class(
                    "-0.71514848526848738162348881911317564017", mpf_precision),
                mpf_class(
                    "0.70513390875377839935650663034800986154", mpf_precision)},
               mpf_class(
                   "0.0058526302069404008122936576981139743993",
                   mpf_precision)},
              {{mpf_class(
                    "0.70513390875377839935650663034800986154", mpf_precision),
                mpf_class(
                    "-0.71514848526848738162348881911317564017",
                    mpf_precision)},
               mpf_class(
                   "0.0058526302069404008122936576981139743993",
                   mpf_precision)},
              {{mpf_class(
                    "-0.71514848526848738162348881911317564017", mpf_precision),
                mpf_class(
                    "-0.98998542348529101773301781123483422136",
                    mpf_precision)},
               mpf_class(
                   "0.0058526302069404008122936576981139743993",
                   mpf_precision)},
              {{mpf_class(
                    "-0.98998542348529101773301781123483422136", mpf_precision),
                mpf_class(
                    "-0.71514848526848738162348881911317564017",
                    mpf_precision)},
               mpf_class(
                   "0.0058526302069404008122936576981139743993",
                   mpf_precision)},
              {{mpf_class(
                    "-0.91822397760796624772174420894241076741", mpf_precision),
                mpf_class(
                    "0.21016795813741592822569883837786491478", mpf_precision)},
               mpf_class(
                   "0.032204325528048216419984026965287582219", mpf_precision)},
              {{mpf_class(
                    "0.21016795813741592822569883837786491478", mpf_precision),
                mpf_class(
                    "-0.91822397760796624772174420894241076741",
                    mpf_precision)},
               mpf_class(
                   "0.032204325528048216419984026965287582219", mpf_precision)},
              {{mpf_class(
                    "-0.29194398052944968050395462943545414738", mpf_precision),
                mpf_class(
                    "0.21016795813741592822569883837786491478", mpf_precision)},
               mpf_class(
                   "0.032204325528048216419984026965287582219", mpf_precision)},
              {{mpf_class(
                    "0.21016795813741592822569883837786491478", mpf_precision),
                mpf_class(
                    "-0.29194398052944968050395462943545414738",
                    mpf_precision)},
               mpf_class(
                   "0.032204325528048216419984026965287582219", mpf_precision)},
              {{mpf_class(
                    "-0.29194398052944968050395462943545414738", mpf_precision),
                mpf_class(
                    "-0.91822397760796624772174420894241076741",
                    mpf_precision)},
               mpf_class(
                   "0.032204325528048216419984026965287582219", mpf_precision)},
              {{mpf_class(
                    "-0.91822397760796624772174420894241076741", mpf_precision),
                mpf_class(
                    "-0.29194398052944968050395462943545414738",
                    mpf_precision)},
               mpf_class(
                   "0.032204325528048216419984026965287582219", mpf_precision)},
              {{mpf_class(
                    "-0.51621084207884086284394200561371723534", mpf_precision),
                mpf_class(
                    "0.48636273791487271949314123346299601262", mpf_precision)},
               mpf_class(
                   "0.016911774999072993635042140907181887112", mpf_precision)},
              {{mpf_class(
                    "0.48636273791487271949314123346299601262", mpf_precision),
                mpf_class(
                    "-0.51621084207884086284394200561371723534",
                    mpf_precision)},
               mpf_class(
                   "0.016911774999072993635042140907181887112", mpf_precision)},
              {{mpf_class(
                    "-0.97015189583603185664919922784927877729", mpf_precision),
                mpf_class(
                    "0.48636273791487271949314123346299601262", mpf_precision)},
               mpf_class(
                   "0.016911774999072993635042140907181887112", mpf_precision)},
              {{mpf_class(
                    "0.48636273791487271949314123346299601262", mpf_precision),
                mpf_class(
                    "-0.97015189583603185664919922784927877729",
                    mpf_precision)},
               mpf_class(
                   "0.016911774999072993635042140907181887112", mpf_precision)},
              {{mpf_class(
                    "-0.97015189583603185664919922784927877729", mpf_precision),
                mpf_class(
                    "-0.51621084207884086284394200561371723534",
                    mpf_precision)},
               mpf_class(
                   "0.016911774999072993635042140907181887112", mpf_precision)},
              {{mpf_class(
                    "-0.51621084207884086284394200561371723534", mpf_precision),
                mpf_class(
                    "-0.97015189583603185664919922784927877729",
                    mpf_precision)},
               mpf_class(
                   "0.016911774999072993635042140907181887112", mpf_precision)},
              {{mpf_class(
                    "-0.87982744935538660401520750808428413826", mpf_precision),
                mpf_class(
                    "0.86027539775361029331257605015603810029", mpf_precision)},
               mpf_class(
                   "0.0066544027257187765179463625108825701742",
                   mpf_precision)},
              {{mpf_class(
                    "0.86027539775361029331257605015603810029", mpf_precision),
                mpf_class(
                    "-0.87982744935538660401520750808428413826",
                    mpf_precision)},
               mpf_class(
                   "0.0066544027257187765179463625108825701742",
                   mpf_precision)},
              {{mpf_class(
                    "-0.98044794839822368929736854207175396203", mpf_precision),
                mpf_class(
                    "0.86027539775361029331257605015603810029", mpf_precision)},
               mpf_class(
                   "0.0066544027257187765179463625108825701742",
                   mpf_precision)},
              {{mpf_class(
                    "0.86027539775361029331257605015603810029", mpf_precision),
                mpf_class(
                    "-0.98044794839822368929736854207175396203",
                    mpf_precision)},
               mpf_class(
                   "0.0066544027257187765179463625108825701742",
                   mpf_precision)},
              {{mpf_class(
                    "-0.98044794839822368929736854207175396203", mpf_precision),
                mpf_class(
                    "-0.87982744935538660401520750808428413826",
                    mpf_precision)},
               mpf_class(
                   "0.0066544027257187765179463625108825701742",
                   mpf_precision)},
              {{mpf_class(
                    "-0.87982744935538660401520750808428413826", mpf_precision),
                mpf_class(
                    "-0.98044794839822368929736854207175396203",
                    mpf_precision)},
               mpf_class(
                   "0.0066544027257187765179463625108825701742",
                   mpf_precision)},
          },
          19,
      },
      // Witherden and Vincent, degree 20
      {
          {
              {{mpf_class(
                    "-0.33333333333333333333333333333333333333", mpf_precision),
                mpf_class(
                    "-0.33333333333333333333333333333333333333",
                    mpf_precision)},
               mpf_class(
                   "0.055640442805812463631566788253898051532", mpf_precision)},
              {{mpf_class(
                    "-0.49084146465332177523029470374523072315", mpf_precision),
                mpf_class(
                    "-0.018317070693356449539410592509538553699",
                    mpf_precision)},
               mpf_class(
                   "0.05633280523008099012864178412473069936", mpf_precision)},
              {{mpf_class(
                    "-0.018317070693356449539410592509538553699",
                    mpf_precision),
                mpf_class(
                    "-0.49084146465332177523029470374523072315",
                    mpf_precision)},
               mpf_class(
                   "0.05633280523008099012864178412473069936", mpf_precision)},
              {{mpf_class(
                    "-0.49084146465332177523029470374523072315", mpf_precision),
                mpf_class(
                    "-0.49084146465332177523029470374523072315",
                    mpf_precision)},
               mpf_class(
                   "0.05633280523008099012864178412473069936", mpf_precision)},
              {{mpf_class(
                    "-0.97804771794320447192070397628224037507", mpf_precision),
                mpf_class(
                    "0.95609543588640894384140795256448075015", mpf_precision)},
               mpf_class(
                   "0.0031953631642664794478945847330657770722",
                   mpf_precision)},
              {{mpf_class(
                    "0.95609543588640894384140795256448075015", mpf_precision),
                mpf_class(
                    "-0.97804771794320447192070397628224037507",
                    mpf_precision)},
               mpf_class(
                   "0.0031953631642664794478945847330657770722",
                   mpf_precision)},
              {{mpf_class(
                    "-0.97804771794320447192070397628224037507", mpf_precision),
                mpf_class(
                    "-0.97804771794320447192070397628224037507",
                    mpf_precision)},
               mpf_class(
                   "0.0031953631642664794478945847330657770722",
                   mpf_precision)},
              {{mpf_class(
                    "-0.78123280657657080596625505020033275589", mpf_precision),
                mpf_class(
                    "0.56246561315314161193251010040066551178", mpf_precision)},
               mpf_class(
                   "0.031320923104298133684407003648894203447", mpf_precision)},
              {{mpf_class(
                    "0.56246561315314161193251010040066551178", mpf_precision),
                mpf_class(
                    "-0.78123280657657080596625505020033275589",
                    mpf_precision)},
               mpf_class(
                   "0.031320923104298133684407003648894203447", mpf_precision)},
              {{mpf_class(
                    "-0.78123280657657080596625505020033275589", mpf_precision),
                mpf_class(
                    "-0.78123280657657080596625505020033275589",
                    mpf_precision)},
               mpf_class(
                   "0.031320923104298133684407003648894203447", mpf_precision)},
              {{mpf_class(
                    "-0.62741000451091811445653498388475129105", mpf_precision),
                mpf_class(
                    "0.2548200090218362289130699677695025821", mpf_precision)},
               mpf_class(
                   "0.036693851897011657919252854118138043537", mpf_precision)},
              {{mpf_class(
                    "0.2548200090218362289130699677695025821", mpf_precision),
                mpf_class(
                    "-0.62741000451091811445653498388475129105",
                    mpf_precision)},
               mpf_class(
                   "0.036693851897011657919252854118138043537", mpf_precision)},
              {{mpf_class(
                    "-0.62741000451091811445653498388475129105", mpf_precision),
                mpf_class(
                    "-0.62741000451091811445653498388475129105",
                    mpf_precision)},
               mpf_class(
                   "0.036693851897011657919252854118138043537", mpf_precision)},
              {{mpf_class(
                    "-0.10889788608815036962555544313157118467", mpf_precision),
                mpf_class(
                    "-0.78220422782369926074888911373685763067",
                    mpf_precision)},
               mpf_class(
                   "0.037809599732929790747314162640799596721", mpf_precision)},
              {{mpf_class(
                    "-0.78220422782369926074888911373685763067", mpf_precision),
                mpf_class(
                    "-0.10889788608815036962555544313157118467",
                    mpf_precision)},
               mpf_class(
                   "0.037809599732929790747314162640799596721", mpf_precision)},
              {{mpf_class(
                    "-0.10889788608815036962555544313157118467", mpf_precision),
                mpf_class(
                    "-0.10889788608815036962555544313157118467",
                    mpf_precision)},
               mpf_class(
                   "0.037809599732929790747314162640799596721", mpf_precision)},
              {{mpf_class(
                    "-0.92537823880223061201299256742556755612", mpf_precision),
                mpf_class(
                    "0.85075647760446122402598513485113511224", mpf_precision)},
               mpf_class(
                   "0.008645101642662310104692722157806774508", mpf_precision)},
              {{mpf_class(
                    "0.85075647760446122402598513485113511224", mpf_precision),
                mpf_class(
                    "-0.92537823880223061201299256742556755612",
                    mpf_precision)},
               mpf_class(
                   "0.008645101642662310104692722157806774508", mpf_precision)},
              {{mpf_class(
                    "-0.92537823880223061201299256742556755612", mpf_precision),
                mpf_class(
                    "-0.92537823880223061201299256742556755612",
                    mpf_precision)},
               mpf_class(
                   "0.008645101642662310104692722157806774508", mpf_precision)},
              {{mpf_class(
                    "-0.21314930436580028264207251299344481704", mpf_precision),
                mpf_class(
                    "-0.57370139126839943471585497401311036593",
                    mpf_precision)},
               mpf_class(
                   "0.055152202516281836053550890863277393079", mpf_precision)},
              {{mpf_class(
                    "-0.57370139126839943471585497401311036593", mpf_precision),
                mpf_class(
                    "-0.21314930436580028264207251299344481704",
                    mpf_precision)},
               mpf_class(
                   "0.055152202516281836053550890863277393079", mpf_precision)},
              {{mpf_class(
                    "-0.21314930436580028264207251299344481704", mpf_precision),
                mpf_class(
                    "-0.21314930436580028264207251299344481704",
                    mpf_precision)},
               mpf_class(
                   "0.055152202516281836053550890863277393079", mpf_precision)},
              {{mpf_class(
                    "-0.047508776919001973579296255534818088061",
                    mpf_precision),
                mpf_class(
                    "-0.90498244616199605284140748893036382388",
                    mpf_precision)},
               mpf_class(
                   "0.028407301213633761967680465924479290382", mpf_precision)},
              {{mpf_class(
                    "-0.90498244616199605284140748893036382388", mpf_precision),
                mpf_class(
                    "-0.047508776919001973579296255534818088061",
                    mpf_precision)},
               mpf_class(
                   "0.028407301213633761967680465924479290382", mpf_precision)},
              {{mpf_class(
                    "-0.047508776919001973579296255534818088061",
                    mpf_precision),
                mpf_class(
                    "-0.047508776919001973579296255534818088061",
                    mpf_precision)},
               mpf_class(
                   "0.028407301213633761967680465924479290382", mpf_precision)},
              {{mpf_class(
                    "-0.98485843899060694347353308294287690802", mpf_precision),
                mpf_class(
                    "0.66659102367647249434430238008617319241", mpf_precision)},
               mpf_class(
                   "0.0088115896742339902561312708157853846482",
                   mpf_precision)},
              {{mpf_class(
                    "0.66659102367647249434430238008617319241", mpf_precision),
                mpf_class(
                    "-0.98485843899060694347353308294287690802",
                    mpf_precision)},
               mpf_class(
                   "0.0088115896742339902561312708157853846482",
                   mpf_precision)},
              {{mpf_class(
                    "-0.68173258468586555087076929714329628438", mpf_precision),
                mpf_class(
                    "0.66659102367647249434430238008617319241", mpf_precision)},
               mpf_class(
                   "0.0088115896742339902561312708157853846482",
                   mpf_precision)},
              {{mpf_class(
                    "0.66659102367647249434430238008617319241", mpf_precision),
                mpf_class(
                    "-0.68173258468586555087076929714329628438",
                    mpf_precision)},
               mpf_class(
                   "0.0088115896742339902561312708157853846482",
                   mpf_precision)},
              {{mpf_class(
                    "-0.68173258468586555087076929714329628438", mpf_precision),
                mpf_class(
                    "-0.98485843899060694347353308294287690802",
                    mpf_precision)},
               mpf_class(
                   "0.0088115896742339902561312708157853846482",
                   mpf_precision)},
              {{mpf_class(
                    "-0.98485843899060694347353308294287690802", mpf_precision),
                mpf_class(
                    "-0.68173258468586555087076929714329628438",
                    mpf_precision)},
               mpf_class(
                   "0.0088115896742339902561312708157853846482",
                   mpf_precision)},
              {{mpf_class(
                    "-0.90687927018467136697246089078946388707", mpf_precision),
                mpf_class(
                    "0.5098430057270950102124174847737658903", mpf_precision)},
               mpf_class(
                   "0.023945594315818760080585256144999165493", mpf_precision)},
              {{mpf_class(
                    "0.5098430057270950102124174847737658903", mpf_precision),
                mpf_class(
                    "-0.90687927018467136697246089078946388707",
                    mpf_precision)},
               mpf_class(
                   "0.023945594315818760080585256144999165493", mpf_precision)},
              {{mpf_class(
                    "-0.60296373554242364323995659398430200323", mpf_precision),
                mpf_class(
                    "0.5098430057270950102124174847737658903", mpf_precision)},
               mpf_class(
                   "0.023945594315818760080585256144999165493", mpf_precision)},
              {{mpf_class(
                    "0.5098430057270950102124174847737658903", mpf_precision),
                mpf_class(
                    "-0.60296373554242364323995659398430200323",
                    mpf_precision)},
               mpf_class(
                   "0.023945594315818760080585256144999165493", mpf_precision)},
              {{mpf_class(
                    "-0.60296373554242364323995659398430200323", mpf_precision),
                mpf_class(
                    "-0.90687927018467136697246089078946388707",
                    mpf_precision)},
               mpf_class(
                   "0.023945594315818760080585256144999165493", mpf_precision)},
              {{mpf_class(
                    "-0.90687927018467136697246089078946388707", mpf_precision),
                mpf_class(
                    "-0.60296373554242364323995659398430200323",
                    mpf_precision)},
               mpf_class(
                   "0.023945594315818760080585256144999165493", mpf_precision)},
              {{mpf_class(
                    "-0.87181882878313187990026866476433962457", mpf_precision),
                mpf_class(
                    "0.86210895356788437332353836160651207109", mpf_precision)},
               mpf_class(
                   "0.0045194784085034621179235150583929560485",
                   mpf_precision)},
              {{mpf_class(
                    "0.86210895356788437332353836160651207109", mpf_precision),
                mpf_class(
                    "-0.87181882878313187990026866476433962457",
                    mpf_precision)},
               mpf_class(
                   "0.0045194784085034621179235150583929560485",
                   mpf_precision)},
              {{mpf_class(
                    "-0.99029012478475249342326969684217244652", mpf_precision),
                mpf_class(
                    "0.86210895356788437332353836160651207109", mpf_precision)},
               mpf_class(
                   "0.0045194784085034621179235150583929560485",
                   mpf_precision)},
              {{mpf_class(
                    "0.86210895356788437332353836160651207109", mpf_precision),
                mpf_class(
                    "-0.99029012478475249342326969684217244652",
                    mpf_precision)},
               mpf_class(
                   "0.0045194784085034621179235150583929560485",
                   mpf_precision)},
              {{mpf_class(
                    "-0.99029012478475249342326969684217244652", mpf_precision),
                mpf_class(
                    "-0.87181882878313187990026866476433962457",
                    mpf_precision)},
               mpf_class(
                   "0.0045194784085034621179235150583929560485",
                   mpf_precision)},
              {{mpf_class(
                    "-0.87181882878313187990026866476433962457", mpf_precision),
                mpf_class(
                    "-0.99029012478475249342326969684217244652",
                    mpf_precision)},
               mpf_class(
                   "0.0045194784085034621179235150583929560485",
                   mpf_precision)},
              {{mpf_class(
                    "-0.89002504171402637873154550296837045792", mpf_precision),
                mpf_class(
                    "0.22375540709485139987629530764328543032", mpf_precision)},
               mpf_class(
                   "0.034668902268877332248730626058035734221", mpf_precision)},
              {{mpf_class(
                    "0.22375540709485139987629530764328543032", mpf_precision),
                mpf_class(
                    "-0.89002504171402637873154550296837045792",
                    mpf_precision)},
               mpf_class(
                   "0.034668902268877332248730626058035734221", mpf_precision)},
              {{mpf_class(
                    "-0.3337303653808250211447498046749149724", mpf_precision),
                mpf_class(
                    "0.22375540709485139987629530764328543032", mpf_precision)},
               mpf_class(
                   "0.034668902268877332248730626058035734221", mpf_precision)},
              {{mpf_class(
                    "0.22375540709485139987629530764328543032", mpf_precision),
                mpf_class(
                    "-0.3337303653808250211447498046749149724", mpf_precision)},
               mpf_class(
                   "0.034668902268877332248730626058035734221", mpf_precision)},
              {{mpf_class(
                    "-0.3337303653808250211447498046749149724", mpf_precision),
                mpf_class(
                    "-0.89002504171402637873154550296837045792",
                    mpf_precision)},
               mpf_class(
                   "0.034668902268877332248730626058035734221", mpf_precision)},
              {{mpf_class(
                    "-0.89002504171402637873154550296837045792", mpf_precision),
                mpf_class(
                    "-0.3337303653808250211447498046749149724", mpf_precision)},
               mpf_class(
                   "0.034668902268877332248730626058035734221", mpf_precision)},
              {{mpf_class(
                    "-0.8000954074237226892341843533057676038", mpf_precision),
                mpf_class(
                    "0.72336803787297349848896164841146460112", mpf_precision)},
               mpf_class(
                   "0.016582846110455430851049450635630476598", mpf_precision)},
              {{mpf_class(
                    "0.72336803787297349848896164841146460112", mpf_precision),
                mpf_class(
                    "-0.8000954074237226892341843533057676038", mpf_precision)},
               mpf_class(
                   "0.016582846110455430851049450635630476598", mpf_precision)},
              {{mpf_class(
                    "-0.92327263044925080925477729510569699731", mpf_precision),
                mpf_class(
                    "0.72336803787297349848896164841146460112", mpf_precision)},
               mpf_class(
                   "0.016582846110455430851049450635630476598", mpf_precision)},
              {{mpf_class(
                    "0.72336803787297349848896164841146460112", mpf_precision),
                mpf_class(
                    "-0.92327263044925080925477729510569699731",
                    mpf_precision)},
               mpf_class(
                   "0.016582846110455430851049450635630476598", mpf_precision)},
              {{mpf_class(
                    "-0.92327263044925080925477729510569699731", mpf_precision),
                mpf_class(
                    "-0.8000954074237226892341843533057676038", mpf_precision)},
               mpf_class(
                   "0.016582846110455430851049450635630476598", mpf_precision)},
              {{mpf_class(
                    "-0.8000954074237226892341843533057676038", mpf_precision),
                mpf_class(
                    "-0.92327263044925080925477729510569699731",
                    mpf_precision)},
               mpf_class(
                   "0.016582846110455430851049450635630476598", mpf_precision)},
              {{mpf_class(
                    "-0.78754559055945991527489139589221510388", mpf_precision),
                mpf_class(
                    "0.35633147577927110921599545999123193124", mpf_precision)},
               mpf_class(
                   "0.030890431288396919377481650650853417183", mpf_precision)},
              {{mpf_class(
                    "0.35633147577927110921599545999123193124", mpf_precision),
                mpf_class(
                    "-0.78754559055945991527489139589221510388",
                    mpf_precision)},
               mpf_class(
                   "0.030890431288396919377481650650853417183", mpf_precision)},
              {{mpf_class(
                    "-0.56878588521981119394110406409901682736", mpf_precision),
                mpf_class(
                    "0.35633147577927110921599545999123193124", mpf_precision)},
               mpf_class(
                   "0.030890431288396919377481650650853417183", mpf_precision)},
              {{mpf_class(
                    "0.35633147577927110921599545999123193124", mpf_precision),
                mpf_class(
                    "-0.56878588521981119394110406409901682736",
                    mpf_precision)},
               mpf_class(
                   "0.030890431288396919377481650650853417183", mpf_precision)},
              {{mpf_class(
                    "-0.56878588521981119394110406409901682736", mpf_precision),
                mpf_class(
                    "-0.78754559055945991527489139589221510388",
                    mpf_precision)},
               mpf_class(
                   "0.030890431288396919377481650650853417183", mpf_precision)},
              {{mpf_class(
                    "-0.78754559055945991527489139589221510388", mpf_precision),
                mpf_class(
                    "-0.56878588521981119394110406409901682736",
                    mpf_precision)},
               mpf_class(
                   "0.030890431288396919377481650650853417183", mpf_precision)},
              {{mpf_class(
                    "-0.1599524823675518407071141661054621128", mpf_precision),
                mpf_class(
                    "0.1402893857819467195500916946480886286", mpf_precision)},
               mpf_class(
                   "0.01478272600102119191287687445277038169", mpf_precision)},
              {{mpf_class(
                    "0.1402893857819467195500916946480886286", mpf_precision),
                mpf_class(
                    "-0.1599524823675518407071141661054621128", mpf_precision)},
               mpf_class(
                   "0.01478272600102119191287687445277038169", mpf_precision)},
              {{mpf_class(
                    "-0.9803369034143948788429775285426265158", mpf_precision),
                mpf_class(
                    "0.1402893857819467195500916946480886286", mpf_precision)},
               mpf_class(
                   "0.01478272600102119191287687445277038169", mpf_precision)},
              {{mpf_class(
                    "0.1402893857819467195500916946480886286", mpf_precision),
                mpf_class(
                    "-0.9803369034143948788429775285426265158", mpf_precision)},
               mpf_class(
                   "0.01478272600102119191287687445277038169", mpf_precision)},
              {{mpf_class(
                    "-0.9803369034143948788429775285426265158", mpf_precision),
                mpf_class(
                    "-0.1599524823675518407071141661054621128", mpf_precision)},
               mpf_class(
                   "0.01478272600102119191287687445277038169", mpf_precision)},
              {{mpf_class(
                    "-0.1599524823675518407071141661054621128", mpf_precision),
                mpf_class(
                    "-0.9803369034143948788429775285426265158", mpf_precision)},
               mpf_class(
                   "0.01478272600102119191287687445277038169", mpf_precision)},
              {{mpf_class(
                    "-0.36427975232845596804806465673948070356", mpf_precision),
                mpf_class(
                    "0.084663608344856170859761688802646336641",
                    mpf_precision)},
               mpf_class(
                   "0.046766982927310947730184310937781849814", mpf_precision)},
              {{mpf_class(
                    "0.084663608344856170859761688802646336641", mpf_precision),
                mpf_class(
                    "-0.36427975232845596804806465673948070356",
                    mpf_precision)},
               mpf_class(
                   "0.046766982927310947730184310937781849814", mpf_precision)},
              {{mpf_class(
                    "-0.72038385601640020281169703206316563308", mpf_precision),
                mpf_class(
                    "0.084663608344856170859761688802646336641",
                    mpf_precision)},
               mpf_class(
                   "0.046766982927310947730184310937781849814", mpf_precision)},
              {{mpf_class(
                    "0.084663608344856170859761688802646336641", mpf_precision),
                mpf_class(
                    "-0.72038385601640020281169703206316563308",
                    mpf_precision)},
               mpf_class(
                   "0.046766982927310947730184310937781849814", mpf_precision)},
              {{mpf_class(
                    "-0.72038385601640020281169703206316563308", mpf_precision),
                mpf_class(
                    "-0.36427975232845596804806465673948070356",
                    mpf_precision)},
               mpf_class(
                   "0.046766982927310947730184310937781849814", mpf_precision)},
              {{mpf_class(
                    "-0.36427975232845596804806465673948070356", mpf_precision),
                mpf_class(
                    "-0.72038385601640020281169703206316563308",
                    mpf_precision)},
               mpf_class(
                   "0.046766982927310947730184310937781849814", mpf_precision)},
              {{mpf_class(
                    "-0.97852557428797782533895087798420844581", mpf_precision),
                mpf_class(
                    "0.41736275144064735566397781689608203229", mpf_precision)},
               mpf_class(
                   "0.014312800953830741459725346431171736663", mpf_precision)},
              {{mpf_class(
                    "0.41736275144064735566397781689608203229", mpf_precision),
                mpf_class(
                    "-0.97852557428797782533895087798420844581",
                    mpf_precision)},
               mpf_class(
                   "0.014312800953830741459725346431171736663", mpf_precision)},
              {{mpf_class(
                    "-0.43883717715266953032502693891187358648", mpf_precision),
                mpf_class(
                    "0.41736275144064735566397781689608203229", mpf_precision)},
               mpf_class(
                   "0.014312800953830741459725346431171736663", mpf_precision)},
              {{mpf_class(
                    "0.41736275144064735566397781689608203229", mpf_precision),
                mpf_class(
                    "-0.43883717715266953032502693891187358648",
                    mpf_precision)},
               mpf_class(
                   "0.014312800953830741459725346431171736663", mpf_precision)},
              {{mpf_class(
                    "-0.43883717715266953032502693891187358648", mpf_precision),
                mpf_class(
                    "-0.97852557428797782533895087798420844581",
                    mpf_precision)},
               mpf_class(
                   "0.014312800953830741459725346431171736663", mpf_precision)},
              {{mpf_class(
                    "-0.97852557428797782533895087798420844581", mpf_precision),
                mpf_class(
                    "-0.43883717715266953032502693891187358648",
                    mpf_precision)},
               mpf_class(
                   "0.014312800953830741459725346431171736663", mpf_precision)},
          },
          20,
      }};
  static_assert(
      sizeof(rules) ==
      sizeof(QuadratureRule<double, 2>) * num_triangle_tabled_rules);
  return rules[deg - 1];
}
}  // namespace qrule
}  // namespace vulpes
