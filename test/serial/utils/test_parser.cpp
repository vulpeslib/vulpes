// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>

#include "vulpes/utils/expression_parser.hpp"

namespace vulpes {
namespace vmath {

namespace internal {

constexpr double PI = M_PI;
using std::cos;
using std::exp;
using std::pow;
using std::sin;
using std::sqrt;
// clang-format off
// NOLINTBEGIN
double f01(double x, double y, double , double ) { return (-1.0 / 2.0) * (-2 * sqrt(25.0 + 4 * PI*PI) + 10.0) * exp(x * (-2 * sqrt(25.0 + 4 * PI*PI) + 10.0)) - 0.4 * PI*PI * exp(x * (-sqrt(25.0 + 4 * PI*PI) + 5.0)) * cos(2 * y * PI) + 0.1 * pow(-sqrt(25.0 + 4 * PI*PI) + 5.0, 2) * exp(x * (-sqrt(25.0 + 4 * PI*PI) + 5.0)) * cos(2 * y * PI);} 
double f02(double x, double y, double , double ) { return 0.2 * PI * (-sqrt(25.0 + 4 * PI*PI) + 5.0) * exp(x * (-sqrt(25.0 + 4 * PI*PI) + 5.0)) * sin(2 * y * PI) - 0.05 * pow(-sqrt(25.0 + 4 * PI*PI) + 5.0, 3) * exp(x * (-sqrt(25.0 + 4 * PI*PI) + 5.0)) * sin(2 * y * PI) / PI; }
double f03(double x, double , double , double ) { return (-1.0 / 2.0) * exp(x * (-2 * sqrt(25.0 + 4 * PI*PI) + 10.0)) - 2.0 * (-6538034.74494422 + 0.0134758939981709 * exp(4 * sqrt(25.0 + 4 * PI*PI))) / (-80.0 * exp(3 * sqrt(25.0 + 4 * PI*PI)) + 16.0 * sqrt(25.0 + 4 * PI*PI) * exp(3 * sqrt(25.0 + 4 * PI*PI))) - 1634508.68623606 * exp(-3.0 * sqrt(25.0 + 4 * PI*PI)) / (-10.0 + 2.0 * sqrt(25.0 + 4 * PI*PI)) + (-0.00673794699908547 * exp(sqrt(25.0 + 4 * PI*PI)) + 3269017.37247211 * exp(-3 * sqrt(25.0 + 4 * PI*PI))) / (-8 * sqrt(25.0 + 4 * PI*PI) + 40.0) + 0.00336897349954273 * exp(1.0 * sqrt(25.0 + 4 * PI*PI)) / (-10.0 + 2.0 * sqrt(25.0 + 4 * PI*PI));}
double f04(double x, double y, double z, double ) { return cos(PI*x) * sin(PI*y) * sin(PI*z);}
double f05(double x, double y, double z, double ) { return -2. * sin(PI*x) * cos(PI*y) * sin(PI*z);}
double f06(double x, double y, double z, double ) { return sin(PI*x) * sin(PI*y) * cos(PI*z);}
double f07(double x, double y, double z, double ) { return 3 * PI / (1. + x + y + z) * sin(PI*x) * cos(PI*y) * cos(PI*z);}
double f08(double x, double y, double z, double ) { return -3 * PI / (1. + x + y + z) * cos(PI*x) * cos(PI*y) * sin(PI*z);}
double f09(double x, double y, double z, double ) { return -(3 * PI / pow(1. + x + y + z, 2)) * sin(PI*x) * cos(PI*y) * cos(PI*z) - (3 * pow(PI, 2) / (1. + x + y + z)) * sin(PI*x) * sin(PI*y) * cos(PI*z);}
double f10(double x, double y, double z, double ) { return -(3 * PI / pow(1. + x + y + z, 2)) * sin(PI*x) * cos(PI*y) * cos(PI*z) - (3 * pow(PI, 2) / (1. + x + y + z)) * sin(PI*x) * cos(PI*y) * sin(PI*z);}
double f11(double x, double y, double z, double ) { return (3 * PI / pow(1. + x + y + z, 2)) * cos(PI*x) * cos(PI*y) * sin(PI*z) + (3 * pow(PI, 2) / (1. + x + y + z)) * sin(PI*x) * cos(PI*y) * sin(PI*z);}
double f12(double x, double y, double z, double ) { return (3 * PI / pow(1. + x + y + z, 2)) * cos(PI*x) * cos(PI*y) * sin(PI*z) + (3 * pow(PI, 2) / (1. + x + y + z)) * cos(PI*x) * sin(PI*y) * sin(PI*z);}
double f13(double x, double y, double z, double t) { return (x + z)/(pow(t, 3)*pow(x, 2)*y + pow(t, 3)*pow(x, 2)*z + pow(t, 3)*x*pow(y, 2) + 2*pow(t, 3)*x*y*z + pow(t, 3)*x*pow(z, 2) + pow(t, 3)*pow(y, 2)*z + pow(t, 3)*y*pow(z, 2) + pow(t, 2)*pow(x, 2) + 3*pow(t, 2)*x*y + 3*pow(t, 2)*x*z + pow(t, 2)*pow(y, 2) + 3*pow(t, 2)*y*z + pow(t, 2)*pow(z, 2) + 2*t*x + 2*t*y + 2*t*z + 1);}
double f14(double x, double y, double z, double t) { return pow(t, 3)*pow(x, 2)*y + pow(t, 3)*pow(x, 2)*z + pow(t, 3)*x*pow(y, 2) + 2*pow(t, 3)*x*y*z + pow(t, 3)*x*pow(z, 2) + pow(t, 3)*pow(y, 2)*z + pow(t, 3)*y*pow(z, 2) + pow(t, 2)*pow(x, 2) + 3*pow(t, 2)*x*y + 3*pow(t, 2)*x*z + pow(t, 2)*pow(y, 2) + 3*pow(t, 2)*y*z + pow(t, 2)*pow(z, 2) + 2*t*x + 2*t*y + 2*t*z + 1;}
double f15(double x, double y, double z, double ) { return 3.0*PI*sin(2*PI*x)*pow(sin(2*PI*z), 2)*cos(2*PI*x)*pow(cos(2*PI*y), 2);}
double f16(double x, double y, double z, double ) { return 3.0*PI*sin(2*PI*y)*pow(sin(2*PI*z), 2)*pow(cos(2*PI*x), 2)*cos(2*PI*y);}
double f17(double x, double y, double z, double ) { return 1.5*PI*pow(sin(2*PI*x), 2)*sin(2*PI*z)*pow(cos(2*PI*y), 2)*cos(2*PI*z) + 1.5*PI*pow(sin(2*PI*y), 2)*sin(2*PI*z)*pow(cos(2*PI*x), 2)*cos(2*PI*z);}
double f18(double x, double y, double z, double t) { return -0.5*sin(PI*x)*cos(t)*cos(PI*y)*cos(PI*z) + 1.5*pow(PI, 2)*sin(PI*x)*cos(t)*cos(PI*y)*cos(PI*z);}
double f19(double x, double y, double z, double t) { return -3.0*pow(PI, 2)*sin(PI*y)*cos(t)*cos(PI*x)*cos(PI*z) + sin(PI*y)*cos(t)*cos(PI*x)*cos(PI*z);}
double f20(double x, double y, double z, double t) { return -0.5*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y) + 1.5*pow(PI, 2)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y);}
double f21(double x, double y, double z, double t) { return -0.5*sin(t)*sin(PI*x)*cos(PI*y)*cos(PI*z) + 1.5*pow(PI, 2)*sin(t)*sin(PI*x)*cos(PI*y)*cos(PI*z);}
double f22(double x, double y, double z, double t) { return -3.0*pow(PI, 2)*sin(t)*sin(PI*y)*cos(PI*x)*cos(PI*z) + sin(t)*sin(PI*y)*cos(PI*x)*cos(PI*z);}
double f23(double x, double y, double z, double t) { return -0.5*sin(t)*sin(PI*z)*cos(PI*x)*cos(PI*y) + 1.5*pow(PI, 2)*sin(t)*sin(PI*z)*cos(PI*x)*cos(PI*y);}
double f24(double , double y, double , double t) { return -0.5*sin(t)*pow(sin(PI*y), 2) + 1.0*pow(PI, 2)*sin(t)*pow(sin(PI*y), 2) - 1.0*pow(PI, 2)*sin(t)*pow(cos(PI*y), 2);}
double f25(double , double , double z, double t) { return 2*pow(PI, 2)*pow(sin(PI*z), 2)*cos(t) - 2*pow(PI, 2)*cos(t)*pow(cos(PI*z), 2) + cos(t)*pow(cos(PI*z), 2);}
double f26(double x, double , double , double t) { return -1.0*pow(PI, 2)*sin(t)*pow(sin(PI*x), 2) - 0.5*sin(t)*pow(cos(PI*x), 2) + 1.0*pow(PI, 2)*sin(t)*pow(cos(PI*x), 2);}
double f27(double x, double y, double z, double t) { return 0.5*(0.25*sin(t)*sin(PI*x)*cos(t)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) - 0.25*sin(t)*pow(sin(PI*y), 2)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y))*sin(t)*pow(cos(PI*x), 2) + (-1.5*PI*sin(t)*sin(PI*x)*sin(PI*y)*cos(PI*z) - 0.5*sin(t)*pow(sin(PI*y), 3)*cos(t)*cos(PI*x)*cos(PI*z) + 0.5*sin(PI*x)*pow(cos(t), 2)*cos(PI*y)*pow(cos(PI*z), 3))*cos(t)*pow(cos(PI*z), 2) + 0.75*PI*pow(sin(t), 2)*sin(PI*x)*sin(PI*z)*pow(cos(PI*x), 2)*cos(PI*y) - 2.25*PI*pow(sin(t), 2)*pow(sin(PI*y), 2)*cos(PI*x)*cos(PI*y)*cos(PI*z) - 0.5*PI*sin(t)*sin(PI*x)*sin(PI*y)*cos(t)*pow(cos(PI*z), 3);}
double f28(double x, double y, double z, double t) { return 0.5*(-1.5*PI*sin(t)*sin(PI*x)*sin(PI*y)*cos(PI*z) - 0.5*sin(t)*pow(sin(PI*y), 3)*cos(t)*cos(PI*x)*cos(PI*z) + 0.5*sin(PI*x)*pow(cos(t), 2)*cos(PI*y)*pow(cos(PI*z), 3))*sin(t)*pow(sin(PI*y), 2) - 0.5*(1.5*PI*sin(t)*sin(PI*y)*sin(PI*z)*cos(PI*x) + 0.5*sin(t)*sin(PI*y)*cos(t)*pow(cos(PI*x), 3)*cos(PI*z) - 0.5*sin(PI*z)*pow(cos(t), 2)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2))*sin(t)*pow(cos(PI*x), 2) - 0.5*PI*pow(sin(t), 2)*sin(PI*x)*pow(sin(PI*y), 3)*cos(PI*z) - 0.5*PI*pow(sin(t), 2)*sin(PI*x)*sin(PI*y)*pow(cos(PI*y), 2)*cos(PI*z) - 0.5*PI*pow(sin(t), 2)*sin(PI*y)*sin(PI*z)*pow(cos(PI*x), 3) + 2.0*PI*sin(t)*pow(sin(PI*z), 2)*cos(t)*cos(PI*x)*cos(PI*y)*cos(PI*z) - 1.0*PI*sin(t)*cos(t)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 3);}
double f29(double x, double y, double z, double t) { return -0.5*(0.25*sin(t)*sin(PI*x)*cos(t)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) - 0.25*sin(t)*pow(sin(PI*y), 2)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y))*sin(t)*pow(sin(PI*y), 2) - (1.5*PI*sin(t)*sin(PI*y)*sin(PI*z)*cos(PI*x) + 0.5*sin(t)*sin(PI*y)*cos(t)*pow(cos(PI*x), 3)*cos(PI*z) - 0.5*sin(PI*z)*pow(cos(t), 2)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2))*cos(t)*pow(cos(PI*z), 2) - 1.0*PI*pow(sin(t), 2)*pow(sin(PI*x), 2)*cos(PI*x)*cos(PI*y)*cos(PI*z) + 0.25*PI*pow(sin(t), 2)*sin(PI*x)*pow(sin(PI*y), 2)*sin(PI*z)*cos(PI*y) - 0.25*PI*pow(sin(t), 2)*pow(cos(PI*x), 3)*cos(PI*y)*cos(PI*z) + 1.5*PI*sin(t)*sin(PI*y)*sin(PI*z)*cos(t)*cos(PI*x)*pow(cos(PI*z), 2);}
double f30(double x, double y, double z, double t) { return -0.5*(-0.25*pow(sin(t), 2)*sin(PI*x)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) + 0.25*pow(sin(t), 2)*pow(sin(PI*y), 2)*sin(PI*z)*cos(PI*x)*cos(PI*y))*sin(t)*pow(cos(PI*x), 2) - (0.5*pow(sin(t), 2)*pow(sin(PI*y), 3)*cos(PI*x)*cos(PI*z) - 0.5*sin(t)*sin(PI*x)*cos(t)*cos(PI*y)*pow(cos(PI*z), 3) - 1.5*PI*sin(PI*x)*sin(PI*y)*cos(t)*cos(PI*z))*cos(t)*pow(cos(PI*z), 2) - 0.75*PI*sin(t)*sin(PI*x)*sin(PI*z)*cos(t)*pow(cos(PI*x), 2)*cos(PI*y) + 2.25*PI*sin(t)*pow(sin(PI*y), 2)*cos(t)*cos(PI*x)*cos(PI*y)*cos(PI*z) + 0.5*PI*sin(PI*x)*sin(PI*y)*pow(cos(t), 2)*pow(cos(PI*z), 3);}
double f31(double x, double y, double z, double t) { return 0.5*(-0.5*pow(sin(t), 2)*sin(PI*y)*pow(cos(PI*x), 3)*cos(PI*z) + 0.5*sin(t)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2) + 1.5*PI*sin(PI*y)*sin(PI*z)*cos(t)*cos(PI*x))*sin(t)*pow(cos(PI*x), 2) - 0.5*(0.5*pow(sin(t), 2)*pow(sin(PI*y), 3)*cos(PI*x)*cos(PI*z) - 0.5*sin(t)*sin(PI*x)*cos(t)*cos(PI*y)*pow(cos(PI*z), 3) - 1.5*PI*sin(PI*x)*sin(PI*y)*cos(t)*cos(PI*z))*sin(t)*pow(sin(PI*y), 2) + 0.5*PI*sin(t)*sin(PI*x)*pow(sin(PI*y), 3)*cos(t)*cos(PI*z) + 0.5*PI*sin(t)*sin(PI*x)*sin(PI*y)*cos(t)*pow(cos(PI*y), 2)*cos(PI*z) + 0.5*PI*sin(t)*sin(PI*y)*sin(PI*z)*cos(t)*pow(cos(PI*x), 3) - 2.0*PI*pow(sin(PI*z), 2)*pow(cos(t), 2)*cos(PI*x)*cos(PI*y)*cos(PI*z) + 1.0*PI*pow(cos(t), 2)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 3);}
double f32(double x, double y, double z, double t) { return 0.5*(-0.25*pow(sin(t), 2)*sin(PI*x)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) + 0.25*pow(sin(t), 2)*pow(sin(PI*y), 2)*sin(PI*z)*cos(PI*x)*cos(PI*y))*sin(t)*pow(sin(PI*y), 2) + (-0.5*pow(sin(t), 2)*sin(PI*y)*pow(cos(PI*x), 3)*cos(PI*z) + 0.5*sin(t)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2) + 1.5*PI*sin(PI*y)*sin(PI*z)*cos(t)*cos(PI*x))*cos(t)*pow(cos(PI*z), 2) + 1.0*PI*sin(t)*pow(sin(PI*x), 2)*cos(t)*cos(PI*x)*cos(PI*y)*cos(PI*z) - 0.25*PI*sin(t)*sin(PI*x)*pow(sin(PI*y), 2)*sin(PI*z)*cos(t)*cos(PI*y) + 0.25*PI*sin(t)*cos(t)*pow(cos(PI*x), 3)*cos(PI*y)*cos(PI*z) - 1.5*PI*sin(PI*y)*sin(PI*z)*pow(cos(t), 2)*cos(PI*x)*pow(cos(PI*z), 2);}
double f33(double x, double y, double z, double t) { return 0.5*(-0.25*pow(sin(t), 2)*sin(PI*x)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) + 0.25*pow(sin(t), 2)*pow(sin(PI*y), 2)*sin(PI*z)*cos(PI*x)*cos(PI*y))*sin(t)*sin(PI*z)*cos(PI*x)*cos(PI*y) - 0.5*(0.25*sin(t)*sin(PI*x)*cos(t)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) - 0.25*sin(t)*pow(sin(PI*y), 2)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y))*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y) + (0.5*pow(sin(t), 2)*pow(sin(PI*y), 3)*cos(PI*x)*cos(PI*z) - 0.5*sin(t)*sin(PI*x)*cos(t)*cos(PI*y)*pow(cos(PI*z), 3) - 1.5*PI*sin(PI*x)*sin(PI*y)*cos(t)*cos(PI*z))*sin(t)*sin(PI*y)*cos(PI*x)*cos(PI*z) - (-1.5*PI*sin(t)*sin(PI*x)*sin(PI*y)*cos(PI*z) - 0.5*sin(t)*pow(sin(PI*y), 3)*cos(t)*cos(PI*x)*cos(PI*z) + 0.5*sin(PI*x)*pow(cos(t), 2)*cos(PI*y)*pow(cos(PI*z), 3))*sin(PI*y)*cos(t)*cos(PI*x)*cos(PI*z);}
double f34(double x, double y, double z, double t) { return -0.5*(-0.5*pow(sin(t), 2)*sin(PI*y)*pow(cos(PI*x), 3)*cos(PI*z) + 0.5*sin(t)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2) + 1.5*PI*sin(PI*y)*sin(PI*z)*cos(t)*cos(PI*x))*sin(t)*sin(PI*z)*cos(PI*x)*cos(PI*y) + 0.5*(0.5*pow(sin(t), 2)*pow(sin(PI*y), 3)*cos(PI*x)*cos(PI*z) - 0.5*sin(t)*sin(PI*x)*cos(t)*cos(PI*y)*pow(cos(PI*z), 3) - 1.5*PI*sin(PI*x)*sin(PI*y)*cos(t)*cos(PI*z))*sin(t)*sin(PI*x)*cos(PI*y)*cos(PI*z) - 0.5*(-1.5*PI*sin(t)*sin(PI*x)*sin(PI*y)*cos(PI*z) - 0.5*sin(t)*pow(sin(PI*y), 3)*cos(t)*cos(PI*x)*cos(PI*z) + 0.5*sin(PI*x)*pow(cos(t), 2)*cos(PI*y)*pow(cos(PI*z), 3))*sin(PI*x)*cos(t)*cos(PI*y)*cos(PI*z) + 0.5*(1.5*PI*sin(t)*sin(PI*y)*sin(PI*z)*cos(PI*x) + 0.5*sin(t)*sin(PI*y)*cos(t)*pow(cos(PI*x), 3)*cos(PI*z) - 0.5*sin(PI*z)*pow(cos(t), 2)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2))*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y);}
double f35(double x, double y, double z, double t) { return -0.5*(-0.25*pow(sin(t), 2)*sin(PI*x)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) + 0.25*pow(sin(t), 2)*pow(sin(PI*y), 2)*sin(PI*z)*cos(PI*x)*cos(PI*y))*sin(t)*sin(PI*x)*cos(PI*y)*cos(PI*z) + 0.5*(0.25*sin(t)*sin(PI*x)*cos(t)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) - 0.25*sin(t)*pow(sin(PI*y), 2)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y))*sin(PI*x)*cos(t)*cos(PI*y)*cos(PI*z) - (-0.5*pow(sin(t), 2)*sin(PI*y)*pow(cos(PI*x), 3)*cos(PI*z) + 0.5*sin(t)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2) + 1.5*PI*sin(PI*y)*sin(PI*z)*cos(t)*cos(PI*x))*sin(t)*sin(PI*y)*cos(PI*x)*cos(PI*z) + (1.5*PI*sin(t)*sin(PI*y)*sin(PI*z)*cos(PI*x) + 0.5*sin(t)*sin(PI*y)*cos(t)*pow(cos(PI*x), 3)*cos(PI*z) - 0.5*sin(PI*z)*pow(cos(t), 2)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2))*sin(PI*y)*cos(t)*cos(PI*x)*cos(PI*z);}
static constexpr double (*fs[])(double, double, double, double) = {f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22, f23, f24, f25, f26, f27, f28, f29, f30, f31, f32, f33, f34, f35};

static constexpr const char s01[] = "(-1.0 / 2.0) * (-2 * sqrt(25.0 + 4 * PI*PI) + 10.0) * exp(x * (-2 * sqrt(25.0 + 4 * PI*PI) + 10.0)) - 0.4 * PI*PI * exp(x * (-sqrt(25.0 + 4 * PI*PI) + 5.0)) * cos(2 * y * PI) + 0.1 * pow(-sqrt(25.0 + 4 * PI*PI) + 5.0, 2) * exp(x * (-sqrt(25.0 + 4 * PI*PI) + 5.0)) * cos(2 * y * PI)"; 
static constexpr const char s02[] = "0.2 * PI * (-sqrt(25.0 + 4 * PI*PI) + 5.0) * exp(x * (-sqrt(25.0 + 4 * PI*PI) + 5.0)) * sin(2 * y * PI) - 0.05 * pow(-sqrt(25.0 + 4 * PI*PI) + 5.0, 3) * exp(x * (-sqrt(25.0 + 4 * PI*PI) + 5.0)) * sin(2 * y * PI) / PI";
static constexpr const char s03[] = "(-1.0 / 2.0) * exp(x * (-2 * sqrt(25.0 + 4 * PI*PI) + 10.0)) - 2.0 * (-6538034.74494422 + 0.0134758939981709 * exp(4 * sqrt(25.0 + 4 * PI*PI))) / (-80.0 * exp(3 * sqrt(25.0 + 4 * PI*PI)) + 16.0 * sqrt(25.0 + 4 * PI*PI) * exp(3 * sqrt(25.0 + 4 * PI*PI))) - 1634508.68623606 * exp(-3.0 * sqrt(25.0 + 4 * PI*PI)) / (-10.0 + 2.0 * sqrt(25.0 + 4 * PI*PI)) + (-0.00673794699908547 * exp(sqrt(25.0 + 4 * PI*PI)) + 3269017.37247211 * exp(-3 * sqrt(25.0 + 4 * PI*PI))) / (-8 * sqrt(25.0 + 4 * PI*PI) + 40.0) + 0.00336897349954273 * exp(1.0 * sqrt(25.0 + 4 * PI*PI)) / (-10.0 + 2.0 * sqrt(25.0 + 4 * PI*PI))";
static constexpr const char s04[] = "cos(PI*x) * sin(PI*y) * sin(PI*z)";
static constexpr const char s05[] = "-2. * sin(PI*x) * cos(PI*y) * sin(PI*z)";
static constexpr const char s06[] = "sin(PI*x) * sin(PI*y) * cos(PI*z)";
static constexpr const char s07[] = "3 * PI / (1. + x + y + z) * sin(PI*x) * cos(PI*y) * cos(PI*z)";
static constexpr const char s08[] = "-3 * PI / (1. + x + y + z) * cos(PI*x) * cos(PI*y) * sin(PI*z)";
static constexpr const char s09[] = "-(3 * PI / pow(1. + x + y + z, 2)) * sin(PI*x) * cos(PI*y) * cos(PI*z) - (3 * pow(PI, 2) / (1. + x + y + z)) * sin(PI*x) * sin(PI*y) * cos(PI*z)";
static constexpr const char s10[] = "-(3 * PI / pow(1. + x + y + z, 2)) * sin(PI*x) * cos(PI*y) * cos(PI*z) - (3 * pow(PI, 2) / (1. + x + y + z)) * sin(PI*x) * cos(PI*y) * sin(PI*z)";
static constexpr const char s11[] = "(3 * PI / pow(1. + x + y + z, 2)) * cos(PI*x) * cos(PI*y) * sin(PI*z) + (3 * pow(PI, 2) / (1. + x + y + z)) * sin(PI*x) * cos(PI*y) * sin(PI*z)";
static constexpr const char s12[] = "(3 * PI / pow(1. + x + y + z, 2)) * cos(PI*x) * cos(PI*y) * sin(PI*z) + (3 * pow(PI, 2) / (1. + x + y + z)) * cos(PI*x) * sin(PI*y) * sin(PI*z)";
static constexpr const char s13[] = "(x + z)/(pow(t, 3)*pow(x, 2)*y + pow(t, 3)*pow(x, 2)*z + pow(t, 3)*x*pow(y, 2) + 2*pow(t, 3)*x*y*z + pow(t, 3)*x*pow(z, 2) + pow(t, 3)*pow(y, 2)*z + pow(t, 3)*y*pow(z, 2) + pow(t, 2)*pow(x, 2) + 3*pow(t, 2)*x*y + 3*pow(t, 2)*x*z + pow(t, 2)*pow(y, 2) + 3*pow(t, 2)*y*z + pow(t, 2)*pow(z, 2) + 2*t*x + 2*t*y + 2*t*z + 1)";
static constexpr const char s14[] = "pow(t, 3)*pow(x, 2)*y + pow(t, 3)*pow(x, 2)*z + pow(t, 3)*x*pow(y, 2) + 2*pow(t, 3)*x*y*z + pow(t, 3)*x*pow(z, 2) + pow(t, 3)*pow(y, 2)*z + pow(t, 3)*y*pow(z, 2) + pow(t, 2)*pow(x, 2) + 3*pow(t, 2)*x*y + 3*pow(t, 2)*x*z + pow(t, 2)*pow(y, 2) + 3*pow(t, 2)*y*z + pow(t, 2)*pow(z, 2) + 2*t*x + 2*t*y + 2*t*z + 1";
static constexpr const char s15[] = "3.0*PI*sin(2*PI*x)*pow(sin(2*PI*z), 2)*cos(2*PI*x)*pow(cos(2*PI*y), 2)";
static constexpr const char s16[] = "3.0*PI*sin(2*PI*y)*pow(sin(2*PI*z), 2)*pow(cos(2*PI*x), 2)*cos(2*PI*y)";
static constexpr const char s17[] = "1.5*PI*pow(sin(2*PI*x), 2)*sin(2*PI*z)*pow(cos(2*PI*y), 2)*cos(2*PI*z) + 1.5*PI*pow(sin(2*PI*y), 2)*sin(2*PI*z)*pow(cos(2*PI*x), 2)*cos(2*PI*z)";
static constexpr const char s18[] = "-0.5*sin(PI*x)*cos(t)*cos(PI*y)*cos(PI*z) + 1.5*pow(PI, 2)*sin(PI*x)*cos(t)*cos(PI*y)*cos(PI*z)";
static constexpr const char s19[] = "-3.0*pow(PI, 2)*sin(PI*y)*cos(t)*cos(PI*x)*cos(PI*z) + sin(PI*y)*cos(t)*cos(PI*x)*cos(PI*z)";
static constexpr const char s20[] = "-0.5*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y) + 1.5*pow(PI, 2)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y)";
static constexpr const char s21[] = "-0.5*sin(t)*sin(PI*x)*cos(PI*y)*cos(PI*z) + 1.5*pow(PI, 2)*sin(t)*sin(PI*x)*cos(PI*y)*cos(PI*z)";
static constexpr const char s22[] = "-3.0*pow(PI, 2)*sin(t)*sin(PI*y)*cos(PI*x)*cos(PI*z) + sin(t)*sin(PI*y)*cos(PI*x)*cos(PI*z)";
static constexpr const char s23[] = "-0.5*sin(t)*sin(PI*z)*cos(PI*x)*cos(PI*y) + 1.5*pow(PI, 2)*sin(t)*sin(PI*z)*cos(PI*x)*cos(PI*y)";
static constexpr const char s24[] = "-0.5*sin(t)*pow(sin(PI*y), 2) + 1.0*pow(PI, 2)*sin(t)*pow(sin(PI*y), 2) - 1.0*pow(PI, 2)*sin(t)*pow(cos(PI*y), 2)";
static constexpr const char s25[] = "2*pow(PI, 2)*pow(sin(PI*z), 2)*cos(t) - 2*pow(PI, 2)*cos(t)*pow(cos(PI*z), 2) + cos(t)*pow(cos(PI*z), 2)";
static constexpr const char s26[] = "-1.0*pow(PI, 2)*sin(t)*pow(sin(PI*x), 2) - 0.5*sin(t)*pow(cos(PI*x), 2) + 1.0*pow(PI, 2)*sin(t)*pow(cos(PI*x), 2)";
static constexpr const char s27[] = "0.5*(0.25*sin(t)*sin(PI*x)*cos(t)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) - 0.25*sin(t)*pow(sin(PI*y), 2)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y))*sin(t)*pow(cos(PI*x), 2) + (-1.5*PI*sin(t)*sin(PI*x)*sin(PI*y)*cos(PI*z) - 0.5*sin(t)*pow(sin(PI*y), 3)*cos(t)*cos(PI*x)*cos(PI*z) + 0.5*sin(PI*x)*pow(cos(t), 2)*cos(PI*y)*pow(cos(PI*z), 3))*cos(t)*pow(cos(PI*z), 2) + 0.75*PI*pow(sin(t), 2)*sin(PI*x)*sin(PI*z)*pow(cos(PI*x), 2)*cos(PI*y) - 2.25*PI*pow(sin(t), 2)*pow(sin(PI*y), 2)*cos(PI*x)*cos(PI*y)*cos(PI*z) - 0.5*PI*sin(t)*sin(PI*x)*sin(PI*y)*cos(t)*pow(cos(PI*z), 3)";
static constexpr const char s28[] = "0.5*(-1.5*PI*sin(t)*sin(PI*x)*sin(PI*y)*cos(PI*z) - 0.5*sin(t)*pow(sin(PI*y), 3)*cos(t)*cos(PI*x)*cos(PI*z) + 0.5*sin(PI*x)*pow(cos(t), 2)*cos(PI*y)*pow(cos(PI*z), 3))*sin(t)*pow(sin(PI*y), 2) - 0.5*(1.5*PI*sin(t)*sin(PI*y)*sin(PI*z)*cos(PI*x) + 0.5*sin(t)*sin(PI*y)*cos(t)*pow(cos(PI*x), 3)*cos(PI*z) - 0.5*sin(PI*z)*pow(cos(t), 2)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2))*sin(t)*pow(cos(PI*x), 2) - 0.5*PI*pow(sin(t), 2)*sin(PI*x)*pow(sin(PI*y), 3)*cos(PI*z) - 0.5*PI*pow(sin(t), 2)*sin(PI*x)*sin(PI*y)*pow(cos(PI*y), 2)*cos(PI*z) - 0.5*PI*pow(sin(t), 2)*sin(PI*y)*sin(PI*z)*pow(cos(PI*x), 3) + 2.0*PI*sin(t)*pow(sin(PI*z), 2)*cos(t)*cos(PI*x)*cos(PI*y)*cos(PI*z) - 1.0*PI*sin(t)*cos(t)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 3)";
static constexpr const char s29[] = "-0.5*(0.25*sin(t)*sin(PI*x)*cos(t)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) - 0.25*sin(t)*pow(sin(PI*y), 2)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y))*sin(t)*pow(sin(PI*y), 2) - (1.5*PI*sin(t)*sin(PI*y)*sin(PI*z)*cos(PI*x) + 0.5*sin(t)*sin(PI*y)*cos(t)*pow(cos(PI*x), 3)*cos(PI*z) - 0.5*sin(PI*z)*pow(cos(t), 2)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2))*cos(t)*pow(cos(PI*z), 2) - 1.0*PI*pow(sin(t), 2)*pow(sin(PI*x), 2)*cos(PI*x)*cos(PI*y)*cos(PI*z) + 0.25*PI*pow(sin(t), 2)*sin(PI*x)*pow(sin(PI*y), 2)*sin(PI*z)*cos(PI*y) - 0.25*PI*pow(sin(t), 2)*pow(cos(PI*x), 3)*cos(PI*y)*cos(PI*z) + 1.5*PI*sin(t)*sin(PI*y)*sin(PI*z)*cos(t)*cos(PI*x)*pow(cos(PI*z), 2)";
static constexpr const char s30[] = "-0.5*(-0.25*pow(sin(t), 2)*sin(PI*x)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) + 0.25*pow(sin(t), 2)*pow(sin(PI*y), 2)*sin(PI*z)*cos(PI*x)*cos(PI*y))*sin(t)*pow(cos(PI*x), 2) - (0.5*pow(sin(t), 2)*pow(sin(PI*y), 3)*cos(PI*x)*cos(PI*z) - 0.5*sin(t)*sin(PI*x)*cos(t)*cos(PI*y)*pow(cos(PI*z), 3) - 1.5*PI*sin(PI*x)*sin(PI*y)*cos(t)*cos(PI*z))*cos(t)*pow(cos(PI*z), 2) - 0.75*PI*sin(t)*sin(PI*x)*sin(PI*z)*cos(t)*pow(cos(PI*x), 2)*cos(PI*y) + 2.25*PI*sin(t)*pow(sin(PI*y), 2)*cos(t)*cos(PI*x)*cos(PI*y)*cos(PI*z) + 0.5*PI*sin(PI*x)*sin(PI*y)*pow(cos(t), 2)*pow(cos(PI*z), 3)";
static constexpr const char s31[] = "0.5*(-0.5*pow(sin(t), 2)*sin(PI*y)*pow(cos(PI*x), 3)*cos(PI*z) + 0.5*sin(t)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2) + 1.5*PI*sin(PI*y)*sin(PI*z)*cos(t)*cos(PI*x))*sin(t)*pow(cos(PI*x), 2) - 0.5*(0.5*pow(sin(t), 2)*pow(sin(PI*y), 3)*cos(PI*x)*cos(PI*z) - 0.5*sin(t)*sin(PI*x)*cos(t)*cos(PI*y)*pow(cos(PI*z), 3) - 1.5*PI*sin(PI*x)*sin(PI*y)*cos(t)*cos(PI*z))*sin(t)*pow(sin(PI*y), 2) + 0.5*PI*sin(t)*sin(PI*x)*pow(sin(PI*y), 3)*cos(t)*cos(PI*z) + 0.5*PI*sin(t)*sin(PI*x)*sin(PI*y)*cos(t)*pow(cos(PI*y), 2)*cos(PI*z) + 0.5*PI*sin(t)*sin(PI*y)*sin(PI*z)*cos(t)*pow(cos(PI*x), 3) - 2.0*PI*pow(sin(PI*z), 2)*pow(cos(t), 2)*cos(PI*x)*cos(PI*y)*cos(PI*z) + 1.0*PI*pow(cos(t), 2)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 3)";
static constexpr const char s32[] = "0.5*(-0.25*pow(sin(t), 2)*sin(PI*x)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) + 0.25*pow(sin(t), 2)*pow(sin(PI*y), 2)*sin(PI*z)*cos(PI*x)*cos(PI*y))*sin(t)*pow(sin(PI*y), 2) + (-0.5*pow(sin(t), 2)*sin(PI*y)*pow(cos(PI*x), 3)*cos(PI*z) + 0.5*sin(t)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2) + 1.5*PI*sin(PI*y)*sin(PI*z)*cos(t)*cos(PI*x))*cos(t)*pow(cos(PI*z), 2) + 1.0*PI*sin(t)*pow(sin(PI*x), 2)*cos(t)*cos(PI*x)*cos(PI*y)*cos(PI*z) - 0.25*PI*sin(t)*sin(PI*x)*pow(sin(PI*y), 2)*sin(PI*z)*cos(t)*cos(PI*y) + 0.25*PI*sin(t)*cos(t)*pow(cos(PI*x), 3)*cos(PI*y)*cos(PI*z) - 1.5*PI*sin(PI*y)*sin(PI*z)*pow(cos(t), 2)*cos(PI*x)*pow(cos(PI*z), 2)";
static constexpr const char s33[] = "0.5*(-0.25*pow(sin(t), 2)*sin(PI*x)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) + 0.25*pow(sin(t), 2)*pow(sin(PI*y), 2)*sin(PI*z)*cos(PI*x)*cos(PI*y))*sin(t)*sin(PI*z)*cos(PI*x)*cos(PI*y) - 0.5*(0.25*sin(t)*sin(PI*x)*cos(t)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) - 0.25*sin(t)*pow(sin(PI*y), 2)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y))*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y) + (0.5*pow(sin(t), 2)*pow(sin(PI*y), 3)*cos(PI*x)*cos(PI*z) - 0.5*sin(t)*sin(PI*x)*cos(t)*cos(PI*y)*pow(cos(PI*z), 3) - 1.5*PI*sin(PI*x)*sin(PI*y)*cos(t)*cos(PI*z))*sin(t)*sin(PI*y)*cos(PI*x)*cos(PI*z) - (-1.5*PI*sin(t)*sin(PI*x)*sin(PI*y)*cos(PI*z) - 0.5*sin(t)*pow(sin(PI*y), 3)*cos(t)*cos(PI*x)*cos(PI*z) + 0.5*sin(PI*x)*pow(cos(t), 2)*cos(PI*y)*pow(cos(PI*z), 3))*sin(PI*y)*cos(t)*cos(PI*x)*cos(PI*z)";
static constexpr const char s34[] = "-0.5*(-0.5*pow(sin(t), 2)*sin(PI*y)*pow(cos(PI*x), 3)*cos(PI*z) + 0.5*sin(t)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2) + 1.5*PI*sin(PI*y)*sin(PI*z)*cos(t)*cos(PI*x))*sin(t)*sin(PI*z)*cos(PI*x)*cos(PI*y) + 0.5*(0.5*pow(sin(t), 2)*pow(sin(PI*y), 3)*cos(PI*x)*cos(PI*z) - 0.5*sin(t)*sin(PI*x)*cos(t)*cos(PI*y)*pow(cos(PI*z), 3) - 1.5*PI*sin(PI*x)*sin(PI*y)*cos(t)*cos(PI*z))*sin(t)*sin(PI*x)*cos(PI*y)*cos(PI*z) - 0.5*(-1.5*PI*sin(t)*sin(PI*x)*sin(PI*y)*cos(PI*z) - 0.5*sin(t)*pow(sin(PI*y), 3)*cos(t)*cos(PI*x)*cos(PI*z) + 0.5*sin(PI*x)*pow(cos(t), 2)*cos(PI*y)*pow(cos(PI*z), 3))*sin(PI*x)*cos(t)*cos(PI*y)*cos(PI*z) + 0.5*(1.5*PI*sin(t)*sin(PI*y)*sin(PI*z)*cos(PI*x) + 0.5*sin(t)*sin(PI*y)*cos(t)*pow(cos(PI*x), 3)*cos(PI*z) - 0.5*sin(PI*z)*pow(cos(t), 2)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2))*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y)";
static constexpr const char s35[] = "-0.5*(-0.25*pow(sin(t), 2)*sin(PI*x)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) + 0.25*pow(sin(t), 2)*pow(sin(PI*y), 2)*sin(PI*z)*cos(PI*x)*cos(PI*y))*sin(t)*sin(PI*x)*cos(PI*y)*cos(PI*z) + 0.5*(0.25*sin(t)*sin(PI*x)*cos(t)*pow(cos(PI*x), 2)*cos(PI*y)*cos(PI*z) - 0.25*sin(t)*pow(sin(PI*y), 2)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y))*sin(PI*x)*cos(t)*cos(PI*y)*cos(PI*z) - (-0.5*pow(sin(t), 2)*sin(PI*y)*pow(cos(PI*x), 3)*cos(PI*z) + 0.5*sin(t)*sin(PI*z)*cos(t)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2) + 1.5*PI*sin(PI*y)*sin(PI*z)*cos(t)*cos(PI*x))*sin(t)*sin(PI*y)*cos(PI*x)*cos(PI*z) + (1.5*PI*sin(t)*sin(PI*y)*sin(PI*z)*cos(PI*x) + 0.5*sin(t)*sin(PI*y)*cos(t)*pow(cos(PI*x), 3)*cos(PI*z) - 0.5*sin(PI*z)*pow(cos(t), 2)*cos(PI*x)*cos(PI*y)*pow(cos(PI*z), 2))*sin(PI*y)*cos(t)*cos(PI*x)*cos(PI*z)";
static constexpr const char *ss[] = {s01, s02, s03, s04, s05, s06, s07, s08, s09, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s20, s21, s22, s23, s24, s25, s26, s27, s28, s29, s30, s31, s32, s33, s34, s35};
// NOLINTEND
// clang-format on
}  // namespace internal

TEST(ExpressionParser, Evaluation) {
  constexpr std::size_t k_num_pts_tests = 1000;
  constexpr std::size_t k_num_func_tests =
      sizeof(internal::ss) / sizeof(internal::ss[0]);

  for (std::size_t fid = 0; fid < k_num_func_tests; ++fid) {
    vutils::ExpressionParser<4> parser(internal::ss[fid], "x", "y", "z", "t");

    std::mt19937 gen(0);
    std::uniform_real_distribution<double> dist(-100.0, 100.0);

    for (std::size_t i = 0; i < k_num_pts_tests; ++i) {
      double data[4] = {dist(gen), dist(gen), dist(gen), dist(gen)};
      double eval = parser.evaluate(data);
      double refv = internal::fs[fid](data[0], data[1], data[2], data[3]);
      constexpr double rel_tol = 5e-14;
      const auto abs_tol = rel_tol * std::max(std::abs(eval), std::abs(refv));
      EXPECT_NEAR(eval, refv, abs_tol)
          << "\nPoint id: " + std::to_string(i) +
                 ". Function id: " + std::to_string(fid);
    }
  }
}

}  // namespace vmath
}  // namespace vulpes
