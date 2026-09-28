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

#include "vulpes/quadrature/qlibrary.hpp"

#include <map>

namespace vulpes {
namespace qrule {

template class QuadratureLibrary<1, double>;
template class QuadratureLibrary<2, double>;
template class QuadratureLibrary<3, double>;
template class QuadratureLibrary<1, mpf_class>;
template class QuadratureLibrary<2, mpf_class>;
template class QuadratureLibrary<3, mpf_class>;
}  // namespace qrule
}  // namespace vulpes
