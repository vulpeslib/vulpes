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

#ifndef VULPES_FE_FE_SPACE_HPP_
#define VULPES_FE_FE_SPACE_HPP_

#include <cstddef>
#include <vector>

#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/polynomials/polynomial.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace fe {

template <typename DataType, std::size_t Dim>
using Point = geometry::Point<DataType, Dim>;

//////////////////////////////////////////////////////////////////////////////

enum ShapeKind { Scalar, Grad, Hessian };
constexpr std::size_t k_num_shape_kinds = 3;

//////////////////////////////////////////////////////////////////////////////

// template policy for dof distribution
// must specify
// - buildDofSubdimEntity:
//    describe how many dofs are associated to sub-dimensional entities
//    i.e. how many for vertices, edges, faces, cell
// - computeNumDofs
//    total number of dofs per cell
// - dofsInteractionDistance
//    distance of interaction of dofs in different cells
//    e.g. 0 for CG, 1 for DG

// Continuous elements on Q space
template <std::size_t Dim>
struct DofPolicyFeSpaceCQ {
  static inline constexpr bool need_cell = false;

  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs;
    ndofs[0] = 1;
    for (std::size_t d = 1; d < Dim + 1; ++d) {
      ndofs[d] = ndofs[d - 1] * (order - 1);
    }
    return ndofs;
  }
  static std::size_t computeNumDofs(std::size_t order) {
    return vmath::pow(order + 1, Dim);
  }
  static constexpr bool dofsInteractionDistance() { return false; };
};

// Continuous elements on P space
template <std::size_t Dim>
struct DofPolicyFeSpaceCP {
  static inline constexpr bool need_cell = false;

  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs;
    ndofs[0] = 1;
    for (std::size_t d = 1; d < Dim + 1; ++d) {
      ndofs[d] = ndofs[d - 1] * (order - 1) / d;
    }
    return ndofs;
  }
  static std::size_t computeNumDofs(std::size_t order) {
    std::size_t res = 1;
    for (std::size_t d = 1; d < Dim + 1; ++d) {
      res *= (order + 1) / d;
    }
    return res;
  }
  static constexpr bool dofsInteractionDistance() { return false; };
};

// Discontinuous elements on Q space
template <std::size_t Dim>
struct DofPolicyFeSpaceDQ {
  static inline constexpr bool need_cell = false;

  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs;
    ndofs[Dim] = vmath::pow(order + 1, Dim);
    return ndofs;
  }
  static std::size_t computeNumDofs(std::size_t order) {
    return vmath::pow(order + 1, Dim);
  }
  static constexpr bool dofsInteractionDistance() { return true; };
};

// Discontinuous elements on P space
template <std::size_t Dim>
struct DofPolicyFeSpaceDP {
  static inline constexpr bool need_cell = false;

  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs;
    ndofs[Dim] = 1;
    for (std::size_t d = 1; d < Dim + 1; ++d) {
      ndofs[Dim] *= (order + 1) / d;
    }
    return ndofs;
  }
  static std::size_t computeNumDofs(std::size_t order) {
    std::size_t res = 1;
    for (std::size_t d = 1; d < Dim + 1; ++d) {
      res *= (order + 1) / d;
    }
    return res;
  }
  static constexpr bool dofsInteractionDistance() { return true; };
};

// VEM space
template <std::size_t Dim>
struct DofPolicyFeSpaceVEM {
  static inline constexpr bool need_cell = true;

  template <typename MeshType>
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order, const MeshType& mesh, MeshType::index_t cell_id) {
    assert(order > 0);
    std::array<std::size_t, Dim + 1> ndofs;
    if constexpr (Dim == 1) {
      ndofs[0] = 2;
      ndofs[1] = (order > 1) * (order - 2);
    } else if constexpr (Dim == 2) {
      const auto n_vtxs = mesh.getCellToVtxMap()[cell_id].size();
      ndofs[0] = n_vtxs;
      ndofs[1] = (n_vtxs - 1) * (order - 1);
      ndofs[2] = (order > 1) * (order - 2);
    } else if constexpr (Dim == 3) {
      const auto n_vtxs = mesh.getCellToVtxMap()[cell_id].size();
      const auto n_edges = mesh.getCellToEdgeMap()[cell_id].size();
      const auto n_faces = mesh.getCellToFacetMap()[cell_id].size();
      ndofs[0] = n_vtxs;
      ndofs[1] = n_edges * (order - 1);
      ndofs[2] = n_faces * (order > 1) * (order - 2);
      ndofs[3] = (order > 1) * (order - 2);
    } else {
      static_assert(Dim * 0 && "Not implemented");
    }
    return ndofs;
  }
  template <typename MeshType>
  static std::size_t computeNumDofs(std::size_t order, const MeshType& mesh,
                                    MeshType::index_t cell_id) {
    assert(order > 0);
    if constexpr (Dim == 1) {
      return order + 1;
    } else if constexpr (Dim == 2) {
      const auto n_vtxs = mesh.getCellToVtxMap()[cell_id].size();
      return n_vtxs * order + (order > 1) * (order - 2);
    } else if constexpr (Dim == 3) {
      const auto n_vtxs = mesh.getCellToVtxMap()[cell_id].size();
      const auto n_edges = mesh.getCellToEdgeMap()[cell_id].size();
      const auto n_faces = mesh.getCellToFacetMap()[cell_id].size();
      return n_vtxs + n_edges * (order - 1) +
             (n_faces + 1) * (order > 1) * (order - 2);
    } else {
      static_assert(Dim * 0 && "Not implemented");
    }
  }
  static constexpr bool dofsInteractionDistance() { return false; };
};

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename FloatType, typename DofPolicy,
          typename FeSpace>
class FeSpaceBase {
 public:
  static constexpr std::size_t dim = Dim;
  using real_t = FloatType;

  FeSpaceBase(std::size_t order) : m_order(order) {
    if constexpr (!DofPolicy::need_cell) {
      m_num_dofs = DofPolicy::computeNumDofs(order);
      m_dofs_for_subdim_entity = DofPolicy::buildDofSubdimEntity(order);
    }
  }

  template <typename Polynomial>
  const polynomial::PolynomialBase<FloatType, Dim, Polynomial>& getBasisFunc(
      std::size_t index) const {
    return self()->getBasisFunc(index);
  }

  // constraint on cell shape (simplex, tensor, general)
  static constexpr std::size_t cellConstraint() {
    return FeSpace::cellConstraint();
  };

  std::size_t getNumDofs() const {
    if constexpr (DofPolicy::need_cell) {
      // TODO
      assert(false && "NotImplemented");
    } else {
      return m_num_dofs;
    }
  };
  std::size_t getNumDofsForSubdimEntity(std::size_t dim) const {
    if constexpr (DofPolicy::need_cell) {
      // TODO
      assert(false && "NotImplemented");
    } else {
      return m_dofs_for_subdim_entity[dim];
    }
  }

  // cell distance (on the dual graph) up to which compute dof interaction
  // e.g. in the continuous FE is 0 b.c. a dof belongs to all the cells
  //      in the discontinous case is 1 b.c. each dof belongs to one cell and
  //      there are the coupling terms to take into consideration
  static constexpr bool dofsInteractionDistance() {
    return DofPolicy::dofsInteractionDistance();
  };

 protected:
  FeSpace* self() { return static_cast<FeSpace*>(this); }
  const FeSpace* self() const { return static_cast<const FeSpace*>(this); }

  const std::size_t m_order;
  std::size_t m_num_dofs;
  std::array<std::size_t, Dim + 1> m_dofs_for_subdim_entity;
};

//////////////////////////////////////////////////////////////////////////////

namespace internal {
inline double conditionNumber(const Eigen::MatrixXd& A) {
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(A);
  const auto& singularValues = svd.singularValues();
  const double condNum =
      singularValues(0) / singularValues(singularValues.size() - 1);
  return condNum;
}

template <typename FloatType, std::size_t Dim>
Eigen::Matrix<FloatType, -1, -1> buildVandermonde(
    const std::vector<Point<FloatType, Dim>>& points) {
  const auto n = points.size();

  Eigen::Matrix<FloatType, -1, -1> V = decltype(V)::Ones(n, n);
  for (std::size_t p = 0; p < n; ++p) {
    const auto& point = points[p];
    for (std::size_t l = 1; l < n; ++l) {
      const auto i = vulpes::monomial::getMonomial<Dim, std::size_t>(l);
      for (std::size_t d = 0; d < Dim; ++d) {
        V(p, l) *= vmath::pow(point[d], i[d]);
      }
    }
  }

  return V;
}

template <typename FloatType>
Eigen::Matrix<FloatType, -1, -1> computeInverse(
    const Eigen::Matrix<FloatType, -1, -1>& matrix) {
  using MatrixType = Eigen::Matrix<FloatType, -1, -1>;
  // if we have exact rational representation, minimize number of operations
  if constexpr (std::is_same_v<FloatType, mpq_class>) {
    Eigen::PartialPivLU<MatrixType> lu_decomp(matrix);
    return lu_decomp.inverse();
  } else {
    Eigen::FullPivLU<MatrixType> lu_decomp(matrix);
    return lu_decomp.inverse();
  }
}

template <typename FloatType, std::size_t Dim>
Eigen::Matrix<FloatType, -1, -1> computeLagrangianPolyCoef(
    const std::vector<Point<FloatType, Dim>>& points) {
  const auto V = buildVandermonde<FloatType, Dim>(points);
  return computeInverse(V);
}

}  // namespace internal

// template <std::size_t Dim, typename FloatType>
// class FeSpaceCQ
//     : public FeSpaceBase<Dim, FloatType, FeSpaceCQ<Dim, FloatType>> {
//  public:
//   using FeSpaceBase<Dim, FloatType, FeSpaceCQ<Dim, FloatType>>::FeSpaceBase;

//   static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
//       std::size_t order) {
//     std::array<std::size_t, Dim + 1> ndofs;
//     ndofs[0] = 1;
//     for (std::size_t d = 1; d < Dim + 1; ++d) {
//       ndofs[d] = ndofs[d - 1] * (order - 1);
//     }
//     return ndofs;
//   }
//   static std::size_t computeNumDofs(std::size_t order) {
//     return vmath::upow(order + 1, Dim);
//   }
//   static std::size_t computeNumGeoDofs(std::size_t order) {
//     return vmath::upow(order + 1, Dim);
//   }
//   static constexpr bool dofsInteractionDistance() { return false; };
// };

// template <std::size_t Dim, typename FloatType>
// class FeSpaceCP
//     : public FeSpaceBase<Dim, FloatType, FeSpaceCQ<Dim, FloatType>> {
//  public:
//   using FeSpaceBase<Dim, FloatType, FeSpaceCQ<Dim, FloatType>>::FeSpaceBase;

//   static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
//       std::size_t order) {
//     std::array<std::size_t, Dim + 1> ndofs;
//     ndofs[0] = 1;
//     for (std::size_t d = 1; d < Dim + 1; ++d) {
//       ndofs[d] = ndofs[d - 1] * (order - 1) / d;
//     }
//     return ndofs;
//   }
//   static std::size_t computeNumDofs(std::size_t order) {
//     std::size_t res = 1;
//     for (std::size_t d = 1; d < Dim + 1; ++d) {
//       res *= (order + 1) / d;
//     }
//     return res;
//   }
//   static std::size_t computeNumGeoDofs(std::size_t order) {
//     return FeSpaceCQ<Dim, FloatType>::computeNumDofs(order);
//   }
//   static constexpr bool dofsInteractionDistance() { return false; };
// };

// template <std::size_t Dim, typename FloatType>
// class FeSpaceDQ
//     : public FeSpaceBase<Dim, FloatType, FeSpaceDQ<Dim, FloatType>> {
//  public:
//   using FeSpaceBase<Dim, FloatType, FeSpaceDQ<Dim, FloatType>>::FeSpaceBase;

//   static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
//       std::size_t order) {
//     std::array<std::size_t, Dim + 1> ndofs;
//     ndofs[Dim] = vmath::upow(order + 1, Dim);
//     return ndofs;
//   }
//   static std::size_t computeNumDofs(std::size_t order) {
//     return vmath::upow(order + 1, Dim);
//   }
//   static std::size_t computeNumGeoDofs(std::size_t order) {
//     return vmath::upow(order + 1, Dim);
//   }
//   static constexpr bool dofsInteractionDistance() { return true; };
// };

// template <std::size_t Dim, typename FloatType>
// class FeSpaceDModal
//     : public FeSpaceBase<Dim, FloatType, FeSpaceDModal<Dim, FloatType>> {
//  public:
//   using FeSpaceBase<Dim, FloatType, FeSpaceDModal<Dim,
//   FloatType>>::FeSpaceBase;

//   static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
//       std::size_t order) {
//     std::array<std::size_t, Dim + 1> ndofs;
//     ndofs[Dim] = vmath::upow(order + 1, Dim);
//     return ndofs;
//   }
//   static std::size_t computeNumDofs(std::size_t order) {
//     return vmath::upow(order + 1, Dim);
//   }
//   static std::size_t computeNumGeoDofs(std::size_t order) {
//     return vmath::upow(order + 1, Dim);
//   }
//   static constexpr bool dofsInteractionDistance() { return true; };
// };

// template <std::size_t Dim, typename FloatType>
// class FeSpaceVem : FeSpaceBase<Dim, FloatType, FeSpaceVem> {
//  public:
//   using FeSpaceBase<Dim, FloatType, FeSpaceVem>::FeSpaceBase;

//   static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
//       std::size_t order) {
//     std::array<std::size_t, Dim + 1> ndofs;
//     ndofs[0] = 1;
//     for (std::size_t d = 1; d < Dim + 1; ++d) {
//       ndofs[d] = ndofs[d - 1] * (order - 1);
//     }
//     return ndofs;
//   }
// };

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_SPACE_HPP_
