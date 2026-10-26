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

#ifndef VULPES_FE_DOF_POLICY_HPP_
#define VULPES_FE_DOF_POLICY_HPP_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/polynomials/polynomial.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/utils/vmath.hpp"
#include "vulpes/utils/vvutils.hpp"

namespace vulpes {
namespace fe {

/**
 * @brief Static class describing the template for a DoF policy
 *
 * A DoF policy is a static class that specify:
 * - buildDofSubdimEntity, describe how many dofs are associated to
 * sub-dimensional entities i.e. how many dofs for each vertices, edges, faces,
 * cell.
 * - dofsInteractionDistance, distance of interaction of dofs in different cells
 * e.g. 0 for CG, 1 for DG.
 */
template <std::size_t Dim, typename DofPolicy>
struct DofPolicyBase {
  explicit DofPolicyBase(std::size_t order) : m_order(order) {}

  /**
   * @brief Returns the number of dofs associated to each sub-dimensional
   * entity.
   */
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    return DofPolicy::buildDofSubdimEntity(order);
  }
  /**
   * @brief Returns the distance of interaction of dofs in different cells.
   */
  static constexpr bool dofsInteractionDistance() {
    return DofPolicy::dofsInteractionDistance();
  };

  template <typename MeshType>
  constexpr MeshType::index_t dofToCellDof(
      const MeshType& mesh,
      MeshType::index_t cell_id,
      MeshType::index_t owning_enty_id,
      MeshType::index_t enty_dim,
      MeshType::index_t enty_multiplicity) const {
    static_assert(Dim == MeshType::self_dim);
    return self().dofToCellDof(
        mesh, cell_id, owning_enty_id, enty_dim, enty_multiplicity);
  }

 protected:
  const auto& self() const { return static_cast<const DofPolicy&>(*this); }
  auto& self() { return static_cast<DofPolicy&>(*this); }
  /// @brief Polynomial order of the finite element space
  std::size_t m_order;
};

/**
 * DoF policy for continuous elements on Q (tensor) polynomial space
 * @see `DofPolicyBase`
 */
template <std::size_t Dim>
struct DofPolicyFeSpaceCQ : public DofPolicyBase<Dim, DofPolicyFeSpaceCQ<Dim>> {
  using ConvexCartIndexValue = uint16_t;
  using ConvexCartIndex = std::array<ConvexCartIndexValue, 1 << Dim>;

  explicit DofPolicyFeSpaceCQ(std::size_t order)
      : DofPolicyBase<Dim, DofPolicyFeSpaceCQ<Dim>>(order) {
    buildDofTable();
  }

  /**
   * @brief Returns the number of dofs associated to each sub-dimensional
   * entity.
   */
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs;
    ndofs[0] = 1;
    for (std::size_t d = 1; d < Dim + 1; ++d) {
      ndofs[d] = ndofs[d - 1] * (order - 1);
    }
    return ndofs;
  }
  /**
   * @brief Returns the distance of interaction of dofs in different cells.
   */
  inline static constexpr bool dofsInteractionDistance() { return false; };

  /**
   * @brief Given the convex combination of vertices of the hyper-cube
   * representing the local dof, return its local index.
   */
  size_t getLocalDof(const ConvexCartIndex& convex_id) const {
    // TODO: an unordered_map could be faster here?
    const auto it = std::lower_bound(m_dofs.begin(), m_dofs.end(), convex_id);
    assert((it != m_dofs.end()) && (*it == convex_id));
    const auto d = std::distance(m_dofs.begin(), it);
    return m_dofs_perm[d];
  }

  /**
   * @brief Returns the index of the dof in cell enumeration given geometrical
   * information.
   *
   * @param mesh Reference to the mesh
   * @param cell_id Global id of the cell
   * @param owning_enty_id Global id of the entity (vtx, face, ...) owning the
   * dof
   * @param enty_dim Dimension of the entity (0 for vtx, 1 for edge, ...)
   * @param enty_multiplicity Multiplicity of the dof on the entity (e.g. the
   * second dof on an edge has multiplicity 1)
   *
   * @return The index of the dof in cell enumeration
   *
   * @details We write each degree of freedom as a convex combination of the
   * vertices of the hyper-cube that define the cell. Then, recover the local id
   * of the dof by searching in a precomputed table.
   * E.g., for the faces, we recover the global vertices that define the face
   * and write it as a convex combination of them. In this way we have a unique
   * representation of the dof that does not depend on the frame of
   * reference. The global vtx id of the face are
   * `face_to_vtx_map[owning_enty_id_local]`. Their coefficient are
   * `m_face_dofs[enty_multiplicity]` (up to a rescaling factor, since the
   * rescaling is order^Dim and m_face_dofs are computed in 2D).
   * Then, we can write this convex combination with respect to the local
   * dofs of the cells since it has all the four vertices needed.
   * Thus we find which are the position of these four global vertices
   * in local enumeration (of the 8 vertices that define the cell),
   * so we can write the dof as a ConvexCartIndex
   *
   * @warning The convention for vertex numbering of the hexahedron in a cell
   * is:
   * (v0, v1, v5, v4)  Front
   * (v3, v2, v6, v7)  Back
   * (v0, v3, v7, v4)  Left
   * (v1, v2, v6, v5)  Right
   * (v0, v1, v2, v3)  Bottom
   * (v4, v5, v6, v7)  Top
   *
   *  y
   *  ^         z
   *  |        /
   *  | 7--------6
   *  | /|   /   /|
   *  |/ |  /   / |
   *  4--------5  |
   *  |  |/    |  |
   *  |  3-----|--2
   *  | /      | /
   *  |/       |/
   *  0--------1---->x
   *
   */
  template <typename MeshType>
  constexpr MeshType::index_t dofToCellDof(
      const MeshType& mesh,
      MeshType::index_t cell_id,
      MeshType::index_t owning_enty_id,
      MeshType::index_t enty_dim,
      MeshType::index_t enty_multiplicity) const {
    static_assert(Dim > 0 && Dim <= 3);
    using index_t = MeshType::index_t;
    index_t owning_enty_id_local = owning_enty_id;
    if constexpr (MeshType::parallel()) {
      owning_enty_id_local = mesh.globalToLocal(enty_dim).at(owning_enty_id);
    }
    if (enty_dim == 0) {
      const auto& cell_vtxs = mesh.getCellToVtxGlobalMap();
      ConvexCartIndex loc_vtx_id = {0};
      std::size_t lvid = 0;
      for (const auto& vtx_id : cell_vtxs[cell_id]) {
        if (vtx_id == owning_enty_id) {
          loc_vtx_id[lvid] = m_max_rescaling_dim;
          break;
        }
        lvid++;
      }
      const auto loc_id = getLocalDof(loc_vtx_id);
      return loc_id;
    } else if (enty_dim == 1) {
      if constexpr (Dim == 1) {
        assert(cell_id == owning_enty_id_local);
        return enty_multiplicity + 1;
      }
      using EdgeToVtxMapType = std::conditional_t<
          Dim == 2, typename MeshType::FacetToVtxMap,
          typename MeshType::EdgeToVtxMap>;
      const EdgeToVtxMapType* edge_to_vtx_map;
      if constexpr (Dim == 2) {
        edge_to_vtx_map = &mesh.getFacetToVtxGlobalMap();
      }
      if constexpr (Dim == 3) {
        edge_to_vtx_map = &mesh.getEdgeToVtxGlobalMap();
      }
      const auto cell_vtxs = mesh.getCellToVtxGlobalMap()[cell_id];
      const auto edge_vtxs = (*edge_to_vtx_map)[owning_enty_id_local];
      std::array<index_t, 2> loc_edge_vtx_id = {0};
      for (std::size_t i = 0; i < (1 << Dim); ++i) {
        loc_edge_vtx_id[0] += i * (edge_vtxs[0] == cell_vtxs[i]);
        loc_edge_vtx_id[1] += i * (edge_vtxs[1] == cell_vtxs[i]);
      }
      ConvexCartIndex loc_vtx_id = {0};
      assert(loc_edge_vtx_id[0] < index_t(loc_vtx_id.size()));
      assert(loc_edge_vtx_id[1] < index_t(loc_vtx_id.size()));
      loc_vtx_id[loc_edge_vtx_id[0]] = this->m_order - enty_multiplicity - 1;
      loc_vtx_id[loc_edge_vtx_id[1]] = enty_multiplicity + 1;
      loc_vtx_id[loc_edge_vtx_id[0]] *= m_max_rescaling_dim_1;
      loc_vtx_id[loc_edge_vtx_id[1]] *= m_max_rescaling_dim_1;
      const auto loc_id = getLocalDof(loc_vtx_id);
      return loc_id;
    } else if (enty_dim == 2) {
      if constexpr (Dim == 2) {
        return m_internal_dofs[enty_multiplicity];
      }
      if constexpr (Dim == 3) {
        // The idea here (like above) is the following.
        // I put this comment here since it is the most complex case but the
        // procedure generalizes to the other cases.
        // We recover the global vertices that define the face and write it
        // as a convex combination of them. In this way we have a unique
        // representation of the dof that does not depend on the frame of
        // reference. The global vtx id of the face are
        // `face_to_vtx_map[owning_enty_id_local]`. Their coefficient are
        // `m_face_dofs[enty_multiplicity]` (up to a rescaling factor, since the
        // rescaling is order^Dim and m_face_dofs are computed in 2D).
        // Then, we can write this convex combination with respect to the local
        // dofs of the cells since it has all the four vertices needed.
        // Thus we find which are the position of these four global vertices
        // in local enumeration (of the 8 vertices that define the cell),
        // so we can write the dof as a ConvexCartIndex
        std::array<ConvexCartIndexValue, 4> loc_face_vtx_id = {0};
        const auto& face_to_vtx_map = mesh.getFacetToVtxGlobalMap();
        const auto cell_vtxs = mesh.getCellToVtxGlobalMap()[cell_id];
        for (std::size_t i = 0; i < 8; ++i) {
          for (std::size_t j = 0; j < 4; ++j) {
            if (face_to_vtx_map[owning_enty_id_local][j] == cell_vtxs[i]) {
              loc_face_vtx_id[j] += i;
            }
          }
        }
        ConvexCartIndex loc_vtx_id = {0};
        for (std::size_t i = 0; i < 4; ++i) {
          loc_vtx_id[loc_face_vtx_id[i]] =
              m_face_dofs[enty_multiplicity][i] * this->m_order;
        }
        return getLocalDof(loc_vtx_id);
      }
    } else if (enty_dim == 3) {
      if constexpr (Dim == 3) {
        return m_internal_dofs[enty_multiplicity];
      }
    }
    throw std::logic_error("DofPolicy: invalid entity dimension");
  }

  void buildDofTable() {
    const auto n_pts = this->m_order + 1;
    // list the local dofs
    for (std::size_t j = 0; j < vmath::pow(n_pts, Dim); ++j) {
      // compute the cartesian index (x, y, z)
      std::array<std::size_t, Dim> cart_dof_id;
      std::size_t idx = j;
      for (std::size_t d = 0; d < Dim; ++d) {
        cart_dof_id[d] = idx % n_pts;
        idx /= n_pts;
      }
      // convert to convex combination of vertices
      ConvexCartIndex convx_cart_dof;
      convx_cart_dof.fill(1);
      // for each vertex of the hyper-cube
      for (std::size_t covx_id = 0; covx_id < (1 << Dim); ++covx_id) {
        for (std::size_t d = 0; d < Dim; ++d) {
          const auto i = (covx_id & (1 << d)) > 0;
          convx_cart_dof[covx_id] *=
              (i * cart_dof_id[d] + (1 - i) * (this->m_order - cart_dof_id[d]));
        }
      }
      // apply the permutation to go from the `covx_id` enumeration
      // to our enumeration.
      if constexpr (Dim == 2) {
        // covx_id    covx_id binary      our convention (the CCW)
        // 2-3        10-11               3-2
        // | |     =  |   |          =>   | |
        // 0-1        00-01               0-1
        std::swap(convx_cart_dof[2], convx_cart_dof[3]);
      } else if constexpr (Dim == 3) {
        //  y                  y                    y
        //  ^         z        ^         z          ^         z
        //  |        /         |        /           |        /
        //  |  6-------7       |  110----111        | 7--------6
        //  | /|   /   /|      | /|   /   /|        | /|   /   /|
        //  |/ |  /   / |      |/ |  /   / |        |/ |  /   / |
        //  2--------3  |      010----011  |        4--------5  |
        //  |  |/    |  |   =  |  |/    |  |    =>  |  |/    |  |
        //  |  4-----|--5      |  100---|101        |  3-----|--2
        //  | /      | /       | /      | /         | /      | /
        //  |/       |/        |/       |/          |/       |/
        //  0--------1---->x   000----001---->x     0--------1---->x
        //  0 1 2 3 4 5 6 7
        std::swap(convx_cart_dof[6], convx_cart_dof[7]);  // 0 1 2 3 4 5 7 6
        std::swap(convx_cart_dof[2], convx_cart_dof[4]);  // 0 1 4 3 2 5 6 7
        std::swap(convx_cart_dof[2], convx_cart_dof[3]);  // 0 1 3 4 2 5 6 7
        std::swap(convx_cart_dof[2], convx_cart_dof[5]);  // 0 1 5 4 2 3 7 6
      } else if constexpr (Dim > 3) {
        static_assert(Dim * 0 && "NotImplemented");
      }
      m_dofs.push_back(convx_cart_dof);
    }
    // sort the dofs to speed up search
    m_dofs_perm.resize(m_dofs.size());
    std::iota(m_dofs_perm.begin(), m_dofs_perm.end(), 0);
    std::sort(m_dofs_perm.begin(), m_dofs_perm.end(), [this](auto a, auto b) {
      return this->m_dofs[a] < this->m_dofs[b];
    });
    const auto dofs_perm = m_dofs_perm;
    const auto dofs = m_dofs;
    for (std::size_t i = 0; i < m_dofs_perm.size(); ++i) {
      m_dofs[i] = dofs[dofs_perm[i]];
    }

    m_max_rescaling_dim = vmath::pow(this->m_order, Dim);
    m_max_rescaling_dim_1 = vmath::pow(this->m_order, Dim - 1);

    // create a table for finding the local index of internal dofs
    // and facet dofs in 3D
    for (std::size_t i = 0; i < m_dofs.size(); ++i) {
      if ((*std::min_element(m_dofs[i].begin(), m_dofs[i].end())) > 0) {
        m_internal_dofs.push_back(m_dofs_perm[i]);
      }
    }

    if constexpr (Dim == 3) {
      for (std::size_t j = 0; j < vmath::pow(n_pts, Dim - 1); ++j) {
        // compute the cartesian index (x, y, z)
        std::array<std::size_t, Dim - 1> cart_dof_id;
        std::size_t idx = j;
        for (std::size_t d = 0; d < Dim - 1; ++d) {
          cart_dof_id[d] = idx % n_pts;
          idx /= n_pts;
        }
        // convert to convex combination of vertices
        ConvexCartFaceIndex convx_dof;
        convx_dof.fill(1);
        // for each vertex of the hyper-cube
        for (std::size_t covx_id = 0; covx_id < 4; ++covx_id) {
          for (std::size_t d = 0; d < Dim - 1; ++d) {
            const auto i = (covx_id & (1 << d)) > 0;
            convx_dof[covx_id] *=
                (i * cart_dof_id[d] +
                 (1 - i) * (this->m_order - cart_dof_id[d]));
          }
        }
        // fix the convex convention (use CCW, see above)
        std::swap(convx_dof[2], convx_dof[3]);
        if ((*std::min_element(convx_dof.begin(), convx_dof.end())) > 0) {
          m_face_dofs.push_back(convx_dof);
        }
      }
    }
  }

  ConvexCartIndexValue m_max_rescaling_dim;
  ConvexCartIndexValue m_max_rescaling_dim_1;
  // List of dofs in local cartesian enumeration, that is,
  // in convex combination of vertices of the hyper-cube.
  // The dofs are sorted lexicographycally.
  // The coordinates are rescaled by a factor order^Dim so
  // to be integers for any point with components of the type
  // q/order in [0, 1]^Dim
  std::vector<ConvexCartIndex> m_dofs = {};
  // inverse permutation vector to have lexicographycally sorted cartesian dofs
  std::vector<std::size_t> m_dofs_perm;
  // these dofs are internal so we can do whatever we want (as numbering goes)
  std::vector<std::size_t> m_internal_dofs;

  // convex index type for the dofs on a face
  using ConvexCartFaceIndex = std::array<ConvexCartIndexValue, 1 << (Dim - 1)>;
  // ordered list of dofs internal to a facet (all ids are greater than zero)
  std::vector<ConvexCartFaceIndex> m_face_dofs;
};

/**
 * DoF policy for continuous elements on P polynomial space
 *
 * @warning The simplex must follow the correct vertex convention
 * in the cell to vertex datastructure
 *
 * @see `DofPolicyBase`
 */
template <std::size_t Dim>
struct DofPolicyFeSpaceCP : public DofPolicyBase<Dim, DofPolicyFeSpaceCP<Dim>> {
  using CartDofIndexType = int8_t;
  explicit DofPolicyFeSpaceCP(std::size_t order)
      : DofPolicyBase<Dim, DofPolicyFeSpaceCP<Dim>>(order) {
    buildDofTable();
  }

  /**
   * @brief Returns the number of dofs associated to each sub-dimensional
   * entity.
   */
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs;
    ndofs[0] = 1;
    for (std::size_t d = 1; d < Dim + 1; ++d) {
      ndofs[d] = ndofs[d - 1] * (order - d) / d;
    }
    return ndofs;
  }

  /**
   * @brief Returns the distance of interaction of dofs in different cells.
   */
  inline static constexpr bool dofsInteractionDistance() { return false; };

  /**
   * @brief Returns the index of the dof in cell enumeration given geometrical
   * information.
   *
   * @param mesh Reference to the mesh
   * @param cell_id Global id of the cell
   * @param owning_enty_id Global id of the entity (vtx, face, ...) owning the
   * dof
   * @param enty_dim Dimension of the entity (0 for vtx, 1 for edge, ...)
   * @param enty_multiplicity Multiplicity of the dof on the entity (e.g. the
   * second dof on an edge has multiplicity 1)
   *
   * @return The index of the dof in cell enumeration
   *
   * @details We recover the (dim + 1) global vertices that define the element
   * and write it as a convex combination of them. In this way we have a unique
   * representation of the dof that does not depend on the frame of
   * reference.
   */
  template <typename MeshType>
  constexpr MeshType::index_t dofToCellDof(
      const MeshType& mesh,
      MeshType::index_t cell_id,
      MeshType::index_t owning_enty_id,
      MeshType::index_t enty_dim,
      MeshType::index_t enty_multiplicity) const {
    using index_t = MeshType::index_t;
    index_t owning_enty_id_local = owning_enty_id;
    if constexpr (MeshType::parallel()) {
      owning_enty_id_local = mesh.globalToLocal(enty_dim).at(owning_enty_id);
    }
    if (enty_dim == 0) {
      const auto& cell_vtxs = mesh.getCellToVtxGlobalMap();
      index_t loc_vtx_id = 0;
      for (const auto& vtx_id : cell_vtxs[cell_id]) {
        if (vtx_id == owning_enty_id) {
          break;
        }
        loc_vtx_id++;
      }
      std::array<CartDofIndexType, Dim + 1> cart_dof = {0};
      assert(loc_vtx_id < index_t(cart_dof.size()));
      cart_dof[loc_vtx_id] = this->m_order;
      const auto dof_it =
          std::lower_bound(m_dofs.begin(), m_dofs.end(), cart_dof);
      assert((dof_it < m_dofs.end()) && ((*dof_it) == cart_dof));
      const auto dist = std::distance(m_dofs.begin(), dof_it);
      return m_dofs_perm[dist];
    } else if (enty_dim == 1) {
      if constexpr (Dim == 1) {
        assert(cell_id == owning_enty_id_local);
        return enty_multiplicity + 1;
      }
      static_assert(Dim > 0 && Dim <= 3);
      using EdgeToVtxMapType = std::conditional_t<
          Dim == 2, typename MeshType::FacetToVtxMap,
          typename MeshType::EdgeToVtxMap>;
      const EdgeToVtxMapType* edge_to_vtx_map;
      if constexpr (Dim == 2) {
        edge_to_vtx_map = &mesh.getFacetToVtxGlobalMap();
      }
      if constexpr (Dim == 3) {
        edge_to_vtx_map = &mesh.getEdgeToVtxGlobalMap();
      }
      const auto cell_vtxs = mesh.getCellToVtxGlobalMap()[cell_id];
      std::array<index_t, 2> loc_edge_vtx_id = {0};
      for (std::size_t i = 0; i < Dim + 1; ++i) {
        const auto edge_vtxs = (*edge_to_vtx_map)[owning_enty_id_local];
        loc_edge_vtx_id[0] += i * (edge_vtxs[0] == cell_vtxs[i]);
        loc_edge_vtx_id[1] += i * (edge_vtxs[1] == cell_vtxs[i]);
      }
      std::array<CartDofIndexType, Dim + 1> cart_dof = {0};
      assert(loc_edge_vtx_id[0] < index_t(cart_dof.size()));
      assert(loc_edge_vtx_id[1] < index_t(cart_dof.size()));
      cart_dof[loc_edge_vtx_id[0]] = this->m_order - enty_multiplicity - 1;
      cart_dof[loc_edge_vtx_id[1]] = enty_multiplicity + 1;
      const auto dof_it =
          std::lower_bound(m_dofs.begin(), m_dofs.end(), cart_dof);
      assert((dof_it < m_dofs.end()) && ((*dof_it) == cart_dof));
      const auto dist = std::distance(m_dofs.begin(), dof_it);
      return m_dofs_perm[dist];
    } else if (enty_dim == 2) {
      std::array<index_t, 3> loc_face_vtx_id = {0};
      if constexpr (Dim == 2) {
        loc_face_vtx_id = {0, 1, 2};
      }
      if constexpr (Dim == 3) {
        const auto& face_to_vtx_map = mesh.getFacetToVtxGlobalMap();
        const auto cell_vtxs = mesh.getCellToVtxGlobalMap()[cell_id];
        for (std::size_t i = 0; i < Dim + 1; ++i) {
          for (std::size_t j = 0; j < 3; ++j) {
            loc_face_vtx_id[j] +=
                i * (face_to_vtx_map[owning_enty_id_local][j] == cell_vtxs[i]);
          }
        }
      }
      const auto cart_idx_xy =
          monomial::getMonomial2D<CartDofIndexType>(enty_multiplicity);
      std::array<CartDofIndexType, Dim + 1> cart_dof = {0};
      cart_dof[loc_face_vtx_id[1]] = cart_idx_xy[0] + 1;
      cart_dof[loc_face_vtx_id[2]] = cart_idx_xy[1] + 1;
      cart_dof[loc_face_vtx_id[0]] =
          this->m_order - 2 - cart_idx_xy[0] - cart_idx_xy[1];
      const auto dof_it =
          std::lower_bound(m_dofs.begin(), m_dofs.end(), cart_dof);
      assert((dof_it < m_dofs.end()) && ((*dof_it) == cart_dof));
      const auto dist = std::distance(m_dofs.begin(), dof_it);
      return m_dofs_perm[dist];
    } else if (enty_dim == 3) {
      if constexpr (Dim > 2) {
        const auto cart_idx_xyz =
            monomial::getMonomial3D<CartDofIndexType>(enty_multiplicity);
        std::array<CartDofIndexType, Dim + 1> cart_dof = {0};
        cart_dof[0] = this->m_order;
        for (std::size_t d = 0; d < 3; ++d) {
          cart_dof[d + 1] = cart_idx_xyz[d] + 1;
          cart_dof[0] -= cart_dof[d + 1];
        }
        const auto dof_it =
            std::lower_bound(m_dofs.begin(), m_dofs.end(), cart_dof);
        assert((dof_it < m_dofs.end()) && ((*dof_it) == cart_dof));
        const auto dist = std::distance(m_dofs.begin(), dof_it);
        return m_dofs_perm[dist];
      }
    }
    throw std::logic_error("DofPolicy: invalid entity dimension");
  }

  /**
   * @brief Build the table of dofs in cartesian enumeration
   */
  void buildDofTable() {
    const auto n_pts = this->m_order + 1;
    for (std::size_t j = 0; j < vmath::pow(n_pts, Dim); ++j) {
      std::array<CartDofIndexType, Dim + 1> cart_dof_id;
      std::size_t idx = j;
      std::size_t idx_sum = 0;
      for (std::size_t d = 0; d < Dim; ++d) {
        const auto idx_d = idx % n_pts;
        idx_sum += idx_d;
        cart_dof_id[d + 1] = idx_d;
        idx /= n_pts;
      }
      if (idx_sum > this->m_order) {
        continue;
      }
      cart_dof_id[0] = this->m_order - idx_sum;
      m_dofs.push_back(cart_dof_id);
    }
    m_dofs_perm.resize(m_dofs.size());
    std::iota(m_dofs_perm.begin(), m_dofs_perm.end(), 0);
    std::sort(m_dofs_perm.begin(), m_dofs_perm.end(), [this](auto a, auto b) {
      return this->m_dofs[a] < this->m_dofs[b];
    });
    const auto dofs_perm = m_dofs_perm;
    const auto dofs = m_dofs;
    for (std::size_t i = 0; i < m_dofs_perm.size(); ++i) {
      m_dofs[i] = dofs[dofs_perm[i]];
    }
  }

  // list of dofs in local cartesian enumeration
  // that is in convex combination of vertices of the simplex
  // the dofs are sorted
  std::vector<std::array<CartDofIndexType, Dim + 1>> m_dofs;
  // inverse permutation vector to have lexicographycally sorted cartesian dofs
  std::vector<std::size_t> m_dofs_perm;
};

/**
 * DoF policy for discontinuous elements on Q polynomial space
 * @see `DofPolicyBase`
 */
template <std::size_t Dim>
struct DofPolicyFeSpaceDQ : public DofPolicyBase<Dim, DofPolicyFeSpaceDQ<Dim>> {
  explicit DofPolicyFeSpaceDQ(std::size_t order)
      : DofPolicyBase<Dim, DofPolicyFeSpaceDQ<Dim>>(order) {}
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs = {0};
    ndofs[Dim] = vmath::pow(order + 1, Dim);
    return ndofs;
  }
  inline static constexpr bool dofsInteractionDistance() { return true; };

  template <typename MeshType>
  constexpr MeshType::index_t dofToCellDof(
#ifndef NDEBUG
      const MeshType& mesh,
      MeshType::index_t cell_id,
      MeshType::index_t owning_enty_id,
      MeshType::index_t enty_dim,
#else
      const MeshType&,
      MeshType::index_t,
      MeshType::index_t,
      MeshType::index_t,
#endif
      MeshType::index_t enty_multiplicity) const {
    assert(enty_dim == Dim);
#ifndef NDEBUG
    if constexpr (MeshType::parallel()) {
      owning_enty_id = mesh.globalToLocal(enty_dim).at(owning_enty_id);
    }
    assert(cell_id == owning_enty_id);
#endif

    return enty_multiplicity;
  }
};

/**
 * DoF policy for discontinuous elements on P polynomial space
 * @see `DofPolicyBase`
 */
template <std::size_t Dim>
struct DofPolicyFeSpaceDP : public DofPolicyBase<Dim, DofPolicyFeSpaceDP<Dim>> {
  explicit DofPolicyFeSpaceDP(std::size_t order)
      : DofPolicyBase<Dim, DofPolicyFeSpaceDP<Dim>>(order) {}
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs = {0};
    ndofs[Dim] = vmath::binomial(order + Dim, Dim);
    return ndofs;
  }
  inline static constexpr bool dofsInteractionDistance() { return true; };

  template <typename MeshType>
  constexpr MeshType::index_t dofToCellDof(
#ifndef NDEBUG
      const MeshType& mesh,
      MeshType::index_t cell_id,
      MeshType::index_t owning_enty_id,
      MeshType::index_t enty_dim,
#else
      const MeshType&,
      MeshType::index_t,
      MeshType::index_t,
      MeshType::index_t,
#endif
      MeshType::index_t enty_multiplicity) const {
    assert(enty_dim == Dim);
#ifndef NDEBUG
    if constexpr (MeshType::parallel()) {
      owning_enty_id = mesh.globalToLocal(enty_dim).at(owning_enty_id);
    }
    assert(cell_id == owning_enty_id);
#endif
    return enty_multiplicity;
  }
};

/**
 * DoF policy for VEM space
 * @see `DofPolicyBase`
 */
template <std::size_t Dim>
struct DofPolicyFeSpaceVEM
    : public DofPolicyBase<Dim, DofPolicyFeSpaceVEM<Dim>> {
  explicit DofPolicyFeSpaceVEM(std::size_t order)
      : DofPolicyBase<Dim, DofPolicyFeSpaceVEM<Dim>>(order) {}
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    assert(order > 0);
    std::array<std::size_t, Dim + 1> ndofs;
    using IndexType = decltype(order);
    if constexpr (Dim == 1) {
      ndofs[0] = 1;
      ndofs[1] = order > 1 ? (order - 2) : 0;
    } else if constexpr (Dim == 2) {
      ndofs[0] = 1;
      ndofs[1] = order > 1 ? (order - 2) : 0;
      ndofs[2] =
          order > 1 ? vmath::binomial(order, static_cast<IndexType>(2)) : 0;
    } else if constexpr (Dim == 3) {
      ndofs[0] = 1;
      ndofs[1] = order > 1 ? (order - 2) : 0;
      ndofs[2] =
          order > 1 ? vmath::binomial(order, static_cast<IndexType>(2)) : 0;
      ndofs[3] =
          order > 1 ? vmath::binomial(order + 1, static_cast<IndexType>(3)) : 0;
    } else {
      static_assert(Dim * 0 && "Not implemented");
    }
    return ndofs;
  }
  inline static constexpr bool dofsInteractionDistance() { return false; };

  template <typename MeshType>
  constexpr MeshType::index_t dofToCellDof(
      const MeshType& mesh,
      MeshType::index_t cell_id,
      MeshType::index_t owning_enty_id,
      MeshType::index_t enty_dim,
      MeshType::index_t enty_multiplicity) const {
    using index_t = MeshType::index_t;
    static_assert(Dim > 1);  // if dim == 1, use standard elements
    if (enty_dim == 0) {
      const auto& cell_vtxs = mesh.getCellToVtxGlobalMap();
      const auto vtx_it = std::find(
          cell_vtxs[cell_id].begin(), cell_vtxs[cell_id].end(), owning_enty_id);
      assert(vtx_it != cell_vtxs[cell_id].end());
      // local vertex id
      return std::distance(cell_vtxs[cell_id].begin(), vtx_it);
    } else if (enty_dim == 1) {
      const auto n_verts = mesh.getCellToVtxGlobalMap()[cell_id].size();
      const auto edge_mult = this->m_order - 1;
      index_t loc_edge_id = -1;
      if constexpr (Dim == 2) {
        const auto cell_facets = mesh.getCellToFacetGlobalMap()[cell_id];
        const auto edge_it =
            std::find(cell_facets.begin(), cell_facets.end(), owning_enty_id);
        assert(edge_it != cell_facets.end());
        loc_edge_id = std::distance(cell_facets.begin(), edge_it);
      }
      if constexpr (Dim == 3) {
        const auto cell_edges = mesh.getCellToEdgeGlobalMap()[cell_id];
        const auto edge_it =
            std::find(cell_edges.begin(), cell_edges.end(), owning_enty_id);
        assert(edge_it != cell_edges.end());
        loc_edge_id = std::distance(cell_edges.begin(), edge_it);
      }
      return n_verts + loc_edge_id * edge_mult + enty_multiplicity;
    } else if (enty_dim == 2) {
      const index_t n_verts = mesh.getCellToVtxGlobalMap()[cell_id].size();
      const index_t edge_mult = this->m_order - 1;
      const index_t n_edges = mesh.getCellToEdgeGlobalMap()[cell_id].size();
      if constexpr (Dim == 2) {
        assert(cell_id == owning_enty_id);
        return n_verts + edge_mult * n_edges + enty_multiplicity;
      }
      if constexpr (Dim == 3) {
        const auto cell_facets = mesh.getCellToFacetGlobalMap()[cell_id];
        const auto face_it =
            std::find(cell_facets.begin(), cell_facets.end(), owning_enty_id);
        assert(face_it != cell_facets.end());
        const index_t loc_face_id = std::distance(cell_facets.begin(), face_it);
        const index_t face_mult = this->m_order * (this->m_order - 1) / 2;
        return n_verts + edge_mult * n_edges + enty_multiplicity +
               loc_face_id * face_mult + enty_multiplicity;
      }
    } else if (enty_dim == 3) {
      assert(cell_id == owning_enty_id);
      const index_t n_verts = mesh.getCellToVtxGlobalMap()[cell_id].size();
      const index_t edge_mult = this->m_order - 1;
      const index_t n_edges = mesh.getCellToEdgeGlobalMap()[cell_id].size();
      const index_t face_mult = this->m_order * (this->m_order - 1) / 2;
      const index_t n_faces = mesh.getCellToFacetGlobalMap()[cell_id].size();
      return n_verts + edge_mult * n_edges + face_mult * n_faces +
             enty_multiplicity;
    }
    throw std::logic_error("DofPolicy: invalid entity dimension");
  }
};

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_DOF_POLICY_HPP_
