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

// Author: Nicola De March <nicola.demarch@polimi.it>

// ========== AGGLOMERATION OF A 2D OR 3D MESH ==========
// Reads a 2D mesh (.vtu/.vtk, polygons) or a 3D mesh (.vtu, tetrahedra or
// polyhedra), agglomerates its cells and writes the agglomerated mesh. All the
// options are read from a JSON file:
//
//   {
//     "dim": 3,                       // 2 | 3 (default 3)
//     "input_mesh":  "meshes/Brains/Brain_tet_170k.vtu",
//     "output_mesh": "meshes/Brains/Brain_parmetis_1024el.vtu",
//     "n_cells": 1024,
//     "backend": "parmetis",          // parmetis | kmeans | gnn
//     "method": "direct_kway",        // direct_kway | bisect | mult_factor
//     "target_diameter": 10.0,        // only for method = mult_factor
//     "gnn_model": "base",            // only for backend = gnn: base | hetero
//     "segregated_tag": "",           // optional cell tag: each tagged region
//                                     // is agglomerated on its own
//     "regions": {                    // optional, needs segregated_tag:
//       "0": {"target_diameter": 0.2},// per-region override of n_cells
//       "1": {"target_diameter": 0.5} // and/or target_diameter (keys are the
//     },                              // values of segregated_tag)
//     "repair": true,                 // remove non-manifold agglomerates (3D)
//     "repair_max_iterations": 100,
//     "repair_stall_iterations": 3
//   }
//
// Methods:
//  - direct_kway: one k-way partition into n_cells groups (parmetis, kmeans);
//  - bisect: recursive bisection for ceil(log2(n_cells)) levels, i.e. up to
//    2^levels groups (all backends);
//  - mult_factor: recursive bisection of every group whose diameter exceeds
//    target_diameter, in mesh units (all backends); n_cells is ignored.
// Disconnected groups are split by the library, so the final number of cells
// can differ slightly from n_cells. With a segregated_tag, n_cells applies to
// each region (direct_kway) and every region can have its own n_cells /
// target_diameter in "regions": the regions are then agglomerated one at a
// time (the other cells are left untouched) and the labels are merged.
//
// In 2D (dim = 2) the input check, the repair and the validation below are
// skipped: the agglomerated mesh is written as it is.
//
// Input check (3D): the fine cells must be closed manifold polyhedra (every
// edge in exactly two faces). The gnn and kmeans backends compute the
// barycenter and the measure of every fine cell with geometry::Cell3D, which
// corrupts memory on a non-manifold cell, so they refuse such meshes; parmetis
// only uses the dual graph and is allowed (the output validation still
// applies).
//
// Repair (3D): an agglomerate made of two parts that touch only along an edge
// has an edge shared by more than two of its faces. geometry::Cell3D does not
// support such polyhedra and the DG solvers abort on them. The repair works on
// the fine cell -> agglomerate labels; it is repeated until no such edge is
// left (or repair_max_iterations is reached):
//  1. for every non-manifold edge of an agglomerate A, the fine cells of A
//     around that edge are split into wedges (groups connected through the
//     facets that contain the edge); the largest wedge stays in A, the others
//     move to the agglomerate that shares most facets with them, or to a new
//     agglomerate if they have no such neighbour (fine mesh pinched along the
//     edge, e.g. two gyri touching). If an edge has been non-manifold in more
//     than 'repair_stall_iterations' iterations (the moves oscillate), its
//     wedges become new agglomerates of their own;
//  2. every agglomerate is made connected again: all its connected components
//     but the largest one are merged into the neighbouring agglomerate that
//     shares most facets with them.
// If the edge is non-manifold inside a single fine cell (pinched input cell),
// the agglomerate takes the cells around the edge instead. Cells never move to
// an agglomerate of another region of segregated_tag, so a pinched cell next
// to another region cannot be repaired.
// The agglomerated mesh is then built with Mesh3D::agglomerate and validated:
// if any cell has a non-manifold edge or a face of zero area, the program
// exits with an error and the output mesh is NOT written.
//
// Usage (serial: the agglomeration classes work on one MPI rank only):
//   agglomerate_mesh <settings.json>
// ========================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

#include <vulpes/geometry/agglomeration/gnn_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/kmeans_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/parmetis_agglomeration.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/utils/env.hpp>
#include <vulpes/utils/io.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>

using Mesh2DType = vulpes::geometry::Mesh2D<double, int32_t>;
using Mesh3DType = vulpes::geometry::Mesh3D<double, int32_t>;
// ParamType and IndVec are the same in 2D and 3D
using AggModel = vulpes::geometry::AbstractAgglomerationModel<Mesh3DType>;
using Labels = std::vector<int32_t>;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr int32_t undef = -1;

[[noreturn]] void abortRun(const std::string& msg) {
  std::cout << "ERROR: " << msg << std::endl;
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  std::abort();
}

double secondsSince(const Clock::time_point& start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

// Exposes the fine cell -> agglomerate labels, which the library computes in
// the protected invokeMethod() and uses only to build the agglomerated mesh.
template <typename MeshType, template <typename> class Backend>
class LabelledAgglomeration : public Backend<MeshType> {
 public:
  using Base = Backend<MeshType>;
  using Base::Base;

  Labels computeLabels(
      const MeshType& mesh,
      vulpes::geometry::MethodType method_type,
      AggModel::ParamType params,
      const std::string& segregated_tag,
      const AggModel::IndVec& subset) {
    using namespace vulpes::geometry;
    if constexpr (std::is_same_v<Base, ParmetisAgglomeration<MeshType>>) {
      this->m_dual_map =
          internal::cast<typename AggModel::index_t>(mesh.getDualMap());
    } else {
      // KMeans and GNN prepare private data (barycenters, features) inside
      // agglomerate(): run it once and discard its mesh
      Base::agglomerate(
          mesh, method_type, params, false, segregated_tag, subset);
    }
    const auto hierarchy =
        this->invokeMethod(mesh, method_type, params, segregated_tag, subset);
    return {hierarchy.back().begin(), hierarchy.back().end()};
  }
};

template <typename MeshType>
using LabelFunction = std::function<Labels(
    const MeshType&,
    vulpes::geometry::MethodType,
    AggModel::ParamType,
    const std::string&,
    const AggModel::IndVec&)>;

template <
    typename MeshType,
    template <typename>
    class Backend,
    typename... Args>
LabelFunction<MeshType> makeLabelFunction(Args&&... args) {
  auto backend = std::make_shared<LabelledAgglomeration<MeshType, Backend>>(
      std::forward<Args>(args)...);
  return [backend](
             const MeshType& mesh, vulpes::geometry::MethodType method_type,
             AggModel::ParamType params, const std::string& tag,
             const AggModel::IndVec& subset) {
    return backend->computeLabels(mesh, method_type, params, tag, subset);
  };
}

template <typename MeshType>
LabelFunction<MeshType> createBackend(const json& settings) {
  using namespace vulpes::geometry;
  const std::string backend = settings.value("backend", "parmetis");
  if (backend == "parmetis") {
    return makeLabelFunction<MeshType, ParmetisAgglomeration>();
  }
  if (backend == "kmeans") {
    return makeLabelFunction<MeshType, KMeansAgglomeration>(
        KMeansAlgType::Base);
  }
  if (backend == "gnn") {
    const std::string model = settings.value("gnn_model", "base");
    const std::string models_dir =
        vulpes::getVulpesRoot() + "/vulpes/geometry/gnn_models/";
    if (model == "base") {
      return makeLabelFunction<MeshType, GNNAgglomeration>(
          models_dir, SAGEType::Base);
    }
    if (model == "hetero") {
      return makeLabelFunction<MeshType, GNNAgglomeration>(
          models_dir, SAGEType::Heterogeneous);
    }
    abortRun("unknown gnn_model '" + model + "'. Available: base, hetero.");
  }
  abortRun(
      "unknown backend '" + backend + "'. Available: parmetis, kmeans, gnn.");
}

//////////////////////////////////////////////////////////////////////////////
// Repair of the labels
//////////////////////////////////////////////////////////////////////////////

// Fine mesh connectivity used by the repair, built once.
struct FineTopology {
  int32_t n_cells = 0;
  int32_t n_vtxs = 0;
  // the two cells of each facet (undef on the boundary) and its vertices
  std::vector<std::array<int32_t, 2>> facet_cells;
  std::vector<std::vector<int32_t>> facet_vtxs;
  std::vector<std::vector<int32_t>> cell_facets;
  std::vector<std::vector<int32_t>> cell_vtxs;
  std::vector<std::vector<int32_t>> vtx_cells;
  // region of each cell (segregated_tag, all 0 without it): the repair never
  // moves a cell into an agglomerate of another region
  std::vector<int32_t> cell_region;

  FineTopology(const Mesh3DType& mesh, const std::string& segregated_tag)
      : n_cells(mesh.nEntity(3)), n_vtxs(mesh.nEntity(0)) {
    const auto& f2c = mesh.getFacetToCellMap();
    const auto& f2v = mesh.getFacetToVtxMap();
    const auto& c2f = mesh.getCellToFacetMap();
    const auto& c2v = mesh.getCellToVtxMap();
    const int32_t n_facets = f2v.size();
    facet_cells.resize(n_facets);
    facet_vtxs.resize(n_facets);
    for (int32_t f = 0; f < n_facets; ++f) {
      const auto cells = f2c[f];
      facet_cells[f] = {
          static_cast<int32_t>(cells[0]), static_cast<int32_t>(cells[1])};
      facet_vtxs[f].assign(f2v[f].begin(), f2v[f].end());
    }
    cell_facets.resize(n_cells);
    cell_vtxs.resize(n_cells);
    vtx_cells.resize(n_vtxs);
    for (int32_t c = 0; c < n_cells; ++c) {
      cell_facets[c].assign(c2f[c].begin(), c2f[c].end());
      cell_vtxs[c].assign(c2v[c].begin(), c2v[c].end());
      for (const auto v : cell_vtxs[c]) {
        vtx_cells[v].push_back(c);
      }
    }
    cell_region.assign(n_cells, 0);
    if (!segregated_tag.empty()) {
      const auto& tag =
          mesh.getMeshTags().tags[Mesh3DType::CellEnty].at(segregated_tag);
      cell_region.assign(tag.begin(), tag.end());
    }
  }

  int32_t neighbour(int32_t facet, int32_t cell) const {
    const auto& fc = facet_cells[facet];
    return fc[0] == cell ? fc[1] : fc[0];
  }
};

// Renumbers the labels as 0, 1, ..., n - 1 and returns n.
int32_t compactLabels(Labels& labels) {
  std::unordered_map<int32_t, int32_t> new_id;
  for (auto& l : labels) {
    const auto [it, inserted] =
        new_id.try_emplace(l, static_cast<int32_t>(new_id.size()));
    l = it->second;
  }
  return new_id.size();
}

// Non-manifold edges of the agglomerates, as (label, vertex a, vertex b):
// edges walked by more than two boundary facets of the same agglomerate.
std::vector<std::array<int32_t, 3>> findNonManifoldEdges(
    const FineTopology& topo, const Labels& labels) {
  // (label, edge) of every edge of every boundary facet of every agglomerate
  std::vector<std::array<int32_t, 3>> occurrences;
  for (std::size_t f = 0; f < topo.facet_cells.size(); ++f) {
    const auto [c0, c1] = topo.facet_cells[f];
    const int32_t l0 = c0 == undef ? undef : labels[c0];
    const int32_t l1 = c1 == undef ? undef : labels[c1];
    if (l0 == l1) {
      continue;  // interior facet of an agglomerate
    }
    const auto& vtxs = topo.facet_vtxs[f];
    for (std::size_t i = 0; i < vtxs.size(); ++i) {
      const int32_t a = std::min(vtxs[i], vtxs[(i + 1) % vtxs.size()]);
      const int32_t b = std::max(vtxs[i], vtxs[(i + 1) % vtxs.size()]);
      for (const auto l : {l0, l1}) {
        if (l != undef) {
          occurrences.push_back({l, a, b});
        }
      }
    }
  }
  std::sort(occurrences.begin(), occurrences.end());
  std::vector<std::array<int32_t, 3>> bad;
  for (std::size_t i = 0; i < occurrences.size();) {
    std::size_t j = i;
    while (j < occurrences.size() && occurrences[j] == occurrences[i]) {
      ++j;
    }
    if (j - i > 2) {
      bad.push_back(occurrences[i]);
    }
    i = j;
  }
  return bad;
}

// Label (different from `label`) that shares most facets with `cells`, or
// undef if none. Only the neighbours in the region of `cells` count.
int32_t bestNeighbourLabel(
    const FineTopology& topo,
    const Labels& labels,
    const std::vector<int32_t>& cells,
    int32_t label) {
  std::unordered_map<int32_t, int32_t> shared;
  for (const auto c : cells) {
    for (const auto f : topo.cell_facets[c]) {
      const auto n = topo.neighbour(f, c);
      if (n != undef && labels[n] != label &&
          topo.cell_region[n] == topo.cell_region[c]) {
        ++shared[labels[n]];
      }
    }
  }
  int32_t best = undef, best_count = 0;
  for (const auto& [l, count] : shared) {
    if (count > best_count || (count == best_count && l < best)) {
      best = l;
      best_count = count;
    }
  }
  return best;
}

// Step 1: for every non-manifold edge of an agglomerate, splits the cells of
// the agglomerate around the edge into wedges (groups connected through the
// facets that contain the edge): the largest wedge stays, the others move to
// their best neighbouring agglomerate, or to a new one if they have none (the
// fine mesh itself is pinched along the edge). Edges in `stalled` always get
// new agglomerates for their wedges. If the edge is non-manifold for a single
// fine cell (a pinched input cell, one wedge only), the agglomerate takes the
// other cells of its region around the edge, so that the edge becomes interior.
// Returns the number of new agglomerates.
int32_t splitWedgesAroundEdges(
    const FineTopology& topo,
    Labels& labels,
    const std::vector<std::array<int32_t, 3>>& bad_edges,
    const std::set<std::array<int32_t, 2>>& stalled) {
  int32_t next_label = *std::max_element(labels.begin(), labels.end()) + 1;
  const int32_t first_new_label = next_label;
  std::vector<bool> moved(topo.n_cells, false);
  const auto contains = [](const std::vector<int32_t>& v, int32_t x) {
    return std::find(v.begin(), v.end(), x) != v.end();
  };
  for (const auto& [label, a, b] : bad_edges) {
    // cells of the agglomerate around the edge (a, b)
    std::vector<int32_t> in_label;
    for (const auto c : topo.vtx_cells[a]) {
      if (labels[c] == label && !moved[c] && contains(topo.cell_vtxs[c], b)) {
        in_label.push_back(c);
      }
    }
    // wedges: connected through the facets that contain the edge
    std::vector<std::vector<int32_t>> wedges;
    std::vector<bool> visited(in_label.size(), false);
    for (std::size_t s = 0; s < in_label.size(); ++s) {
      if (visited[s]) {
        continue;
      }
      visited[s] = true;
      std::vector<int32_t> wedge = {in_label[s]};
      for (std::size_t i = 0; i < wedge.size(); ++i) {
        const auto c = wedge[i];
        for (const auto f : topo.cell_facets[c]) {
          if (!contains(topo.facet_vtxs[f], a) ||
              !contains(topo.facet_vtxs[f], b)) {
            continue;
          }
          const auto n = topo.neighbour(f, c);
          for (std::size_t k = 0; k < in_label.size(); ++k) {
            if (!visited[k] && in_label[k] == n) {
              visited[k] = true;
              wedge.push_back(n);
            }
          }
        }
      }
      wedges.push_back(std::move(wedge));
    }
    if (wedges.size() == 1) {
      // pinched fine cell: more than two of its facets contain the edge
      const auto is_pinched = [&](int32_t c) {
        return std::count_if(
                   topo.cell_facets[c].begin(), topo.cell_facets[c].end(),
                   [&](int32_t f) {
                     return contains(topo.facet_vtxs[f], a) &&
                            contains(topo.facet_vtxs[f], b);
                   }) > 2;
      };
      if (std::any_of(wedges[0].begin(), wedges[0].end(), is_pinched)) {
        const auto region = topo.cell_region[wedges[0][0]];
        for (const auto c : topo.vtx_cells[a]) {
          if (labels[c] != label && !moved[c] &&
              topo.cell_region[c] == region && contains(topo.cell_vtxs[c], b)) {
            labels[c] = label;
            moved[c] = true;
          }
        }
      }
    }
    if (wedges.size() < 2) {
      continue;  // already fixed by a move earlier in this iteration
    }
    std::sort(wedges.begin(), wedges.end(), [](const auto& x, const auto& y) {
      return x.size() > y.size();
    });
    const bool is_stalled = stalled.count({a, b}) > 0;
    for (std::size_t w = 1; w < wedges.size(); ++w) {
      int32_t target = is_stalled
                           ? undef
                           : bestNeighbourLabel(topo, labels, wedges[w], label);
      if (target == undef) {
        target = next_label++;
      }
      for (const auto c : wedges[w]) {
        labels[c] = target;
        moved[c] = true;
      }
    }
  }
  return next_label - first_new_label;
}

// Step 2: merges every connected component of an agglomerate but the largest
// one into its best neighbouring agglomerate. Returns the number of merges.
int32_t enforceConnectivity(const FineTopology& topo, Labels& labels) {
  const int32_t n_labels = compactLabels(labels);
  std::vector<int32_t> component(topo.n_cells, undef);
  std::vector<std::vector<std::vector<int32_t>>> label_components(n_labels);
  for (int32_t seed = 0; seed < topo.n_cells; ++seed) {
    if (component[seed] != undef) {
      continue;
    }
    std::vector<int32_t> cells = {seed};
    component[seed] = seed;
    for (std::size_t i = 0; i < cells.size(); ++i) {
      const auto c = cells[i];
      for (const auto f : topo.cell_facets[c]) {
        const auto n = topo.neighbour(f, c);
        if (n != undef && component[n] == undef && labels[n] == labels[c]) {
          component[n] = seed;
          cells.push_back(n);
        }
      }
    }
    label_components[labels[seed]].push_back(std::move(cells));
  }
  int32_t n_merges = 0;
  for (int32_t l = 0; l < n_labels; ++l) {
    auto& comps = label_components[l];
    if (comps.size() < 2) {
      continue;
    }
    std::sort(comps.begin(), comps.end(), [](const auto& x, const auto& y) {
      return x.size() > y.size();
    });
    for (std::size_t k = 1; k < comps.size(); ++k) {
      const auto target = bestNeighbourLabel(topo, labels, comps[k], l);
      if (target == undef) {
        continue;  // isolated piece of the domain: keep it as is
      }
      for (const auto c : comps[k]) {
        labels[c] = target;
      }
      ++n_merges;
    }
  }
  return n_merges;
}

// Returns the number of non-manifold edges left after the repair.
std::size_t repairLabels(
    const Mesh3DType& mesh,
    Labels& labels,
    const std::string& segregated_tag,
    int32_t max_iterations,
    int32_t stall_iterations) {
  const FineTopology topo(mesh, segregated_tag);
  // iterations in which each edge has been non-manifold (cumulative: the moves
  // can oscillate between different edges)
  std::map<std::array<int32_t, 2>, int32_t> persistence;
  for (int32_t it = 0; it < max_iterations; ++it) {
    const auto bad_edges = findNonManifoldEdges(topo, labels);
    std::cout << "  repair iteration " << it << ": " << bad_edges.size()
              << " non-manifold edges";
    if (bad_edges.empty()) {
      std::cout << std::endl;
      compactLabels(labels);
      return 0;
    }
    std::set<std::array<int32_t, 2>> stalled;
    for (const auto& [label, a, b] : bad_edges) {
      if (++persistence[{a, b}] > stall_iterations) {
        stalled.insert({a, b});
      }
    }
    const auto n_new = splitWedgesAroundEdges(topo, labels, bad_edges, stalled);
    const auto n_merges = enforceConnectivity(topo, labels);
    std::cout << ", " << stalled.size() << " stalled, " << n_new
              << " new agglomerates, " << n_merges << " components merged"
              << std::endl;
  }
  compactLabels(labels);
  return findNonManifoldEdges(topo, labels).size();
}

// Number of cells that are not closed manifold polyhedra: some edge is not
// shared by exactly two of their faces (pinched or open cell).
int32_t countNonManifoldCells(const Mesh3DType& mesh) {
  const auto& cell_to_facet = mesh.getCellToFacetMap();
  const auto& facet_to_vtx = mesh.getFacetToVtxMap();
  int32_t n_bad = 0;
  for (int32_t cell_id = 0; cell_id < mesh.nEntity(3); ++cell_id) {
    std::map<std::array<int32_t, 2>, int32_t> edge_count;
    for (const auto facet_id : cell_to_facet[cell_id]) {
      const auto vtxs = facet_to_vtx[facet_id];
      const std::size_t n = vtxs.size();
      for (std::size_t i = 0; i < n; ++i) {
        const int32_t a = vtxs[i];
        const int32_t b = vtxs[(i + 1) % n];
        ++edge_count[{std::min(a, b), std::max(a, b)}];
      }
    }
    n_bad += std::any_of(
        edge_count.begin(), edge_count.end(),
        [](const auto& e) { return e.second != 2; });
  }
  return n_bad;
}

// Number of faces of the mesh whose (vector) area is zero, up to round-off
// relative to the square of the face diameter.
int32_t countDegenerateFaces(const Mesh3DType& mesh) {
  const auto& facet_to_vtx = mesh.getFacetToVtxMap();
  const auto& vtxs = mesh.getVertexes();
  int32_t n_bad = 0;
  for (int32_t f = 0; f < static_cast<int32_t>(facet_to_vtx.size()); ++f) {
    const auto ids = facet_to_vtx[f];
    const std::size_t n = ids.size();
    Eigen::Vector3d area = Eigen::Vector3d::Zero();
    double diam2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const Eigen::Vector3d p = vtxs[ids[i]].template cast<double>();
      const Eigen::Vector3d q = vtxs[ids[(i + 1) % n]].template cast<double>();
      area += p.cross(q);
      for (std::size_t j = i + 1; j < n; ++j) {
        const Eigen::Vector3d r = vtxs[ids[j]].template cast<double>();
        diam2 = std::max(diam2, (p - r).squaredNorm());
      }
    }
    n_bad += (n < 3) || (0.5 * area.norm() <= 1e-12 * diam2);
  }
  return n_bad;
}

vulpes::geometry::MethodType parseMethod(
    const std::string& method, const std::string& backend) {
  using vulpes::geometry::MethodType;
  if (method == "direct_kway") {
    if (backend == "gnn") {
      abortRun("the gnn backend supports only 'bisect' and 'mult_factor'.");
    }
    return MethodType::DirectKWay;
  }
  if (method == "bisect") {
    return MethodType::BisectNRef;
  }
  if (method == "mult_factor") {
    return MethodType::MultFactor;
  }
  abortRun(
      "unknown method '" + method +
      "'. Available: direct_kway, bisect, mult_factor.");
}

// Parameter of the method, from n_cells or target_diameter in `settings`.
AggModel::ParamType methodParam(
    vulpes::geometry::MethodType method_type, const json& settings) {
  using vulpes::geometry::MethodType;
  const int64_t n_cells = settings.value("n_cells", 0);
  switch (method_type) {
    case MethodType::DirectKWay:
      if (n_cells < 1) {
        abortRun("'n_cells' must be >= 1.");
      }
      return n_cells;
    case MethodType::BisectNRef:
      if (n_cells < 2) {
        abortRun("'n_cells' must be >= 2.");
      }
      return static_cast<int64_t>(std::ceil(std::log2(n_cells)));
    case MethodType::MultFactor:
      if (!settings.contains("target_diameter")) {
        abortRun("method 'mult_factor' needs 'target_diameter'.");
      }
      return settings.at("target_diameter").get<double>();
    default:
      abortRun("unsupported method.");
  }
}

// Agglomerates the regions of `segregated_tag` one at a time, each with its
// own parameter (`region_params`, or `default_param` for the regions not
// listed), and merges the labels.
template <typename MeshType>
Labels labelsByRegion(
    const MeshType& mesh,
    const LabelFunction<MeshType>& compute_labels,
    vulpes::geometry::MethodType method_type,
    AggModel::ParamType default_param,
    const std::map<int32_t, AggModel::ParamType>& region_params,
    const std::string& segregated_tag) {
  const auto& cell_tags = mesh.getMeshTags().tags[MeshType::CellEnty];
  if (!cell_tags.count(segregated_tag)) {
    abortRun("the input mesh has no cell tag '" + segregated_tag + "'.");
  }
  const auto& region_of = cell_tags.at(segregated_tag);
  std::map<int32_t, AggModel::IndVec> region_cells;
  for (std::size_t c = 0; c < region_of.size(); ++c) {
    region_cells[region_of[c]].push_back(c);
  }
  for (const auto& [region, p] : region_params) {
    if (!region_cells.count(region)) {
      abortRun(
          "region " + std::to_string(region) +
          " of 'regions' is not a value "
          "of the tag '" +
          segregated_tag + "'.");
    }
  }

  Labels labels(mesh.nEntity(MeshType::CellEnty), undef);
  int32_t offset = 0;
  for (const auto& [region, cells] : region_cells) {
    const auto it = region_params.find(region);
    const auto param = it == region_params.end() ? default_param : it->second;
    Labels region_labels =
        compute_labels(mesh, method_type, param, segregated_tag, cells);
    // keep only the labels of this region, numbered after the previous ones
    std::unordered_map<int32_t, int32_t> new_id;
    for (const auto c : cells) {
      const auto [id, inserted] = new_id.try_emplace(
          region_labels[c], offset + static_cast<int32_t>(new_id.size()));
      labels[c] = id->second;
    }
    std::cout << "  region " << region << ": " << cells.size() << " cells -> "
              << new_id.size() << " groups" << std::endl;
    offset += new_id.size();
  }
  return labels;
}

template <typename MeshType>
void run(const json& settings) {
  using namespace vulpes::geometry;
  constexpr bool is_3d = MeshType::self_dim == 3;

  const std::string input_mesh = settings.value("input_mesh", "");
  const std::string output_mesh = settings.value("output_mesh", "");
  const int64_t n_cells = settings.value("n_cells", 0);
  const std::string backend = settings.value("backend", "parmetis");
  const std::string method = settings.value("method", "direct_kway");
  const std::string segregated_tag = settings.value("segregated_tag", "");
  // the repair works on the non-manifold edges of polyhedra: 3D only
  const bool repair = is_3d && settings.value("repair", true);
  const int32_t repair_max_iterations =
      settings.value("repair_max_iterations", 100);
  const int32_t repair_stall_iterations =
      settings.value("repair_stall_iterations", 3);

  if (input_mesh.empty() || !std::filesystem::exists(input_mesh)) {
    abortRun("'input_mesh' is not set or does not exist: " + input_mesh);
  }
  if (output_mesh.empty()) {
    abortRun("'output_mesh' must be set.");
  }
  if (!is_3d && settings.value("repair", false)) {
    std::cout << "WARNING: repair is not available in 2D, ignored" << std::endl;
  }

  const auto method_type = parseMethod(method, backend);
  const auto param = methodParam(method_type, settings);

  // per-region overrides of n_cells / target_diameter
  std::map<int32_t, AggModel::ParamType> region_params;
  if (settings.contains("regions")) {
    if (segregated_tag.empty()) {
      abortRun("'regions' needs a 'segregated_tag'.");
    }
    for (const auto& [key, overrides] : settings.at("regions").items()) {
      json region_settings = settings;
      region_settings.update(overrides);
      region_params[std::stoi(key)] = methodParam(method_type, region_settings);
    }
  }

  std::cout << "- dim: " << MeshType::self_dim << "\n"
            << "- input_mesh: " << input_mesh << "\n"
            << "- output_mesh: " << output_mesh << "\n"
            << "- backend: " << backend << "\n"
            << "- method: " << method << "\n"
            << "- n_cells: " << n_cells << "\n"
            << "- segregated_tag: "
            << (segregated_tag.empty() ? "none" : segregated_tag) << "\n"
            << "- repair: " << (repair ? "yes" : (is_3d ? "no" : "no (2D)"))
            << std::endl;
  for (const auto& [region, region_param] : region_params) {
    std::cout << "- region " << region << ": ";
    std::visit([](auto p) { std::cout << p; }, region_param);
    std::cout << (method_type == MethodType::MultFactor ? " (target_diameter)"
                                                        : " (method parameter)")
              << std::endl;
  }

  auto start = Clock::now();
  const auto mesh = [&] {
    if constexpr (is_3d) {
      return mesh3d::readVTU<double, int32_t>(input_mesh, false, true);
    } else {
      return mesh2d::read<double, int32_t>(input_mesh, false, true);
    }
  }();
  std::cout << "Input mesh: " << mesh.nEntity(MeshType::CellEnty) << " cells, "
            << mesh.nEntity(0) << " vertices (read in " << secondsSince(start)
            << " s)" << std::endl;

  if constexpr (is_3d) {
    const auto n_input_non_manifold = countNonManifoldCells(mesh);
    if (n_input_non_manifold > 0) {
      std::cout << "WARNING: " << n_input_non_manifold
                << " cells of the input mesh are not closed manifold "
                   "polyhedra (an edge not shared by exactly two of their "
                   "faces)"
                << std::endl;
      if (backend != "parmetis") {
        abortRun(
            "the " + backend +
            " backend needs manifold fine cells (geometry::Cell3D). Fix the "
            "input mesh or use the parmetis backend.");
      }
    }
  }

  start = Clock::now();
  const auto compute_labels = createBackend<MeshType>(settings);
  Labels labels;
  if (region_params.empty()) {
    labels = compute_labels(mesh, method_type, param, segregated_tag, {});
  } else {
    labels = labelsByRegion(
        mesh, compute_labels, method_type, param, region_params,
        segregated_tag);
  }
  std::cout << "Agglomeration: " << compactLabels(labels) << " groups ("
            << secondsSince(start) << " s)" << std::endl;

  if constexpr (is_3d) {
    if (repair) {
      std::cout << "Repairing non-manifold agglomerates" << std::endl;
      start = Clock::now();
      const auto n_left = repairLabels(
          mesh, labels, segregated_tag, repair_max_iterations,
          repair_stall_iterations);
      std::cout << "Repair: " << n_left << " non-manifold edges left ("
                << secondsSince(start) << " s)" << std::endl;
    }
  }

  start = Clock::now();
  const auto agg_mesh = mesh.agglomerate(labels);
  std::cout << "Agglomerated mesh: " << agg_mesh.nEntity(MeshType::CellEnty)
            << " cells (" << secondsSince(start) << " s)" << std::endl;

  if constexpr (is_3d) {
    // Validation: never write a mesh that geometry::Cell3D cannot handle
    const auto n_non_manifold = countNonManifoldCells(agg_mesh);
    const auto n_degenerate = countDegenerateFaces(agg_mesh);
    std::cout << "Validation: " << n_non_manifold << " non-manifold cells, "
              << n_degenerate << " faces of zero area" << std::endl;
    if (n_non_manifold > 0 || n_degenerate > 0) {
      abortRun(
          "invalid agglomerated mesh, " + output_mesh + " NOT written. " +
          (repair ? "Increase 'repair_max_iterations' or rerun (ParMETIS is "
                    "not deterministic)."
                  : "Set 'repair' to true."));
    }
  }

  const auto out_dir = std::filesystem::path(output_mesh).parent_path();
  if (!out_dir.empty()) {
    std::filesystem::create_directories(out_dir);
  }
  exportMesh(agg_mesh, output_mesh);
  std::cout << "Agglomerated mesh written to: " << output_mesh << std::endl;
}

int main(int argc, char* argv[]) {
  vulpes::mpi::MpiHandle::init(&argc, &argv);
  if (vulpes::mpi::size() != 1) {
    abortRun("agglomerate_mesh must be run on a single MPI rank.");
  }

  const std::string filename =
      argc > 1 ? std::string(argv[1]) : "./agglomeration.json";
  std::ifstream f(filename);
  if (!f) {
    abortRun("cannot open file " + filename);
  }
  const json settings = json::parse(f);

  const int dim = settings.value("dim", 3);
  if (dim == 2) {
    run<Mesh2DType>(settings);
  } else if (dim == 3) {
    run<Mesh3DType>(settings);
  } else {
    abortRun("'dim' must be 2 or 3.");
  }

  return 0;
}
