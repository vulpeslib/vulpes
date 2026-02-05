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

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>

#include <vulpes/geometry/agglomeration/gnn_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/kmeans_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/parmetis_agglomeration.hpp>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_gauss.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

constexpr std::size_t dim = 2;
using index_t = int32_t;
using namespace vulpes;

auto getPolyMeshes2D(
    const std::string& base_path = "/workspaces/vulpes/test/data/") {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  for (index_t nel : {8, 32, 128}) {
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        base_path + "mesh/Mesh_P_" + std::to_string(nel) + ".vtk"));
  }
  return meshes;
}

auto getPeriodicMeshes2D(
    index_t n_lvls,
    const std::string& base_path = "/workspaces/vulpes/test/data/") {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  // Cap n_lvls at 8 to avoid requesting non-existent mesh files
  if (n_lvls > 8) {
    n_lvls = 8;
  }
  // read periodic meshes
  if (1) {
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        base_path + "mesh/mesh_periodic_p" + std::to_string(lvl) +
        "_voronoi.vtu"));
  }
  }
  else
  {
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
      "/workspaces/vulpes/examples/data/mesh_periodic_almost_squared.vtu"));
  }
  return meshes;
}

template <std::size_t Dim>
auto getCartesianMeshes(index_t n_lvls) {
  using MeshType = std::conditional_t<
      Dim == 2, geometry::Mesh2D<double, index_t>,
      std::conditional_t<Dim == 3, geometry::Mesh3D<double, index_t>, void>>;
  std::vector<MeshType> meshes;
  index_t n = 2;
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    if constexpr (Dim == 2) {
      meshes.push_back(geometry::mesh2d::rectangle<double, index_t>(
          {0.0, 0.0}, {1.0, 1.0}, {n, n}, true));
    } else if constexpr (Dim == 3) {
      meshes.push_back(geometry::mesh3d::rect_cuboid<double, index_t>(
          {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {n, n, n}, false));
    }
    n = std::round(double(n) * std::pow(2.0, 1.0 / Dim));
  }
  return meshes;
}

auto getKWayMeshes(index_t n_lvls, const std::string& agg_type) {
  using MeshType = geometry::Mesh2D<double, index_t>;
  std::vector<MeshType> meshes;
  index_t n = 2;
  geometry::KMeansAgglomeration<MeshType> kmeans(
      geometry::KMeansAlgType::Base, 1000, 1e-4);
  geometry::ParmetisAgglomeration<MeshType> parmetis_agg;
  const auto tmp = geometry::mesh2d::rectangle<double, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {1024, 1024}, true);

  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    const auto mesh_agg =
        agg_type == "kway_kmeans"
            ? kmeans.agglomerate(
                  tmp, geometry::MethodType::DirectKWay, n * n)[0]
            : parmetis_agg.agglomerate(
                  tmp, geometry::MethodType::DirectKWay, n * n)[0];
    meshes.push_back(mesh_agg);

    n = std::round(double(n) * std::pow(2.0, 1.0 / 2.0));
  }
  return meshes;
}

auto getBisectMeshes(index_t n_lvls, const std::string& agg_type) {
  using MeshType = geometry::Mesh2D<double, index_t>;
  std::vector<MeshType> meshes;
  const auto tmp = geometry::mesh2d::rectangle<double, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {1024, 1024}, true);

  if (agg_type == "bisect_kmeans") {
    geometry::KMeansAgglomeration<MeshType> kmeans(
        geometry::KMeansAlgType::Base, 1000, 1e-4);
    return kmeans.agglomerate(tmp, geometry::MethodType::BisectNRef, n_lvls);
  }

  if (agg_type == "bisect_metis") {
    geometry::ParmetisAgglomeration<MeshType> parmetis_agg;
    return parmetis_agg.agglomerate(
        tmp, geometry::MethodType::BisectNRef, n_lvls);
  }

  if (agg_type == "bisect_gnn") {
    const std::string model_dir =
        "/workspaces/vulpes/vulpes/geometry/gnn_models/";
    geometry::GNNAgglomeration<MeshType> gnn_agg(
        model_dir, geometry::SAGEType::Base);
    return gnn_agg.agglomerate(
        tmp, geometry::MethodType::BisectNRef, n_lvls, true);
  }

  std::cout << "ERROR: unknown 'agg_type'" << std::endl;
  std::exit(-1);
}

struct ProbInfo {
  double errL2;
  double errH1;
  double h;
};

void printMeshKindOptions() {
  std::cout << "Available mesh kinds:\n"
            << "  tria             : structured cartesian meshes \n"
            << "  poly_meshes      : polygonal meshes from mesh/Mesh_P_*.vtk\n"
            << "  kway_kmeans      : agglomerated via k-means (direct k-way)\n"
            << "  kway_metis       : agglomerated via ParMETIS (direct k-way)\n"
            << "  bisect_metis     : ParMETIS bisect refinement sequence\n"
            << "  bisect_kmeans    : k-means bisect refinement sequence\n"
            << "  bisect_gnn       : GNN-based bisect refinement sequence\n"
            << "  periodic_meshes  : periodic Voronoi mesh in mesh/periodic/\n"
            << std::endl;
}

ProbInfo solveAndComputeError(
    const auto& mesh,
    std::size_t order,
    const std::string& mesh_kind,
    std::size_t mesh_index = 0) {
  fe::FeSpaceModalLegendreDQ<dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<dim>(order, 10.0);
  fe::FeExpressionCellConstantNeedNeigh<dim> bc(
      [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
      });
  fe::FeExpressionFunctionWrapper<dim> force(
      [](const auto& pt) {
        return 8.0 * M_PI * M_PI * std::sin(2 * M_PI * pt[0]) *
               std::sin(2 * M_PI * pt[1]);
      },
      order + 2);
  fe::FeExpressionFunctionWrapper<dim> u_exact_expr(
      [](const auto& pt) {
        return std::sin(2 * M_PI * pt[0]) * std::sin(2 * M_PI * pt[1]);
      },
      order);
  auto n = fe::normal(fe_space);

  // Weak forms (assembled later by the integrators):
  // a_K(u,v)   = int_K grad(u) dot grad(v) dx
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  // m_K(u,v)   = int_K u v dx
  auto wf_mass = u * v;
  // l_K(v)     = int_K f v dx
  auto wf_F = force * v;
  // a_IA(u,v)  = int_dK bc (grad(u) dot n) v ds
  // IA  = interior (average) term on the same cell block (a_IA)
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  // a_SA(u,v)  = int_dK gamma u v ds
  // SA  = symmetric/penalty term on the same cell block (a_SA)
  auto wf_SA = gamma * u * v;
  // a_IAn(u,v) = int_e 0.5 (grad(u) dot n) v_neigh ds
  // IAn = interior (average) term coupling to neighbor (a_IAn)
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  // a_SAn(u,v) = - int_e gamma u v_neigh ds
  // SAn = symmetric/penalty term coupling to neighbor (a_SAn)
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  // l_bnd(v)   = int_dK u_exact (gamma v - grad(v) dot n) ds
  auto wf_F_bnd = u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  // l_ex(v)    = int_K u_exact v dx
  auto wf_rhs_exact = u_exact_expr * v;

  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  // STEP 1: Set up integrators for volume and face contributions.
  // - int_smplx: simplexified integration for volume + boundary terms.
  // - int_qfree: quadrature-free integration for volume + interior face terms.
  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_rhs_exact),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

      la::SparseMatrix A(dof_handler), dGA(dof_handler), Mprj(dof_handler);
      la::SparseMatrix IA(dof_handler), SA(dof_handler), IAn(dof_handler),
        SAn(dof_handler);
  la::Vector rhs(dof_handler), x(dof_handler), rhs_exact(dof_handler);

  const Eigen::Index ndof = fe_space.getBasis().size();

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    // STEP 2: Integrate all weak-form terms on the current cell.
    int_smplx.integrate(cell_id);
    int_qfree.integrate(cell_id);

    // STEP 3: Map local DOFs (cell-based DG) to global indices.
    const auto ii = dof_handler.getCellToDof()[cell_id].data();

    // STEP 4: Assemble volume stiffness and mass terms (cell-local block).
    A.insertValues(int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    dGA.insertValues(int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    Mprj.insertValues(int_qfree.getIntegral(&wf_mass).data(), ii, ii, ndof);

    // STEP 5: Assemble interior face terms that stay on the cell block.
    A.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof);
    A.insertValues(
      int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof, la::RowMajor);
    dGA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);
    A.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);

    // STEP 6: Store split matrices for diagnostics/post-processing.
    IA.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof);
    IA.insertValues(
      int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof, la::RowMajor);
    SA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);

    // STEP 7: Assemble RHS volume load and Dirichlet boundary contribution.
    rhs.insertValues(int_smplx.getIntegral(&wf_F).data(), ii, ndof);
    rhs_exact.insertValues(
      int_smplx.getIntegral(&wf_rhs_exact).data(), ii, ndof);
    rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet).data(), ii, ndof);

    const auto check = [&](auto wf, index_t nid = 0) {
      const double err =
          (int_smplx.getIntegral(wf, nid) - int_qfree.getIntegral(wf, nid))
              .cwiseAbs()
              .maxCoeff();
      if (err > 1e-8) {
        std::cout << "err: " << err << std::endl;
        std::cout << "WARNING: large error" << std::endl;
      }
    };
    check(&wf_stiff);
    check(&wf_mass);
    check(&wf_IA);
    check(&wf_SA);

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      // STEP 8: Assemble neighbor coupling blocks across each face.
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      {
        if (cell_id == 0 && (ni == 2 || ni == 3) && neigh_cell_id == 2) {
          const auto& mat_IAn = int_smplx.getIntegral(&wf_IAn, ni);
          
          // Get cell geometries
          const auto& cell0 = *cell_manager.getCells()[cell_id];
          const auto& cell2 = *cell_manager.getCells()[neigh_cell_id];
          const auto& bbox0 = cell0.bbox();
          const auto& bbox2 = cell2.bbox();
          const auto& normals0 = cell0.normals();
          const auto& normals2 = cell2.normals();
          const auto& vtxs0 = cell0.vtxs();
          
          // Get neighbor face info
          const auto neigh_info = cell_manager.findCellNeigh(cell_id, ni);
          
          std::cout << "\n========== PERIODIC FACE DEBUG: Cell 0 Face " << ni
                    << " -> Cell 2 ==========\n";
          std::cout << std::setprecision(12);
          
          std::cout << "\n--- FACE INTEGRATION INDICES ---\n";
          std::cout << "  Cell 0 local face index: " << ni << "\n";
          std::cout << "  Cell 2 local face index: " << neigh_info.loc_neigh_face_id << "\n";
          std::cout << "  Global facet ID: " << mesh.getCellToFacetMap()[cell_id][ni] << "\n";
          std::cout << "  Integration uses cell 0 face geometry and normal\n";
          std::cout << "  Cell 0 face normal: (" << normals0(0, ni) << ", " 
                    << normals0(1, ni) << ")\n";
          std::cout << "  Cell 2 face normal: (" << normals2(0, neigh_info.loc_neigh_face_id) 
                    << ", " << normals2(1, neigh_info.loc_neigh_face_id) << ")\n";
          
          std::cout << "\n--- CELL 0 GEOMETRY ---\n";
          std::cout << "  Bounding box: [" << bbox0(0,0) << ", " << bbox0(0,1) 
                    << "] x [" << bbox0(1,0) << ", " << bbox0(1,1) << "]\n";
          std::cout << "  Center: (" << 0.5*(bbox0(0,0)+bbox0(0,1)) << ", " 
                    << 0.5*(bbox0(1,0)+bbox0(1,1)) << ")\n";
          std::cout << "  h_x = " << (bbox0(0,1)-bbox0(0,0)) << ", h_y = " << (bbox0(1,1)-bbox0(1,0)) << "\n";
          std::cout << "  Number of vertices/faces: " << cell0.nfaces() << "\n";
          
          std::cout << "\n--- CELL 2 GEOMETRY ---\n";
          std::cout << "  Bounding box: [" << bbox2(0,0) << ", " << bbox2(0,1) 
                    << "] x [" << bbox2(1,0) << ", " << bbox2(1,1) << "]\n";
          std::cout << "  Center: (" << 0.5*(bbox2(0,0)+bbox2(0,1)) << ", " 
                    << 0.5*(bbox2(1,0)+bbox2(1,1)) << ")\n";
          std::cout << "  h_x = " << (bbox2(0,1)-bbox2(0,0)) << ", h_y = " << (bbox2(1,1)-bbox2(1,0)) << "\n";
          
          std::cout << "\n--- FACE 3 PROPERTIES ---\n";
          std::cout << "  Face index (ni): " << ni << "\n";
          std::cout << "  Normal vector: (" << normals0(0, ni) << ", " 
                    << normals0(1, ni) << ")\n";
          
          std::cout << "\n--- MESH VERTICES (ACTUAL PHYSICAL COORDINATES) ---\n";
          const auto& cell0_vtx_map = mesh.getCellToVtxMap()[cell_id];
          const auto& mesh_vertices = mesh.getVertexes();
          std::cout << "  Cell 0 vertex indices from mesh: ";
          for (std::size_t i = 0; i < cell0_vtx_map.size(); ++i) {
            std::cout << cell0_vtx_map[i] << " ";
          }
          std::cout << "\n  Cell 0 vertices (actual mesh coordinates):\n";
          for (std::size_t i = 0; i < cell0_vtx_map.size(); ++i) {
            const auto& vtx = mesh_vertices[cell0_vtx_map[i]];
            std::cout << "    Mesh vertex " << cell0_vtx_map[i] << ": (" 
                      << vtx[0] << ", " << vtx[1] << ")\n";
          }
          
          const auto& cell2_vtx_map = mesh.getCellToVtxMap()[neigh_cell_id];
          std::cout << "\n  Cell 2 vertex indices from mesh: ";
          for (std::size_t i = 0; i < cell2_vtx_map.size(); ++i) {
            std::cout << cell2_vtx_map[i] << " ";
          }
          std::cout << "\n  Cell 2 vertices (actual mesh coordinates):\n";
          for (std::size_t i = 0; i < cell2_vtx_map.size(); ++i) {
            const auto& vtx = mesh_vertices[cell2_vtx_map[i]];
            std::cout << "    Mesh vertex " << cell2_vtx_map[i] << ": (" 
                      << vtx[0] << ", " << vtx[1] << ")\n";
          }
          
          std::cout << "\n--- CELL OBJECT VERTICES (MAY BE IN REFERENCE COORDINATES) ---\n";
          std::cout << "  Cell 0 vertices from Cell2D object:\n";
          for (int vi = 0; vi < cell0.nfaces(); ++vi) {
            std::cout << "    Vertex " << vi << ": (" << vtxs0(0, vi) << ", " << vtxs0(1, vi) << ")\n";
          }
          std::cout << "  NOTE: These appear to be in reference/normalized domain [-1,1]^2\n";
          std::cout << "        for the modal basis evaluation on the bounding box.\n";
          
          const auto& vtxs2 = cell2.vtxs();
          std::cout << "\n  Cell 2 vertices from Cell2D object:\n";
          for (int vi = 0; vi < cell2.nfaces(); ++vi) {
            std::cout << "    Vertex " << vi << ": (" << vtxs2(0, vi) << ", " << vtxs2(1, vi) << ")\n";
          }
          
          // Print all faces for cell 0 and cell 2 (mesh coordinates)
          std::cout << "\n--- CELL 0 FACES (MESH COORDINATES) ---\n";
          const auto& cell0_facet_map = mesh.getCellToFacetMap()[cell_id];
          for (std::size_t f = 0; f < cell0_vtx_map.size(); ++f) {
            const std::size_t f_next = (f + 1) % cell0_vtx_map.size();
            const auto a_id = cell0_vtx_map[f];
            const auto b_id = cell0_vtx_map[f_next];
            const auto& a = mesh_vertices[a_id];
            const auto& b = mesh_vertices[b_id];
            const auto global_facet_id = cell0_facet_map[f];
            std::cout << "  Face " << f << " (global edge " << global_facet_id
                      << "): " << a_id << " -> " << b_id
                      << " | (" << a[0] << ", " << a[1] << ") -> ("
                      << b[0] << ", " << b[1] << ")\n";
          }

          std::cout << "\n--- CELL 2 FACES (MESH COORDINATES) ---\n";
          const auto& cell2_facet_map = mesh.getCellToFacetMap()[neigh_cell_id];
          for (std::size_t f = 0; f < cell2_vtx_map.size(); ++f) {
            const std::size_t f_next = (f + 1) % cell2_vtx_map.size();
            const auto a_id = cell2_vtx_map[f];
            const auto b_id = cell2_vtx_map[f_next];
            const auto& a = mesh_vertices[a_id];
            const auto& b = mesh_vertices[b_id];
            const auto global_facet_id = cell2_facet_map[f];
            std::cout << "  Face " << f << " (global edge " << global_facet_id
                      << "): " << a_id << " -> " << b_id
                      << " | (" << a[0] << ", " << a[1] << ") -> ("
                      << b[0] << ", " << b[1] << ")\n";
          }
          
          std::cout << "\n--- MODAL BASIS GRADIENTS (P1) ---\n";
          const double hx0 = bbox0(0,1) - bbox0(0,0);
          const double hy0 = bbox0(1,1) - bbox0(1,0);
          const double hx2 = bbox2(0,1) - bbox2(0,0);
          const double hy2 = bbox2(1,1) - bbox2(1,0);
          const double grad_phi10_x_cell0 = std::sqrt(3.0) / hx0;
          const double grad_phi10_x_cell2 = std::sqrt(3.0) / hx2;
          std::cout << "  Cell 0: ∇φ₁₀ = (" << grad_phi10_x_cell0 << ", 0) [√3/h_x, h_x=" << hx0 << "]\n";
          std::cout << "  Cell 2: ∇φ₁₀ = (" << grad_phi10_x_cell2 << ", 0) [√3/h_x, h_x=" << hx2 << "]\n";
          std::cout << "  Cell 0: ∇φ₁₀ · n = " << grad_phi10_x_cell0 * normals0(0, ni) << "\n";
          
          std::cout << "\n--- PROBLEMATIC MATRIX ENTRY (1,7) ---\n";
          std::cout << "  This is: (φ₁₀ cell 0, φ₁₀ cell 2) coupling\n";
          std::cout << "  Formula: (1/2) ∫_face (∇φ₁₀^K · n) φ₁₀^{K'} ds\n";
          std::cout << "  Numerical value: " << mat_IAn(1, 1) << "\n";
          std::cout << "  (corresponds to global indices (" << ii[1] << ", " << iin[1] << "))\n";
          
          std::cout << "\n--- ALL wf_IAn ENTRIES ---\n";
          for (Eigen::Index i = 0; i < ndof; ++i) {
            for (Eigen::Index j = 0; j < ndof; ++j) {
              std::cout << "  (" << ii[i] << ", " << iin[j] << ") = " << mat_IAn(i, j);
              if (i == 1 && j == 1) std::cout << "  <-- PROBLEMATIC ENTRY";
              std::cout << "\n";
            }
          }
          std::cout << "==================================================================\n\n";
        }
      }
      A.insertValues(int_smplx.getIntegral(&wf_IAn, ni).data(), ii, iin, ndof);
      A.insertValues(
        int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof,
        la::RowMajor);
      A.insertValues(int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);
      dGA.insertValues(
        int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);

      // STEP 9: Store split neighbor contributions for diagnostics.
      IAn.insertValues(
        int_smplx.getIntegral(&wf_IAn, ni).data(), ii, iin, ndof);
      IAn.insertValues(
        int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof,
        la::RowMajor);
      SAn.insertValues(
        int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);

      check(&wf_IAn, ni);
      check(&wf_SAn, ni);
    }
  }

  // Compress all matrices after assembly
  A.compress();
  dGA.compress();
  rhs.compress();
  Mprj.compress();
  rhs_exact.compress();

  IA.compress();
  SA.compress();
  IAn.compress();
  SAn.compress();

  // ====== PIN ONE DOF TO REMOVE NULL SPACE (PERIODIC ONLY) ======
  // For periodic problems, pin the constant mode of cell 0 to enforce
  // zero mean constraint and remove the null space
  // This MUST be done AFTER compression because MatZeroRows requires assembled
  // matrix
  if (geometry::mesh2d::isPeriodic(mesh)) {
    const PetscInt dof_to_pin =
        static_cast<PetscInt>(dof_handler.getCellToDof()[0][0]);
    std::cout << "Mesh is periodic - pinning DOF " << dof_to_pin
              << " (constant mode of cell 0)\n";

    A.pinDof(dof_to_pin, 1.0);      // Set diagonal to 1.0, zero row and column
    rhs.setValue(dof_to_pin, 0.0);  // Set RHS entry to 0.0
    std::cout << "System modified (DOF pinned for periodicity)\n\n";
  }

  la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver.setOperators(A);
  solver.solve(rhs, x);

  la::Vector residual(dof_handler);
  A.vmult(x, residual);
  residual.add(-1.0, rhs);
  std::cout << "residual: " << residual.norm() << std::endl;

  la::Vector u_exact(dof_handler);

  // Risolve il sistema Mprj * u_exact = rhs_exact
  la::LinearSolver solver_mass(
      la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver_mass.setOperators(Mprj);

  // Solves Mprj * u_exact = rhs_exact
  solver_mass.solve(rhs_exact, u_exact);

  const auto errL2 = assemble::dg::computeError(dof_handler, x, u_exact, Mprj);
  const auto errH1 = assemble::dg::computeError(dof_handler, x, u_exact, dGA);

  double h = 0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
  }

  // Export Solution
  {
    std::cout << "Exporting solution..." << std::endl;
    std::filesystem::create_directories("output_vtk");

    geometry::MeshExporterSubmesh exporter(mesh, 10);
    exporter.attachVertexData(
        "u_h", postprocessing::projectSolutionSubmesh(
                   exporter, dof_handler, cell_manager, x));
    exporter.attachVertexData(
        "u_exact", postprocessing::projectSolutionSubmesh(
                       exporter, dof_handler, cell_manager, u_exact));
    exporter.save(
        "output_vtk/Laplacian_DG_2D_P" + std::to_string(order) + "_" +
        mesh_kind + "_" + std::to_string(mesh_index) + ".vtu");
  }

  return ProbInfo{.errL2 = errL2, .errH1 = errH1, .h = h};
}

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  if (argc < 4) {
    std::cout << "ERRROR: you must pass order, #lvls, mesh kind" << std::endl;
    printMeshKindOptions();
    return -1;
  }

  const index_t order = std::atoi(argv[1]);
  const index_t nlvls = std::atoi(argv[2]);
  const std::string mesh_kind(argv[3]);
  std::cout << "Selected parameters " << std::endl;
  std::cout << "order: " << order << std::endl;
  std::cout << "nlvls: " << nlvls << std::endl;
  std::cout << "mesh_kind: " << mesh_kind << std::endl;

  // ========== WEAK FORM FORMULATION ==========
  // Problem: DG Method for Laplacian problem with Exact Solution
  // Domain: [0,1] x [0,1] with Dirichlet or periodic boundary conditions
  // Mesh: Polygonal cells (Voronoi or agglomerated)
  // FE Space: Discontinuous Galerkin with modal tensor-product Legendre basis
  // on bounding box
  //
  // Exact Solution: u(x,y) = sin(2*pi*x)*sin(2*pi*y)
  // Forcing Term: f(x,y) = 8*pi^2*sin(2*pi*x)*sin(2*pi*y)
  //
  // Bilinear Forms (A = A_cell + A_interior + A_symmetric):
  //   A_cell:      a_K(u,v) = int_{K} grad(u) dot grad(v) dx
  //   A_interior:  a_int(u,v) = int_{dK^-} (bc*grad(u) dot n_hat)*v ds
  //   (interior average) A_symmetric: a_sym(u,v) = gamma*int_{dK^-} u*v ds
  //   (penalty term)
  //     where gamma = 10*order (penalty parameter)
  //     and bc = -1 on boundary (no neighbor), -0.5 on interior (has neighbor)
  //
  // Neighbor Coupling Terms:
  //   a_neigh_int: a_int_neigh(u,v) = 0.5*int_{e} (grad(u) dot n_hat)*v_neigh
  //   ds a_neigh_sym: a_sym_neigh(u,v) = -gamma*int_{e} u*v_neigh ds
  //     where e is the internal face
  //
  // Linear Forms (L = L_volume + L_boundary):
  //   L_volume: l(v) = int_{K} f*v dx
  //   L_bound:  l_bound(v) = int_{dK^-} u_exact*(gamma*v - grad(v) dot n_hat)
  //   ds (Dirichlet BC enforcement)
  //
  // Final Discrete Problem:
  //   Find u_h in V_h such that:
  //   A(u_h, v_h) = L(v_h)  for all v_h in V_h
  // ========================================

  const auto get_meshes = [&]() {
    if (mesh_kind == "tria") {
      return getCartesianMeshes<dim>(nlvls);
    } else if (mesh_kind == "poly_meshes") {
      return getPolyMeshes2D();
    } else if (mesh_kind == "kway_kmeans") {
      return getKWayMeshes(nlvls, mesh_kind);
    } else if (mesh_kind == "kway_metis") {
      return getKWayMeshes(nlvls, mesh_kind);
    } else if (mesh_kind == "bisect_metis") {
      return getBisectMeshes(nlvls, mesh_kind);
    } else if (mesh_kind == "bisect_kmeans") {
      return getBisectMeshes(nlvls, mesh_kind);
    } else if (mesh_kind == "bisect_gnn") {
      return getBisectMeshes(nlvls, mesh_kind);
    } else if (mesh_kind == "periodic_meshes") {
      return getPeriodicMeshes2D(nlvls);
    } else {
      std::cout << "ERROR: unknown mesh kind" << std::endl;
      printMeshKindOptions();
      std::exit(-1);
    }
  };

  const auto meshes = get_meshes();

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> DG_errors(meshes.size());
  std::vector<double> h_vec(meshes.size());

  std::cout << "Solving with P" << order << std::endl;

  for (std::size_t i = 0; i < meshes.size(); i++) {
    const auto info = solveAndComputeError(meshes[i], order, mesh_kind, i);

    L2_errors[i] = info.errL2;
    DG_errors[i] = info.errH1;
    h_vec[i] = info.h;

    std::cout << "Mesh diameter: " << h_vec[i] << std::endl;
    std::cout << "L2 Error for mesh number " << i + 1 << ": " << L2_errors[i]
              << std::endl;
    std::cout << "DG Error for mesh number " << i + 1 << ": " << DG_errors[i]
              << std::endl;
  }

  if (meshes.size() > 1) {
    const auto L2_conv_orders = postprocessing::computeOrder(L2_errors, h_vec);
    const auto DG_conv_orders = postprocessing::computeOrder(DG_errors, h_vec);
    std::cout << "L2 convergence orders: " << L2_conv_orders << std::endl;
    std::cout << "DG convergence orders: " << DG_conv_orders << std::endl;
  }

  return 0;
}
