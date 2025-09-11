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

#include <fstream>
#include <map>
#include <string>

#include <vulpes/geometry/agglomeration/gnn_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/kmeans_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/parmetis_agglomeration.hpp>
#include <vulpes/geometry/kmeans.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesh_metrics.hpp>

int main(int argc, char* argv[]) {
  //-----------------
  // Options
  //-------------
  using namespace vulpes::geometry;
  std::map<std::string, Mesh2D<double, int32_t>> meshes;
  vulpes::mpi::MpiHandle::init(&argc, &argv);
  // This is the values chosen in the paper
  double mult_fact = 0.2;
  int32_t n_direct_k_way = 50;

  //-------------------------------
  // Mesh loading
  //----------------------------
  std::string mesh_name =
      "/workspaces/vulpes/vulpes/geometry/mesh_examples/"
      "BrainCoronalNoHoles.vtu";
  Mesh2D<double, int32_t> mesh = mesh2d::read<double, int32_t>(mesh_name);

  //-----------------------------
  // KMeans
  //-----------------------------
  KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans(KMeansAlgType::Base);
  auto k_mesh =
      kmeans.agglomerate(mesh, MethodType::MultFactor, mult_fact).back();

  MeshExporter k_exp(k_mesh);
  k_exp.save("BrainNoHolesKMeansMultFact.vtu");

  meshes["Kmeans"] = k_mesh;
  //--------------------------
  // GNNAgglomeration
  //-------------------------
  std::string models_dir = "/workspaces/vulpes/vulpes/geometry/gnn_models/";

  GNNAgglomeration<Mesh2D<double, int32_t>> gnn_agg(models_dir, SAGEType::Base);
  auto gnn_mesh =
      gnn_agg.agglomerate(mesh, MethodType::MultFactor, mult_fact).back();

  MeshExporter g_exp(gnn_mesh);
  g_exp.save("BrainNoHolesGNNMultFact.vtu");

  meshes["Gnn"] = gnn_mesh;

  //----------------------------
  // Parmetis
  //------------------------------
  ParmetisAgglomeration<Mesh2D<double, int32_t>> parmetis_agg;
  auto parm_mesh =
      parmetis_agg.agglomerate(mesh, MethodType::DirectKWay, n_direct_k_way)
          .back();

  MeshExporter p_exp(parm_mesh);
  p_exp.save("BrainNoHolesParmetisMultFact.vtu");

  meshes["Parmetis"] = parm_mesh;

  //----------------
  // Metrics computation
  //----------------------
  std::string filename = "BrainMetrics.csv";
  std::ofstream file(filename, std::ostream::app);

  file << "CircleRatio,AreaToPerimeterRatio,UniformityFactor,"
          "VolumeDifference,Model"
       << std::endl;

  for (auto& [key, value] : meshes) {
    MeshMetrics mesh_metrics(value);
    auto metrics = mesh_metrics.getMetrics();

    for (size_t i = 0; i < metrics[0].size(); i++) {
      file << metrics[MetricId::CircleRatioID][i] << ','
           << metrics[MetricId::AreaPerimeterRatioID][i] << ','
           << metrics[MetricId::UniformityFactorID][i] << ','
           << metrics[MetricId::VolumeDifferenceID][i] << ',' << key
           << std::endl;
    }
  }

  return 0;
}
