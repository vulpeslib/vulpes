#include <iostream>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesh_vtk_reader.hpp>
#include <vulpes/geometry/gnn_agglomeration.hpp>

int main(){
    using namespace vulpes::geometry;

    std::string filename = "/workspaces/vulpes/vulpes/geometry/mesh_occlusions/inclusions_4.vtk";
    std::string models_dir =  "/workspaces/vulpes/vulpes/geometry/gnn_models/";

    auto mesh = VTKReader<Mesh2D<double, int32_t>>(filename);

    GNNAgglomeration<Mesh2D<double, int32_t>, SAGEType::Heterogeneous> gnn_agglomeration(mesh, models_dir);

    auto agg_mesh = gnn_agglomeration.bisectNRef(2);
    MeshExporter exporter(agg_mesh);
    exporter.save("gnn_hetero.vtu");

    return 0;
}