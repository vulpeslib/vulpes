#ifndef VULPES_EXAMPLES_ASSEMBLY_ADVECTION_EXPORT_UTILS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_ADVECTION_EXPORT_UTILS_HPP_

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "examples/assembly/advection/rk4_integrator.hpp"
#include "examples/assembly/advection/dg_assembly.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/postprocessing/project_solution.hpp"

namespace advection_example {

// Export solution snapshots to a single VTU file with time-labeled fields
inline void exportSnapshots(
    const std::vector<RK4Integrator::Snapshot>& snapshots,
    const MeshType& mesh,
    const DGAssembly& dg_assembly,
    const vulpes::la::Vector& u_final,
    const vulpes::la::Vector& u_exact_final,
    const std::string& mesh_kind,
    std::size_t mesh_index,
    std::size_t order) {
  namespace postproc = vulpes::postprocessing;

  std::filesystem::create_directories("output_vtk");
  vulpes::geometry::MeshExporterSubmesh exporter(mesh, 10);

  const auto& dof_handler = dg_assembly.getContext().dof_handler;
  const auto& cell_manager = dg_assembly.getContext().cell_manager;
  
  // Attach each snapshot with time label
  for (const auto& [t, u_snapshot] : snapshots) {
    std::string field_name =
        "u_t" + std::to_string(static_cast<int>(t * 1000)) + "ms";
    exporter.attachVertexData(
        field_name, 
        postproc::projectSolutionSubmesh(
            exporter, dof_handler, cell_manager, u_snapshot));
  }

  // Attach exact solution at final time
  exporter.attachVertexData(
      "u_exact_final",
      postproc::projectSolutionSubmesh(
          exporter, dof_handler, cell_manager, u_exact_final));

  // Attach error field (numerical solution minus exact solution at final time)
  vulpes::la::Vector u_error(dof_handler);
  u_error.copy(u_final);
  u_error.add(-1.0, u_exact_final);
  exporter.attachVertexData(
      "error_final",
      postproc::projectSolutionSubmesh(
          exporter, dof_handler, cell_manager, u_error));

  exporter.save(
      "output_vtk/Advection_DG_2D_P" + std::to_string(order) + "_" +
      mesh_kind + "_" + std::to_string(mesh_index) + "_snapshots.vtu");
}

// Export mesh reference
inline void exportMesh(
    const MeshType& mesh,
    const std::string& mesh_kind,
    std::size_t mesh_index) {
  std::filesystem::create_directories("output_vtk");
  vulpes::geometry::MeshExporter mesh_exporter(mesh);
  mesh_exporter.save(
      "output_vtk/Advection_DG_2D_Mesh_" + mesh_kind + "_" +
      std::to_string(mesh_index) + ".vtu");
}

}  // namespace advection_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_ADVECTION_EXPORT_UTILS_HPP_
