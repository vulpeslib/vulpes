#include <iostream>
#include <vector>

#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkIntArray.h>
#include <vtkNew.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkSmartPointer.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLPolyDataWriter.h>
#include <vtkXMLUnstructuredGridWriter.h>

#include <vulpes/geometry/kmeans.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>

using namespace vulpes::geometry;

int main(int argc, char* argv[]) {
  // Creation of a fine mesh
  // Mesh generation

  auto dist_rect = dist2d::RectangleDistance<double>({-1.0, 0}, {1.0, 2.0});
  auto dist_circle1 = dist2d::CircleDistance<double>({-1, 2}, 1);
  auto dist_circle2 = dist2d::CircleDistance<double>({1, 2}, 1);
  auto dist = dist_rect | dist_circle1 | dist_circle2;

  std::vector<Point<double, 2>> fixed_points = {
      {-1.0, 0.0}, {1.0, 0.0}, {1, 1}, {-1, 1}, {0, 2}};

  Mesh2D<double, int32_t> mesh = polymesher::mesh(dist, 200, fixed_points);

  size_t n_cells = mesh.numCells();

  std::vector<Cell2D<double>> cell_v;
  cell_v.reserve(n_cells);
  for (size_t i = 0; i < n_cells; i++) {
    cell_v.emplace_back(mesh, i, CellInitBarycenter);
  }

  Eigen::Matrix<double, 2, Eigen::Dynamic> centroid_mat(2, n_cells);
  for (size_t i = 0; i < n_cells; i++) {
    centroid_mat.col(i) = cell_v[i].barycenter();
  }

  // KMeans clustering
  KMeansNaive<double, 2> kmeans(
      Eigen::Map<const Eigen::Matrix<double, 2, Eigen::Dynamic>>(
          centroid_mat.data(), centroid_mat.rows(), centroid_mat.cols()),
      15, 1000);

  kmeans.fit();
  auto old_to_new_cells = kmeans.getLabels();

  // Apply kmeans
  // Save the labelled fine mesh

  vtkNew<vtkUnstructuredGrid> vtk_unstructured_grid;
  vtkNew<vtkPoints> points;

  for (const auto& point : mesh.getVertexes()) {
    points->InsertNextPoint(point[0], point[1], 0.0);
  }
  vtk_unstructured_grid->SetPoints(points);

  vtkNew<vtkCellArray> cells;
  for (int cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    const auto cell = mesh.getCellToVtxMap().getRow(cell_id);
    std::vector<vtkIdType> vtk_ids(cell.size());
    for (int i = 0; i < cell.size(); ++i) {
      vtk_ids[i] = static_cast<vtkIdType>(cell[i]);
    }

    cells->InsertNextCell(vtk_ids.size(), vtk_ids.data());
  }
  vtk_unstructured_grid->SetCells(VTK_POLYGON, cells);

  // Cluster IDs (cell data)
  vtkNew<vtkIntArray> cluster_labels;
  cluster_labels->SetName("ClusterID");
  cluster_labels->SetNumberOfComponents(1);
  cluster_labels->SetNumberOfTuples(n_cells);

  // Explicitly cast size_t labels to int for VTK
  for (vtkIdType i = 0; i < static_cast<vtkIdType>(n_cells); ++i) {
    cluster_labels->SetValue(i, static_cast<int>(old_to_new_cells[i]));
  }

  vtk_unstructured_grid->GetCellData()->AddArray(cluster_labels);
  vtk_unstructured_grid->GetCellData()->SetScalars(cluster_labels);

  // Save mesh in .vtu file
  vtkNew<vtkXMLUnstructuredGridWriter> writer;
  writer->SetFileName("LabelledFineMesh.vtu");
  writer->SetInputData(vtk_unstructured_grid);
  writer->Write();

  std::cout << "Mesh with clusters exported to LabelledFineMesh.vtu"
            << std::endl;

  // Agglomerate it

  std::vector<int> labels(old_to_new_cells.size());
  std::transform(
      old_to_new_cells.begin(), old_to_new_cells.end(), labels.begin(),
      [](size_t val) { return static_cast<int>(val); });

  std::cout << mesh.getFacetToCellMap().size() << std::endl;
  auto agg_mesh = mesh.agglomerate(labels);

  // Save the agglomerated version
  MeshExporter exp(agg_mesh);
  exp.save("AgglomeratedMesh.vtu");

  return 0;
}
