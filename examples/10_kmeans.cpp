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

int main() {
  using namespace vulpes::geometry;

  // Mesh generation
  auto dist_rect = dist2d::RectangleDistance<double>({-1.0, 0}, {1.0, 2.0});
  auto dist_circle1 = dist2d::CircleDistance<double>({-1, 2}, 1);
  auto dist_circle2 = dist2d::CircleDistance<double>({1, 2}, 1);
  auto dist = dist_rect | dist_circle1 | dist_circle2;

  std::vector<Point<double, 2>> fixed_points = {
      {-1.0, 0.0}, {1.0, 0.0}, {1, 1}, {-1, 1}, {0, 2}};

  Mesh2D<double, int32_t> mesh = polymesher::mesh(dist, 100, fixed_points);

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
      10, 1000);

  kmeans.fit();

  auto labels = kmeans.getLabels();

  // Save the cluster centroids  in a .vtu file
  auto cluster_centers = kmeans.getCentroids();

  vtkNew<vtkPoints> cc_points;
  cc_points->SetNumberOfPoints(cluster_centers.cols());

  for (vtkIdType i = 0; i < cluster_centers.cols(); i++) {
    std::array<double, 3> ctr{
        ctr[0] = cluster_centers.col(i)[0], ctr[1] = cluster_centers.col(i)[1],
        ctr[2] = 0};
    cc_points->InsertPoint(i, ctr.data());
  }

  std::cout << cc_points->GetNumberOfPoints() << std::endl;

  // We construct the vtk mesh
  vtkNew<vtkPolyData> cc_cloud;
  cc_cloud->SetPoints(cc_points);

  // Save centroids position in .vtp file
  vtkNew<vtkXMLPolyDataWriter> cc_writer;
  cc_writer->SetFileName("kmeans_cc_cloud.vtp");
  cc_writer->SetInputData(cc_cloud);
  cc_writer->Write();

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
  for (vtkIdType i = 0; i < static_cast<vtkIdType>(n_cells); ++i) {
    cluster_labels->SetValue(i, labels[i]);
  }
  vtk_unstructured_grid->GetCellData()->AddArray(cluster_labels);
  vtk_unstructured_grid->GetCellData()->SetScalars(cluster_labels);

  // Print some information about the vtk mesh
  auto cellData = vtk_unstructured_grid->GetCellData();
  std::cout << "CellData arrays in the mesh:" << std::endl;
  for (int i = 0; i < cellData->GetNumberOfArrays(); ++i) {
    std::cout << " - " << cellData->GetArrayName(i) << std::endl;
  }

  // Save mesh in .vtu file
  vtkNew<vtkXMLUnstructuredGridWriter> writer;
  writer->SetFileName("kmeans_example.vtu");
  writer->SetInputData(vtk_unstructured_grid);
  writer->Write();

  std::cout << "Mesh with clusters exported to kmeans_example.vtu" << std::endl;

  return 0;
}
