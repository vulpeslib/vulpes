

#ifndef VULPES_GEOMETRY_MESH_VTK_READER_HPP_
#define VULPES_GEOMETRY_MESH_VTK_READER_HPP_

#include <iostream>
#include <string>
#include <string_view>

#include <vtkUnstructuredGridReader.h>
#include <vtkXMLUnstructuredGridReader.h>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/geometry/mesh.hpp"

// NOTE: TODO: this code is very similar to the functions
// - mesh2d::read in mesh_2d.hpp
// - mesh3d::readVTU in mesh_3d.hpp
// if you need extra features, you should change these functions.
// This code is considered duplicate, please remove it.

/*
enum class VTKDataStructureType { UnstructuredGrid };

template <
    typename MeshType,
    VTKDataStructureType VTK_DS_t = VTKDataStructureType::UnstructuredGrid>
MeshType VTKReader(const std::string& filename);
*/
namespace vulpes {
namespace geometry {

vtkSmartPointer<vtkUnstructuredGrid> VTKLoader(const std::string& filename) {
  if (filename.ends_with(".vtu")) {
    auto reader = vtkSmartPointer<vtkXMLUnstructuredGridReader>::New();
    reader->Update();
    return reader->GetOutput();
  } else if (filename.ends_with(".vtk")) {
    auto reader = vtkSmartPointer<vtkUnstructuredGridReader>::New();
    reader->SetFileName(filename.c_str());
    reader->Update();
    return reader->GetOutput();
  } else {
    std::cerr << "Unsopported format" << std::endl;
    return {};
  }
}

template <typename MeshType>
MeshType VTKReader(const std::string& filename) {
  constexpr size_t cells_tags_idx = MeshType::self_dim;
  //---------------------------------------
  // We read the vtkUnstructuredGrid from the vtk
  //----------------------------------------

  auto grid = VTKLoader(filename);
  //-----------------------
  // We extract points
  //-----------------------------
  auto points = grid->GetPoints();
  size_t n_points = points->GetNumberOfPoints();
  size_t n_components = MeshType::self_dim;

  // int data_type = points->GetData()->GetDataType();

  std::vector<typename MeshType::SelfPoint> vertexes;
  typename MeshType::SelfPoint self_point;

  for (size_t i = 0; i < n_points; i++) {
    auto p = points->GetPoint(i);

    for (size_t j = 0; j < n_components; j++) {
      self_point(j, 0) =
          static_cast<typename MeshType::float_t>(p[j]);  // Do i need to cast??
    }

    vertexes.push_back(self_point);
  }

  //----------------------------
  // We extract the cells
  //-------------------------
  auto cells = grid->GetCells();

  auto data = cells->GetData();
  auto ptr = data->GetPointer(0);
  auto total_size = data->GetNumberOfTuples();

  typename MeshType::CellToVtxMapUncompressed cell_to_vtx;

  // size_t n_cells = cells->GetNumberOfCells();

  vtkIdType index = 0;

  while (index < total_size) {
    vulpes::datastructure::SmallVector<typename MeshType::index_t, 16>
        small_vect;

    vtkIdType n_ids = ptr[index++];

    for (vtkIdType i = 0; i < n_ids; i++) {
      small_vect.push_back(
          static_cast<typename MeshType::index_t>(
              ptr[index++]));  // Again do i have to cast?
    }
    cell_to_vtx.push_back(small_vect);
  }

  //-----------------
  // We extract the tags
  //------------------------
  // In a vtk file there can be only points data and celldata
  // We'll insert the tags on the mesh with the same name of they have in vtk
  auto cells_data = grid->GetCellData();
  auto n_cells_arrays = cells_data->GetNumberOfArrays();

  MeshTag<MeshType::self_dim> mesh_tag;

  // Cells tags occupy the last cell of the array
  for (int i = 0; i < n_cells_arrays; i++) {
    std::string tag_name = cells_data->GetArrayName(i);

    assert(cells_data->GetArray(i)->GetNumberOfComponents() == 1);
    auto cur_array_ptr = cells_data->GetArray(i);
    auto n_elems = cur_array_ptr->GetNumberOfTuples();

    for (int64_t j = 0; j < n_elems; j++) {
      auto ptr = cur_array_ptr->GetTuple(j);
      mesh_tag.tags[cells_tags_idx][tag_name].push_back(
          static_cast<size_t>(
              *ptr));  // We don't need to convert if the type is the same
    }
  }

  return MeshType(
      vertexes, cell_to_vtx.template compress<typename MeshType::index_t>(),
      mesh_tag);
}

//------------------------
// VTK visulitation
//------------------------

// NOTE: TODO: this code is very similar to the class MeshExporter
// If you need extra features, you should change the MeshExporter class.
// This code is considered duplicate, please remove it.

template <typename MeshType, typename IndexType>
void VTKExportLabelledMesh(
    const MeshType& mesh, const std::vector<IndexType>& labels, const std::string& filename) {
  auto n_cells = mesh.numCells();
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
    cluster_labels->SetValue(i, static_cast<int>(labels[i]));
  }

  vtk_unstructured_grid->GetCellData()->AddArray(cluster_labels);
  vtk_unstructured_grid->GetCellData()->SetScalars(cluster_labels);

  // Save mesh in .vtu file
  vtkNew<vtkXMLUnstructuredGridWriter> writer;
  writer->SetFileName(filename.c_str());
  writer->SetInputData(vtk_unstructured_grid);
  writer->Write();
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_VTK_READER_HPP_
