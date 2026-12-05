// Regression against reference snapshots generated with VTK 9.3.0.
#include <gtest/gtest.h>
#include <sstream>
#include <array>
#include <algorithm>
#include <utility>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <vtkVersion.h>
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qfree.hpp"

namespace {
using namespace vulpes;
using namespace vulpes::geometry;
using Id = int32_t;
using Exp = std::array<Id, 3>;
namespace fs = std::filesystem;

// One labelled record per line; connectivity is kept in its original order.
template<class R>
void row(std::ostream& out, const char* name, const R& r) {
  out << name << ' ' << r.size();
  for (const auto& x : r) out << ' ' << x;
  out << '\n';
}
template<class M>
void connectivity(std::ostream& out, const char* name, const M& m) {
  out << name << ' ' << m.size() << '\n';
  for (decltype(m.size()) i = 0; i < m.size(); ++i) row(out, "row", m[i]);
}
template<class Derived>
void matrix(std::ostream& out, const char* name, const Eigen::MatrixBase<Derived>& m) {
  out << name << ' ' << m.rows() << ' ' << m.cols();
  for (Eigen::Index i = 0; i < m.rows(); ++i)
    for (Eigen::Index j = 0; j < m.cols(); ++j) {
      if (!std::isfinite(m(i,j))) throw std::runtime_error("Nonfinite matrix entry");
      out << ' ' << m(i,j);
    }
  out << '\n';
}
void check(double a, double b, const char* what) {
  if (!std::isfinite(a) || !std::isfinite(b) ||
      std::abs(a-b) > 1e-10 + 1e-8 * std::max(std::abs(a),std::abs(b)))
    throw std::runtime_error(std::string(what) + ": " + std::to_string(a) + " vs " + std::to_string(b));
}
template<int D>
std::vector<Exp> powers(int degree) {
  std::vector<Exp> result;
  for (Id a=0;a<=degree;++a) for (Id b=0;b<=degree-a;++b)
    for (Id c=0;c<=(D==3 ? degree-a-b : 0);++c) result.push_back({a,b,c});
  return result;
}
template<int D>
using Vec = Eigen::Matrix<double,D,1>;

template<int D, int S, class Points, class Indices>
std::vector<double> integrate(const Points& points, const Indices& simplices,
                              const std::vector<Exp>& exps) {
  const auto rule = qrule::QuadratureLibrary<S,double>::getRule(qrule::QuadratureElemType::Simplex, 5);
  std::vector<double> result(exps.size(),0.0);
  for (Eigen::Index t=0;t<simplices.cols();++t) {
    const Vec<D> p = points.col(simplices(0,t));
    Eigen::Matrix<double,D,S> J;
    for (int j=0;j<S;++j) J.col(j)=points.col(simplices(j+1,t))-p;
    double jac;
    if constexpr (D==S) jac=std::abs(J.determinant());
    else if constexpr (S==1) jac=J.col(0).norm();
    else jac=J.col(0).cross(J.col(1)).norm();
    for (const auto& q:rule->nodes) {
      const Vec<D> x=p+J*Eigen::Map<const Vec<S>>(q.point.data());
      for (size_t k=0;k<exps.size();++k) {
        double v=jac*q.weight;
        for (int j=0;j<D;++j) v*=std::pow(x[j],exps[k][j]);
        result[k]+=v;
      }
    }
  }
  return result;
}

template<int D, class Mesh>
void snapshot(const Mesh& mesh, std::ostream& out) {
  const auto& pts=mesh.getVertexes();
  const auto& fv=mesh.getFacetToVtxMap();
  const auto& fc=mesh.getFacetToCellMap();
  const auto& cf=mesh.getCellToFacetMap();
  out << "dimension " << D << "\nvertices " << pts.size() << "\nfacets " << fv.size()
      << "\ncells " << mesh.numCells() << '\n';
  for (const auto& p:pts) matrix(out,"vertex",p);
  connectivity(out,"cell_vertices",mesh.getCellToVtxMap());
  connectivity(out,"cell_facets",cf);
  connectivity(out,"facet_vertices",fv);
  connectivity(out,"facet_cells",fc);
  connectivity(out,"vertex_cells",mesh.getVtxToCellMap());
  connectivity(out,"dual_graph",mesh.getDualMap());
  if constexpr(D==3) {
    const auto& ev=mesh.getEdgeToVtxMap();
    connectivity(out,"edge_vertices",ev);
    connectivity(out,"edge_cells",mesh.getEdgeToCellMap());
    connectivity(out,"cell_edges",mesh.getCellToEdgeMap());
    for (const auto& e:ev) out << "edge_length " << (pts[e[0]]-pts[e[1]]).norm() << '\n';
  }
  for (int d=0;d<=D;++d) {
    const auto& tags=mesh.getMeshTags().tags[d];
    std::map<std::string,std::vector<Id>> ordered(tags.begin(),tags.end());
    for (const auto& [name,values]:ordered) {
      out << "tag " << d << ' ' << std::quoted(name) << '\n'; row(out,"values",values);
    }
  }
  const auto exps=powers<D>(4), basis=powers<D>(2);
  double total=0,boundary=0;
  for (Id c=0;c<mesh.numCells();++c) {
    out << "cell " << c << '\n';
    Cell<D,double,Id> cell(mesh,c,CellInitNormals | CellInitLocalMaps |
        CellInitBBox | CellInitDiameter | CellInitMeasure | CellInitBarycenter | CellInitFaceDiameter);
    if (!(cell.measure()>0)) throw std::runtime_error("Nonpositive cell measure");
    total+=cell.measure();
    out << "measure " << cell.measure() << "\ndiameter " << cell.diameter()
        << "\nfrontier_measure " << cell.frontierMeasure() << '\n';
    matrix(out,"cell_points",cell.vtxs()); matrix(out,"barycenter",cell.barycenter());
    matrix(out,"bbox",cell.bbox());
    matrix(out,"normals",cell.normals()); matrix(out,"face_measures",cell.faceMeasures());
    matrix(out,"face_diameters",cell.faceDiam());
    if constexpr(D==3) {
      connectivity(out,"local_faces",cell.faces());
      std::map<std::pair<Id,Id>,std::pair<int,int>> incidence;
      for(Id f=0;f<cell.nfaces();++f) {
        const auto face=cell.faces()[f];
        for(decltype(face.size()) j=0;j<face.size();++j) {
          const Id a=face[j], b=face[(j+1)%face.size()];
          auto& count=incidence[{std::min(a,b),std::max(a,b)}];
          ++count.first; count.second+=a<b ? 1 : -1;
        }
      }
      for(const auto& [edge,count]:incidence)
        if(count.first!=2 || count.second!=0)
          throw std::runtime_error("Open or inconsistently oriented cell boundary");
    }
    Simplexify<D> simplex(cell,true);
    const auto& sp=simplex.getPointList();
    const auto sm=integrate<D,D>(sp,simplex.getSimplexesList(),exps);
    row(out,"simplex_volume_moments",sm);
    const auto [qm,fm]=[&]() {
      if constexpr(D==2) return qfree::integrateMonomialsQFree2D<true>(cell,Id(4));
      else return qfree::integrateMonomialsQFree3D<true,false>(cell,Id(4));
    }();
    std::map<Exp,double> moments;
    std::vector<double> qvalues;
    for (size_t k=0;k<exps.size();++k) {
      const auto [a,b,d]=exps[k];
      double v;
      if constexpr(D==2) v=qm(a,b); else v=qm(a,b,d);
      check(v,sm[k],"Volume moment mismatch"); moments[exps[k]]=v; qvalues.push_back(v);
    }
    row(out,"qfree_volume_moments",qvalues);
    check(moments.at({0,0,0}),cell.measure(),"Cell measure mismatch");
    Vec<D> flux=Vec<D>::Zero(); double divergence=0;
    for (Id f=0;f<cell.nfaces();++f) {
      out << "local_face " << f << '\n';
      const auto sub=simplex.getSubsimplexesListFacet(f);
      const auto sf=integrate<D,D-1>(sp,sub,exps);
      std::vector<double> qf;
      for (size_t k=0;k<exps.size();++k) {
        const auto [a,b,d]=exps[k]; double v;
        if constexpr(D==2) v=fm(a,b,f); else v=fm(a,b,d,f);
        check(v,sf[k],"Face moment mismatch"); qf.push_back(v);
      }
      row(out,"simplex_face_moments",sf); row(out,"qfree_face_moments",qf);
      const auto n=cell.normals().col(f);
      check(n.norm(),1.0,"Normal norm"); check(qf[0],cell.faceMeasures()[f],"Face measure mismatch");
      Vec<D> face_center;
      flux+=qf[0]*n;
      for(int j=0;j<D;++j) {
        Exp e{0,0,0}; e[j]=1;
        const auto k=std::find(exps.begin(),exps.end(),e)-exps.begin();
        divergence+=n[j]*qf[k];
        face_center[j]=qf[k]/qf[0];
      }
      matrix(out,"face_barycenter",face_center);
      if(fc[cf[c][f]][1]==Mesh::UNDEF) boundary+=qf[0];
    }
    matrix(out,"normal_flux",flux); out << "divergence_flux " << divergence << '\n';
    check(flux.norm(),0.0,"Constant flux"); check(divergence,D*cell.measure(),"Divergence theorem");
    // Degree-two physical monomial basis: local mass and stiffness matrices
    // derived from the integrated moments (not a separate FE assembly call).
    Eigen::MatrixXd mass(basis.size(),basis.size()), stiff=mass;
    for(size_t i=0;i<basis.size();++i) for(size_t j=0;j<basis.size();++j) {
      Exp e{}; for(int k=0;k<D;++k) e[k]=basis[i][k]+basis[j][k];
      mass(i,j)=moments.at(e); stiff(i,j)=0;
      for(int k=0;k<D;++k) if(basis[i][k] && basis[j][k]) {
        auto p=e; p[k]-=2; stiff(i,j)+=basis[i][k]*basis[j][k]*moments.at(p);
      }
    }
    matrix(out,"monomial_mass",mass); matrix(out,"monomial_stiffness",stiff);
  }
  out << "total_measure " << total << "\nboundary_measure " << boundary << '\n';
}

// Compare the schema-1 snapshot record by record. Integer and topology
// records are exact; floating-point records use absolute + relative tolerance.
// This deliberately also detects changes in entity ordering.
void compareSnapshots(std::istream& reference, std::istream& current) {
  const std::map<std::string, int> numericRecords{
      {"vertex",2},{"edge_length",0},{"measure",0},{"diameter",0},
      {"frontier_measure",0},{"cell_points",2},{"barycenter",2},
      {"bbox",2},{"normals",2},{"face_measures",2},{"face_diameters",2},
      {"simplex_volume_moments",1},{"qfree_volume_moments",1},
      {"simplex_face_moments",1},{"qfree_face_moments",1},
      {"face_barycenter",2},{"normal_flux",2},{"divergence_flux",0},
      {"monomial_mass",2},{"monomial_stiffness",2},
      {"total_measure",0},{"boundary_measure",0}};
  std::string expected, actual, context;
  size_t line = 0;
  while (std::getline(reference, expected)) {
    ++line;
    SCOPED_TRACE("Reference line " + std::to_string(line) + " " + context);
    ASSERT_TRUE(static_cast<bool>(std::getline(current, actual)))
        << "Current snapshot ended early";
    std::istringstream a(expected), b(actual);
    std::string label, other;
    ASSERT_TRUE(static_cast<bool>(a >> label));
    ASSERT_TRUE(static_cast<bool>(b >> other));
    ASSERT_EQ(label, other);
    if (label == "cell" || label == "local_face") context = expected;
    const auto it = numericRecords.find(label);
    if (it == numericRecords.end()) {
      ASSERT_EQ(expected, actual);
      continue;
    }
    for (int i = 0; i < it->second; ++i) {
      size_t x, y;
      ASSERT_TRUE(static_cast<bool>(a >> x));
      ASSERT_TRUE(static_cast<bool>(b >> y));
      ASSERT_EQ(x,y);
    }
    size_t entry = 0;
    std::string x, y;
    while (a >> x) {
      ASSERT_TRUE(static_cast<bool>(b >> y));
      size_t nx = 0, ny = 0;
      const double v = std::stod(x, &nx), w = std::stod(y, &ny);
      ASSERT_EQ(nx,x.size()); ASSERT_EQ(ny,y.size());
      ASSERT_TRUE(std::isfinite(v) && std::isfinite(w));
      ASSERT_NEAR(v,w,1e-10 + 1e-8 * std::max(std::abs(v),std::abs(w)))
          << label << " entry " << entry;
      ++entry;
    }
    ASSERT_FALSE(static_cast<bool>(b >> y)) << "Extra numeric entry";
  }
  ASSERT_TRUE(reference.eof());
  ASSERT_FALSE(static_cast<bool>(std::getline(current, actual)))
      << "Extra record: " << actual;
}

void testMesh(const char* name, int dim) {
  const fs::path data = fs::path(VULPES_SOURCE_DIR)/"test/data/mesh";
  const auto input = data/name;
  const auto path = data/"vtk93_reference"/(input.stem().string()+".txt");
  std::ifstream reference(path);
  ASSERT_TRUE(reference.is_open()) << path;
  std::string header;
  ASSERT_TRUE(static_cast<bool>(std::getline(reference,header)));
  ASSERT_EQ(header,"schema 1");
  ASSERT_TRUE(static_cast<bool>(std::getline(reference,header)));
  ASSERT_EQ(header,"vtk 9.3.0");
  ASSERT_TRUE(static_cast<bool>(std::getline(reference,header)));
  ASSERT_EQ(header,std::string("mesh ")+name);
  std::stringstream current;
  current << std::setprecision(std::numeric_limits<double>::max_digits10);
  ASSERT_NO_THROW(([&]() {
    if (dim == 2) snapshot<2>(mesh2d::read<double,Id>(input.string()),current);
    else snapshot<3>(mesh3d::readVTU<double,Id>(input.string()),current);
  }()));
  compareSnapshots(reference,current);
}

TEST(MeshReadPolyhedral, Tetra48) { testMesh("mesh_tet_48.vtu",3); }
TEST(MeshReadPolyhedral, Agglomerated48) { testMesh("mesh_tet_48p.vtu",3); }
TEST(MeshReadPolyhedral, Voronoi64) { testMesh("voro_cubes/Mesh_cube_poly_64.vtu",3); }
} // namespace
