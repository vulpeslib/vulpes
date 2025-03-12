// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

#include <chrono>
#include <iostream>

#include "vulpes/assemble/integrator_gauss.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

namespace internal {
// in Matlab monomials are ordered in tensor order
// instead we order them by exponent sum
// here we compute the permutation matrix of this correspondence
Eigen::PermutationMatrix<-1, -1> computePermutationMatrix(int32_t order) {
  const auto ndof = (order + 1) * (order + 2) / 2;
  std::size_t idx = 0;
  Eigen::VectorXi p(ndof);
  for (int i = 0; i < order + 1; ++i) {
    for (int j = 0; j < order + 1; ++j) {
      if (i + j > order) {
        continue;
      }
      p(idx++) = vulpes::monomial::getLinearIndex<2, int32_t>({i, j});
    }
  }
  Eigen::PermutationMatrix<-1, -1> P;
  P.indices() = p;
  return P;
}
}  // namespace internal

int main(int argc, char* argv[]) {
  using namespace vulpes;
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  using namespace std::chrono;
  mpi::MpiHandle::init(&argc, &argv);
  //
  const auto mesh = geometry::mesh2d::read<real_t, index_t>(
      "/workspaces/vulpes/test/data/Mesh_P_20.vtk");

  const index_t order = 2;
  const auto P = internal::computePermutationMatrix(order);

  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> half(0.5);
  fe::FeExpressionConstant<Dim> minus(-1.0);
  fe::FeExpressionCellConstant<Dim> gamma(
      [order](const auto& fe_values, const auto& cells) {
        const auto& cell = *cells[fe_values.getCellId()];
        const auto face_id = fe_values.getFaceId();
        const double penalty = 10.0 * order * order;
        const double Cinv = cell.measure() / cell.faceKb()[face_id];
        const double facet_diam = cell.faceDiam()[face_id];
        const double p_this = penalty * Cinv * (facet_diam / cell.measure());
        if (fe_values.hasFaceNeigh()) {
          const auto neigh_cell_id = fe_values.neighValues().getCellId();
          const auto& neigh_cell = *cells[neigh_cell_id];
          const auto neigh_face_id = fe_values.neighValues().getFaceId();
          const double Cinv_neigh =
              neigh_cell.measure() / neigh_cell.faceKb()[neigh_face_id];
          const double p_neigh =
              penalty * Cinv_neigh * (facet_diam / neigh_cell.measure());
          return std::max(p_this, p_neigh);
        } else {
          return p_this;
        }
      });
  fe::FeExpressionCellConstant<Dim> bc([](const auto& fe_values, const auto&) {
    return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
  });
  // fe::FeExpressionFunctionWrapper<Dim> force([](const auto& pt) {
  //   static constexpr double pi2 = 2.0 * M_PI;
  //   return 2. * (pi2 * pi2) * std::sin(pi2 * pt[0]) * std::cos(pi2 * pt[1]);
  // });
  auto n = fe::normal(fe_space);
  auto gradugradv = fe::inner(fe::grad(u), fe::grad(v));
  // auto wf_F = force * v;
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  assemble::WeakFormIntegratorSimplexify integrator_simplexify(
      mesh, dof_handler, std::tuple(&gradugradv),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  std::cout << "dof_handler.getCellToDof()" << std::endl;
  std::cout << dof_handler.getCellToDof() << std::endl;

  la::SparseMatrix stiff(dof_handler), IA(dof_handler), SA(dof_handler),
      A(dof_handler), dGA(dof_handler);
  const Eigen::Index ndof = fe_space.getBasis().size();
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integrator_simplexify.integrate(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id].data();
    const auto& I = integrator_simplexify.getIntegrals();
    {
      Eigen::Map<const Eigen::MatrixXd> Aloc(&I(0, 0, 0), ndof, ndof);
      const Eigen::MatrixXd Aloc_matlab = P.transpose() * Aloc * P;
      A.insertValues(Aloc_matlab.data(), ii, ii, ndof);
      dGA.insertValues(Aloc_matlab.data(), ii, ii, ndof);
      stiff.insertValues(Aloc_matlab.data(), ii, ii, ndof);
    }
    const auto& IF = integrator_simplexify.getFaceIntegrals();
    {
      Eigen::Map<const Eigen::MatrixXd> IAloc(&IF(0, 0, 0), ndof, ndof);
      const Eigen::MatrixXd IAloc_matlab = P.transpose() * IAloc * P;
      IA.insertValues(IAloc_matlab.data(), ii, ii, ndof);
      A.insertValues(IAloc_matlab.data(), ii, ii, ndof);
      A.insertValues(IAloc_matlab.data(), ii, ii, ndof, true);
    }
    {
      Eigen::Map<const Eigen::MatrixXd> SAloc(&IF(0, 0, 1), ndof, ndof);
      const Eigen::MatrixXd SAloc_matlab = P.transpose() * SAloc * P;
      SA.insertValues(SAloc_matlab.data(), ii, ii, ndof);
      dGA.insertValues(SAloc_matlab.data(), ii, ii, ndof);
      A.insertValues(SAloc_matlab.data(), ii, ii, ndof);
    }

    const auto& IFn = integrator_simplexify.getFaceIntegralsNeigh();
    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      {
        Eigen::Map<const Eigen::MatrixXd> IAnloc(&IFn(0, 0, 2, ni), ndof, ndof);
        const Eigen::MatrixXd IAnloc_matlab = P.transpose() * IAnloc * P;
        IA.insertValues(IAnloc_matlab.data(), ii, iin, ndof);
        A.insertValues(IAnloc_matlab.data(), ii, iin, ndof);
        A.insertValues(IAnloc_matlab.data(), iin, ii, ndof, true);
      }

      {
        Eigen::Map<const Eigen::MatrixXd> SAnloc(&IFn(0, 0, 3, ni), ndof, ndof);
        const Eigen::MatrixXd SAnloc_matlab = P.transpose() * SAnloc * P;
        SA.insertValues(SAnloc_matlab.data(), ii, iin, ndof);
        A.insertValues(SAnloc_matlab.data(), ii, iin, ndof);
        dGA.insertValues(SAnloc_matlab.data(), ii, iin, ndof);
      }
    }
  }
  A.compress();
  IA.compress();
  SA.compress();
  dGA.compress();
  stiff.compress();

  const std::string path = "/workspaces/vulpes/test/data/";
  {
    const auto stiff_glob_ref =
        io::readCSVToEigenMatrix(path + "stiff_glob.txt");
    const auto stiff_dense = stiff.toDense();
    const double err_stiff =
        (stiff_dense - stiff_glob_ref).cwiseAbs().maxCoeff();
    std::cout << "err:" << err_stiff << std::endl;
  }

  {
    const auto IAglob_ref = io::readCSVToEigenMatrix(path + "IA_glob.txt");
    const auto IA_dense = IA.toDense();
    const double errIA = (IA_dense + IAglob_ref).cwiseAbs().maxCoeff();
    std::cout << "err:" << errIA << std::endl;
  }

  {
    const auto SAglob_ref = io::readCSVToEigenMatrix(path + "SA_glob.txt");
    const auto SA_dense = SA.toDense();
    const double errSA = (SA_dense - SAglob_ref).cwiseAbs().maxCoeff();
    std::cout << "err:" << errSA << std::endl;
  }

  {
    const auto dGAglob_ref = io::readCSVToEigenMatrix(path + "dGA_glob.txt");
    const auto dGA_dense = dGA.toDense();
    const double errdGA = (dGA_dense - dGAglob_ref).cwiseAbs().maxCoeff();
    std::cout << "err:" << errdGA << std::endl;
  }

  {
    const auto Aglob_ref = io::readCSVToEigenMatrix(path + "A_glob.txt");
    const auto A_dense = A.toDense();
    const double errA = (A_dense - Aglob_ref).cwiseAbs().maxCoeff();
    std::cout << "err:" << errA << std::endl;
  }

  return 0;
}
