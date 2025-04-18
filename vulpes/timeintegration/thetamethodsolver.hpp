#ifndef VULPES_HEAT_THETAMETHODSOLVER_HPP
#define VULPES_HEAT_THETAMETHODSOLVER_HPP

#include <memory>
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

// Move `using namespace vulpes;` here to apply globally in this file
using namespace vulpes;


template <std::size_t Dim, typename real_t, typename index_t>
class ThetaMethodSolver {
public:
    using ForcingFunction = std::function<double(const Eigen::Vector<double, Dim>&, double)>;

    ThetaMethodSolver(double dt,
                      double theta,
                      double t0,
                      double T,
                      bool is_error,
                      fe::FeSpaceModalLegendreDQ<Dim>& fe_space,
                      const geometry::Mesh2D<real_t, index_t>& mesh,
                      std::shared_ptr<const la::SparseMatrix> M,
                      std::shared_ptr<const la::SparseMatrix> A,
                      std::shared_ptr<const la::SparseMatrix> Mprj,
                      ForcingFunction forcing_function);

    void setInitialCondition(const la::Vector& u0);
    void initialize();            // Forcing at t=0
    void step(double t);          // Advance one time step

    const la::Vector& getSolution() const;
    double getIntegratedError() const;

private:
    double dt_;
    double theta_;
    double T_;
    bool is_error_;
    double time_;  // Internal time

    fe::FeSpaceModalLegendreDQ<Dim>& fe_space_;
    const geometry::Mesh2D<real_t, index_t>& mesh_;
    dofs::DofHandler<geometry::Mesh2D<real_t, index_t>> dof_handler_;
    assemble::CellManager<geometry::Mesh2D<real_t, index_t>, fe::FeSpaceModalLegendreDQ<Dim>> cell_manager_;

    std::shared_ptr<const la::SparseMatrix> M_;
    std::shared_ptr<const la::SparseMatrix> A_;
    std::shared_ptr<const la::SparseMatrix> Mprj_;

    la::SparseMatrix LHS_;
    la::SparseMatrix RHS_;
    la::Vector u_old_;
    la::Vector u_h_;
    la::Vector F_new_;
    double int_error_;

    ForcingFunction forcing_function_;

    void assembleStaticSystem();
    void computeForcingTerm(double t, la::Vector& F);
    void computeError(double t);
};


#endif // VULPES_HEAT_THETAMETHODSOLVER_HPP