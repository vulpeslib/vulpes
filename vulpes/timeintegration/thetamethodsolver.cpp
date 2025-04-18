#include "vulpes/timeintegration/thetamethodsolver.hpp"
#include <iostream>
#include <petscmat.h> // Include PETSc for MatAXPY

using namespace vulpes;

template <std::size_t Dim, typename real_t, typename index_t>
ThetaMethodSolver<Dim, real_t, index_t>::ThetaMethodSolver(
    double dt,
    double theta,
    double t0,
    double T,
    bool is_error,
    fe::FeSpaceModalLegendreDQ<Dim>& fe_space,
    const geometry::Mesh2D<real_t, index_t>& mesh,
    std::shared_ptr<const la::SparseMatrix> M,
    std::shared_ptr<const la::SparseMatrix> A,
    std::shared_ptr<const la::SparseMatrix> Mprj,
    ForcingFunction forcing_function)
    : dt_(dt),
      theta_(theta),
      T_(T),
      is_error_(is_error),
      time_(t0),
      fe_space_(fe_space),
      mesh_(mesh),
      dof_handler_(mesh),
      cell_manager_(mesh, fe_space),
      M_(std::move(M)),
      A_(std::move(A)),
      Mprj_(std::move(Mprj)),
      LHS_(dof_handler_),
      RHS_(dof_handler_),
      u_old_(dof_handler_),
      u_h_(dof_handler_),
      F_new_(dof_handler_),
      int_error_(0.0),
      forcing_function_(std::move(forcing_function)) {
    dof_handler_.distributeDofs(fe_space_);
    assembleStaticSystem();
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::assembleStaticSystem() {
    LHS_ = *Mprj_;
    MatAXPY(LHS_.getPetscMatrix(), dt_ * theta_, A_->getPetscMatrix(), DIFFERENT_NONZERO_PATTERN);
    MatAXPY(LHS_.getPetscMatrix(), dt_ * theta_, M_->getPetscMatrix(), DIFFERENT_NONZERO_PATTERN);

    RHS_ = *Mprj_;
    MatAXPY(RHS_.getPetscMatrix(), -dt_ * (1.0 - theta_), A_->getPetscMatrix(), DIFFERENT_NONZERO_PATTERN);
    MatAXPY(RHS_.getPetscMatrix(), -dt_ * (1.0 - theta_), M_->getPetscMatrix(), DIFFERENT_NONZERO_PATTERN);

    LHS_.compress();
    RHS_.compress();
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::setInitialCondition(const la::Vector& u0) {
    u_old_ = u0;
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::initialize() {
    computeForcingTerm(time_, F_new_);
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::step(double t) {
    std::cout << " - Time: " << t << std::endl;
    time_ = t;

    la::Vector F_old = F_new_;
    computeForcingTerm(time_, F_new_);

    la::Vector rhs(dof_handler_);
    RHS_.vmult(u_old_, rhs);
    rhs.add(dt_ * theta_, F_new_);
    rhs.add(dt_ * (1.0 - theta_), F_old);

    la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver.setOperators(LHS_);
    solver.solve(rhs, u_h_);

    if (is_error_) {
        computeError(t);
    }

    u_old_ = u_h_;
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::computeForcingTerm(double t, la::Vector& F) {
    F.zero();

    fe::FeExpressionFunctionWrapper<Dim> wrapper(
        [this, t](const Eigen::Vector<double, Dim>& pt) {
            return forcing_function_(pt, t);
        },
        fe_space_.order());

    fe::TrialFunction u(fe_space_);
    fe::TestFunction v(fe_space_);
    auto wf_f = wrapper * v;

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh_, cell_manager_, std::tuple(&wf_f), std::tuple());

    for (index_t cell_id = 0; cell_id < mesh_.numCells(); ++cell_id) {
        integrator.integrate(cell_id);
        const auto& rhs_loc = integrator.getRhsIntegrals();
        const auto ii = dof_handler_.getCellToDof()[cell_id].data();
        const Eigen::Index ndof = fe_space_.getBasis().size();
        F.insertValues(&rhs_loc(0, 0), ii, ndof);
    }

    F.compress();
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::computeError(double t) {
    std::cout << "[TODO] implement computeError(t = " << t << ")\n";
}

template <std::size_t Dim, typename real_t, typename index_t>
const la::Vector& ThetaMethodSolver<Dim, real_t, index_t>::getSolution() const {
    return u_h_;
}

template <std::size_t Dim, typename real_t, typename index_t>
double ThetaMethodSolver<Dim, real_t, index_t>::getIntegratedError() const {
    return int_error_;
}

// Explicit template instantiation
template class ThetaMethodSolver<2, double, int32_t>;

