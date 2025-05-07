#include "vulpes/timeintegration/thetamethodsolver.hpp"
#include <iostream>
#include <petscmat.h> // Include PETSc for MatAXPY

using namespace vulpes;

template <std::size_t Dim, typename real_t, typename index_t>
ThetaMethodSolver<Dim, real_t, index_t>::ThetaMethodSolver(
    real_t dt_,
    real_t theta_,
    real_t t0_,
    real_t T_,
    bool is_error_,
    fe::FeSpaceModalLegendreDQ<Dim>& fe_space_,
    const geometry::Mesh2D<real_t, index_t>& mesh_,
    std::shared_ptr<const la::SparseMatrix> M_,
    std::shared_ptr<const la::SparseMatrix> A_,
    std::shared_ptr<const la::SparseMatrix> Mprj_,
    ForcingFunction forcing_function_)
    : dt(dt_),
      theta(theta_),
      T(T_),
      is_error(is_error_),
      time(t0_),
      fe_space(fe_space_),
      mesh(mesh_),
      dof_handler(mesh_),
      cell_manager(mesh_, fe_space_),
      // NOTE:
      // non e` un unique pointer potete passarlo per copia o const reference
      // in questo caso passare come
      // copia + move costa come const referece + copy constructor
      // ma il secondo ha un comportamento piu` prevedibile
      M(std::move(M_)),
      A(std::move(A_)),
      Mprj(std::move(Mprj_)),
      LHS(dof_handler),
      RHS(dof_handler),
      u_old(dof_handler),
      u_h(dof_handler),
      F_new(dof_handler),
      int_error(0.0),
      forcing_function(std::move(forcing_function_)) {
    dof_handler.distributeDofs(fe_space_);
    assembleStaticSystem();
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::assembleStaticSystem() {
    LHS = *Mprj;
    // NOTE:
    // se vi serve un operazione tipo questa, aggiungete un metodo alla classe 
    // sparse matrix, non fate cosi`. Inoltre non state gestendo il possibile errore che 
    // la chiamata alla funzione ritorna.
    MatAXPY(LHS.getPetscMatrix(), dt * theta, A->getPetscMatrix(), DIFFERENT_NONZERO_PATTERN);
    MatAXPY(LHS.getPetscMatrix(), dt * theta, M->getPetscMatrix(), DIFFERENT_NONZERO_PATTERN);

    RHS = *Mprj;
    MatAXPY(RHS.getPetscMatrix(), -dt * (1.0 - theta), A->getPetscMatrix(), DIFFERENT_NONZERO_PATTERN);
    MatAXPY(RHS.getPetscMatrix(), -dt * (1.0 - theta), M->getPetscMatrix(), DIFFERENT_NONZERO_PATTERN);

    LHS.compress();
    RHS.compress();
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::setInitialCondition(const la::Vector& u0) {
    u_old = u0;
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::initialize() {
    computeForcingTerm(time, F_new);
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::step(real_t t) {
    std::cout << " - Time: " << t << std::endl;
    time = t;

    la::Vector F_old = F_new;
    computeForcingTerm(time, F_new);

    la::Vector rhs(dof_handler);
    RHS.vmult(u_old, rhs);
    rhs.add(dt * theta, F_new);
    rhs.add(dt * (1.0 - theta), F_old);

    // NOTE:
    // il solver potrebbe essere un membro della classe
    // cosi` che l'utente possa scegliere il metodo che vuole per risolvere 
    // il problema. potete, anzi vi consiglio, di cambiare come funziona il linear
    // solver: lasciate che il construttore non prenda nessun argomento e il 
    // metodo di soluzione possa essere cambiato in ogni momento con un metodo
    // simile all'attuale `init`
    la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver.setOperators(LHS);
    solver.solve(rhs, u_h);

    // NOTE:
    // il calcolo dell'errore non e` compito di questa classe
    if (is_error) {
        computeError(t);
    }

    u_old = u_h;
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::computeForcingTerm(real_t t, la::Vector& F) {
    F.zero();

    fe::FeExpressionFunctionWrapper<Dim> wrapper = forcing_function(t);
    
    fe::TrialFunction u(fe_space);
    fe::TestFunction v(fe_space);
    auto wf_f = wrapper * v;

    assemble::WeakFormIntegratorSimplexify integrator(
        mesh, cell_manager, std::tuple(&wf_f), std::tuple());

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
        integrator.integrate(cell_id);
        const auto& rhs_loc = integrator.getRhsIntegrals();
        const auto ii = dof_handler.getCellToDof()[cell_id].data();
        const Eigen::Index ndof = fe_space.getBasis().size();
        F.insertValues(&rhs_loc(0, 0), ii, ndof);
    }

    F.compress();
}

template <std::size_t Dim, typename real_t, typename index_t>
void ThetaMethodSolver<Dim, real_t, index_t>::computeError(real_t t) {
    std::cout << "[TODO] implement computeError(t = " << t << ")\n";
}

template <std::size_t Dim, typename real_t, typename index_t>
const la::Vector& ThetaMethodSolver<Dim, real_t, index_t>::getSolution() const {
    return u_h;
}

template <std::size_t Dim, typename real_t, typename index_t>
double ThetaMethodSolver<Dim, real_t, index_t>::getIntegratedError() const {
    return int_error;
}

// Explicit template instantiation
template class ThetaMethodSolver<2, double, int32_t>;

