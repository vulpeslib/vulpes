#include "vulpes/timeintegration/thetamethodsolver.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/geometry/mesh.hpp"

using namespace vulpes;

constexpr std::size_t Dim = 2;
using real_t = double;
using index_t = int32_t;

int main(int argc, char* argv[]) {
    
    mpi::MpiHandle::init(&argc, &argv);

    // 1. Mesh
    auto mesh = geometry::mesh2d::rectangle<real_t, index_t>({0, 0}, {1, 1}, {32, 32}, false);

    // 2. FE space
    std::size_t order = 1;
    fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
    dofs::DofHandler dof_handler(mesh);
    dof_handler.distributeDofs(fe_space);
    assemble::CellManager cell_manager(mesh, fe_space);

    // 3. Assembla matrici M, A, Mprj
    fe::TrialFunction u(fe_space);
    fe::TestFunction v(fe_space);
    auto wf_mass = u * v;
    auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
    auto wf_proj = u * v;

    assemble::WeakFormIntegratorQFree integrator(mesh, cell_manager,
        std::tuple(&wf_stiff, &wf_mass, &wf_proj), std::tuple());

    la::SparseMatrix A(dof_handler), M(dof_handler), Mprj(dof_handler);
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
        integrator.integrate(cell_id);
        const auto& I = integrator.getIntegrals();
        const auto ii = dof_handler.getCellToDof()[cell_id].data();
        const Eigen::Index ndof = fe_space.getBasis().size();

        A.insertValues(&I(0, 0, 0), ii, ii, ndof);
        M.insertValues(&I(0, 0, 1), ii, ii, ndof);
        Mprj.insertValues(&I(0, 0, 2), ii, ii, ndof);
    }

    A.compress(); M.compress(); Mprj.compress();

    // 4. Parametri tempo
    double dt = 0.01;
    double T = 1.0;
    double t0 = 0.2;
    double theta = 0.5;  // Crank-Nicolson

    // 5. Funzione di forcing coerente con soluzione esatta
    auto f_xt = [](const Eigen::Vector<double, 2>& pt, double t) {
        double x = pt[0], y = pt[1];
        return std::sin(M_PI * x) * std::sin(M_PI * y) *
               (std::cos(t) + 2 * M_PI * M_PI * std::sin(t));
    };

    // 6. Inizializza u(x,y,t0) = sin(pi x) sin(pi y) sin(t0)
    fe::FeExpressionFunctionWrapper<2> u0_expr(
        [t0](const Eigen::Vector<double, 2>& pt) {
            return std::sin(M_PI * pt[0]) * std::sin(M_PI * pt[1]) * std::sin(t0);
        }, order);

    fe::TestFunction v0(fe_space);
    auto wf_rhs0 = u0_expr * v0;

    assemble::WeakFormIntegratorSimplexify integrator_rhs(
        mesh, cell_manager, std::tuple(&wf_rhs0), std::tuple());

    la::Vector rhs0(dof_handler), u0(dof_handler);
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
        integrator_rhs.integrate(cell_id);
        const auto& rhs_loc = integrator_rhs.getRhsIntegrals();
        const auto ii = dof_handler.getCellToDof()[cell_id].data();
        const Eigen::Index ndof = fe_space.getBasis().size();
        rhs0.insertValues(&rhs_loc(0, 0), ii, ndof);
    }
    rhs0.compress();

    la::LinearSolver solver_proj(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver_proj.setOperators(Mprj);
    solver_proj.solve(rhs0, u0);

    // 7. Instantiate and launch solver
    ThetaMethodSolver<Dim, real_t, index_t> solver(
        dt, theta, t0, T, true, fe_space, mesh,
        std::make_shared<const la::SparseMatrix>(M),
        std::make_shared<const la::SparseMatrix>(A),
        std::make_shared<const la::SparseMatrix>(Mprj),
        f_xt);

    solver.setInitialCondition(u0);
    solver.initialize();

    for (double t = t0 + dt; t <= T + 1e-10; t += dt) {
        solver.step(t);
    }

    const auto& u_final = solver.getSolution();

    // 8. Soluzione esatta al tempo finale
    fe::FeExpressionFunctionWrapper<2> u_exact_expr(
        [T](const Eigen::Vector<double, 2>& pt) {
            return std::sin(M_PI * pt[0]) * std::sin(M_PI * pt[1]) * std::sin(T);
        },
        order);

    la::Vector rhs_exact(dof_handler), u_exact(dof_handler);
    auto wf_rhs_exact = u_exact_expr * v0;

    assemble::WeakFormIntegratorSimplexify integrator_proj(
        mesh, cell_manager, std::tuple(&wf_rhs_exact), std::tuple());

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
        integrator_proj.integrate(cell_id);
        const auto& rhs = integrator_proj.getRhsIntegrals();
        const auto ii = dof_handler.getCellToDof()[cell_id].data();
        const Eigen::Index ndof = fe_space.getBasis().size();
        rhs_exact.insertValues(&rhs(0, 0), ii, ndof);
    }
    rhs_exact.compress();

    solver_proj.solve(rhs_exact, u_exact);

    // 9. Calcolo errore
    double L2_error = assemble::dg::computeError(dof_handler, u_final, u_exact, Mprj);
    std::cout << "\n✅ L2 error at T = " << T << ": " << L2_error << "\n";

    return 0;
}
