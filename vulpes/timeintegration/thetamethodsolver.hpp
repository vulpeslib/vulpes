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


// NOTE:
// 1. bisognerebbe aggiungere la formattazione del codice
// 2. dovreste seguire alcune convenzioni della libreria
//    - gli attributi delle classi iniziano con "m_"
//    - i nomi dei parametri non hanno il trailing "_"
//    - non c'e` il copyright con gli autori all'inizio del file
//    - non ci sono i namespaces
//    - non c'e` documentazione (ma per ora va bene cosi` si mette piu` avanti)
// 3. perche` passate le matrici come shared pointer se si possono passare come (const) reference?
// 4. il time-stepper implementato cosi` ha due grossi problemi
//    4.1 forte coupling con componenti di altre classi. idealmente il coupling tra le 
//        componenti dovrebbe essere sempre il piu` basso possibile. In pratica, dovete
//        cercare di usare il minor numero di altre classi possibili: un time-stepper per 
//        funzionare dovrebbe necessitare solo di vettori e matrici, non gli dovrebbe 
//        interessare niente dello spazione a elementi finiti o della mesh. Queste parti
//        sono di assemblaggio e dovrebbero essere fatte da un'altra parte
//    4.2 poca generalizzazione. l'idea del time-stepper e` generica ed e` un ottimo 
//        punto dove usare il polymorphismo (dinamico o statico, in questo caso forse meglio 
//        dinamico). Invece, questa classe non si presta a cambiamenti e generalizzazioni.
//        Un'idea puo` essere
//        - una classe base astratta TimeStepper
//          che risolve il problema Mu' + Au = F
//        - classe figlia RungeKuttaStepper (comprende il theta method)
//          -> genera automaticamente il butcher table dato un enum
//        - classe figlia BdfStepper
// 5. vedi file *.cpp



template <std::size_t Dim, typename real_t, typename index_t>
class ThetaMethodSolver {
public:
    using ForcingFunction = std::function<fe::FeExpressionFunctionWrapper<Dim>(real_t)>;

    ThetaMethodSolver(real_t dt_,
                      real_t theta_,
                      real_t t0_,
                      real_t T_,
                      bool is_error_,
                      fe::FeSpaceModalLegendreDQ<Dim>& fe_space_,
                      const geometry::Mesh2D<real_t, index_t>& mesh_,
                      std::shared_ptr<const la::SparseMatrix> M_,
                      std::shared_ptr<const la::SparseMatrix> A_,
                      std::shared_ptr<const la::SparseMatrix> Mprj_,
                      ForcingFunction forcing_function_);

    void setInitialCondition(const la::Vector& u0);
    void initialize();            // Forcing at t=0
    void step(real_t t);          // Advance one time step

    const la::Vector& getSolution() const;
    double getIntegratedError() const;

private:
    /* Here we define all the main elements needed for the Time Integration:
        - t0: initial time instant of the interval (in general, equal to 0)
        - T: final time instant of the interval
        - u0: initial Cauchy condition (already discretized as a Vector)
        - theta: double, ranged in [0,1]
        - dt: time discretization step of the interval [t0,T]
        - f:  right hand side term of the original heat equation
        */
    real_t t0;
    real_t dt;
    real_t theta;
    real_t T;
    bool is_error;
    real_t time;  

    fe::FeSpaceModalLegendreDQ<Dim>& fe_space;
    const geometry::Mesh2D<real_t, index_t>& mesh;
    dofs::DofHandler<geometry::Mesh2D<real_t, index_t>> dof_handler;
    assemble::CellManager<geometry::Mesh2D<real_t, index_t>, fe::FeSpaceModalLegendreDQ<Dim>> cell_manager;

    std::shared_ptr<const la::SparseMatrix> M;
    std::shared_ptr<const la::SparseMatrix> A;
    std::shared_ptr<const la::SparseMatrix> Mprj;

    la::SparseMatrix LHS;
    la::SparseMatrix RHS;
    la::Vector u_old;
    la::Vector u_h;
    la::Vector F_new;
    double int_error;

    ForcingFunction forcing_function;

    void assembleStaticSystem();
    void computeForcingTerm(real_t t, la::Vector& F);
    void computeError(real_t t);
};


#endif // VULPES_HEAT_THETAMETHODSOLVER_HPP