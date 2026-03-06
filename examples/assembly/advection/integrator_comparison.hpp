#ifndef VULPES_EXAMPLES_ASSEMBLY_ADVECTION_INTEGRATOR_COMPARISON_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_ADVECTION_INTEGRATOR_COMPARISON_HPP_

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include "vulpes/la/vector.hpp"
#include "vulpes/timeintegration/butcher_tables.hpp"
#include "vulpes/timeintegration/dae/imex.hpp"

namespace advection_example {

// Comparison report between RK4 and RK4IMEX integrators
struct IntegratorComparisonReport {
  std::vector<double> times;
  std::vector<double> solution_differences;  // L2 norm of (u_rk4 - u_imex)
  std::vector<double> relative_errors;       // % difference
  double max_difference = 0.0;
  std::size_t step_of_max_difference = 0;

  void print() const {
    std::cout << "\n=== RK4 vs RK4IMEX Integrator Comparison ===" << std::endl;
    std::cout << std::setw(12) << "Time" << std::setw(20) << "||u_RK4 - u_IMEX||_2"
              << std::setw(15) << "% Difference" << std::endl;
    std::cout << std::string(50, '-') << std::endl;

    for (std::size_t i = 0; i < times.size(); ++i) {
      std::cout << std::scientific << std::setprecision(3) << std::setw(12)
                << times[i] << std::setw(20) << solution_differences[i]
                << std::setw(15) << relative_errors[i] << std::endl;
    }

    std::cout << "\nMax difference: " << std::scientific << std::setprecision(6)
              << max_difference << " at step " << step_of_max_difference
              << " (t = " << times[step_of_max_difference] << ")" << std::endl;
    std::cout << std::endl;
  }
};

// Compare two integrators running in parallel
template <typename RK4Type, typename VectorType>
IntegratorComparisonReport compareIntegrators(
    const VectorType& u_initial,
    const vulpes::la::SparseMatrix& M,
    const vulpes::la::SparseMatrix& A,
    const std::function<void(double, vulpes::la::Vector&)>& force_func,
    double t_initial,
    double t_final,
    double dt,
    std::size_t num_snapshots = 5) {
  using vulpes::timeintegration::RK4IMEX;
  using vulpes::timeintegration::TimeIntegratorDIRKIMEX;
  using RK4IMEXIntegrator = TimeIntegratorDIRKIMEX<RK4IMEX>;

  IntegratorComparisonReport report;
  report.times.reserve(num_snapshots);
  report.solution_differences.reserve(num_snapshots);
  report.relative_errors.reserve(num_snapshots);

  // Create both integrators  
  RK4Type rk4(t_initial, t_final, dt, u_initial, M, A, force_func);
  RK4IMEXIntegrator imex(t_initial, t_final, dt, u_initial, M, A, force_func);

  std::cout << "\nRunning parallel comparison of RK4 vs RK4IMEX..." << std::endl;
  std::cout << "time step size: " << dt << ", final time: " << t_final << std::endl;

  // Time stepping with synchronized snapshots
  std::size_t step = 0;
  while (rk4.getTime() < t_final && imex.getTime() < t_final) {
    rk4.step();
    imex.step();
    ++step;
    
    // Capture snapshot at regular intervals
    double time_ratio = (rk4.getTime() - t_initial) / (t_final - t_initial);
    std::size_t snapshot_index = static_cast<std::size_t>(std::round(time_ratio * (num_snapshots - 1)));
    
    // Check if we should capture snapshot
    if (snapshot_index < num_snapshots && 
        (report.times.empty() || snapshot_index > report.times.size() - 1)) {
      
      vulpes::la::Vector diff(rk4.getSolution().getLocAndGlobSize());
      diff.copy(rk4.getSolution());
      diff.add(-1.0, imex.getSolution());

      double l2_diff = std::sqrt(vulpes::la::dot(diff, diff));
      double u_norm_rk4 = std::sqrt(vulpes::la::dot(rk4.getSolution(), rk4.getSolution()));
      double rel_error = (u_norm_rk4 > 1e-14) ? 100.0 * l2_diff / u_norm_rk4 : 0.0;

      report.times.push_back(rk4.getTime());
      report.solution_differences.push_back(l2_diff);
      report.relative_errors.push_back(rel_error);

      if (l2_diff > report.max_difference) {
        report.max_difference = l2_diff;
        report.step_of_max_difference = report.times.size() - 1;
      }
    }
  }

  return report;
}

}  // namespace advection_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_ADVECTION_INTEGRATOR_COMPARISON_HPP_
