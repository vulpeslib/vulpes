#include <array>
#include <functional>
#include <iostream>

#include <vulpes/la/linear_solver.hpp>
#include <vulpes/la/sparse_matrix.hpp>
#include <vulpes/la/vector.hpp>
#include <vulpes/utils/vvutils.hpp>

using namespace vulpes;

namespace internal {
template <typename T>
bool checkButcherTable(const T& t) {
  std::cout << "Checking table is well formed" << std::endl;
  const double b_sum = std::accumulate(t.b.begin(), t.b.end(), 0.0);
  const bool b_sum_1 = (std::abs(b_sum - 1.) < 1e-14);
  if (!b_sum_1) {
    std::cout << "ERROR: b_sum_1" << std::endl;
    return false;
  }
  for (std::size_t i = 0; i < T::n_stages; ++i) {
    const auto Arow = std::accumulate(t.A[i].begin(), t.A[i].end(), 0.0);
    const bool A_row_sum_c = (std::abs(Arow - t.c[i]) < 1e-14);
    if (!A_row_sum_c) {
      std::cout << "ERROR: A_row_sum_c " << i << std::endl;
      return false;
    }
  }
  return true;
}

template <typename T, std::size_t N>
constexpr std::array<T, N + 1> padStartArray(const std::array<T, N>& input) {
  std::array<T, N + 1> result{};
  for (std::size_t i = 0; i < N; ++i) {
    result[i + 1] = input[i];
  }
  return result;
}

template <typename T, std::size_t N>
constexpr std::array<std::array<T, N + 1>, N + 1> padTopLeftMat(
    const std::array<std::array<T, N>, N>& input) {
  std::array<std::array<T, N + 1>, N + 1> result{};
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      result[i + 1][j + 1] = input[i][j];
    }
  }
  return result;
}

}  // namespace internal

template <std::size_t S>
struct ButcherTable {
  using ArrayType = std::array<double, S>;
  using MatrixType = std::array<std::array<double, S>, S>;
  static inline constexpr std::size_t n_stages = S;
  static inline constexpr MatrixType A = {};
  static inline constexpr ArrayType b = {};
  static inline constexpr ArrayType c = {};
};

template <std::size_t S>
struct ButcherTableIMEX {
  static inline constexpr std::size_t n_stages = S;
  using ArrayType = ButcherTable<S>::ArrayType;
  using MatrixType = ButcherTable<S>::MatrixType;
  static inline constexpr bool has_implicit_part = false;
  static inline constexpr bool has_explicit_part = false;
  static inline constexpr MatrixType A_ex = {};
  static inline constexpr ArrayType b_ex = {};
  static inline constexpr MatrixType A_im = {};
  static inline constexpr ArrayType b_im = {};
  static inline constexpr ArrayType c = {};
};

struct ForwardEuler : ButcherTable<1> {
  static inline constexpr MatrixType A = {{0}};
  static inline constexpr ArrayType b = {1};
  static inline constexpr ArrayType c = {0};
};

struct BackwardEuler : ButcherTable<1> {
  static inline constexpr MatrixType A = {{1}};
  static inline constexpr ArrayType b = {1};
  static inline constexpr ArrayType c = {1};
};

struct MidPoint : ButcherTable<2> {
  static inline constexpr MatrixType A = {{{0, 0}, {0.5, 0.}}};
  static inline constexpr ArrayType b = {0, 1.};
  static inline constexpr ArrayType c = {0, 0.5};
};

struct Heun : ButcherTable<2> {
  static inline constexpr MatrixType A = {{{0, 0}, {1., 0.}}};
  static inline constexpr ArrayType b = {0.5, 0.5};
  static inline constexpr ArrayType c = {0, 1.0};
};

struct RalstonOrder2 : ButcherTable<2> {
  static inline constexpr MatrixType A = {{{0, 0}, {2. / 3., 0.}}};
  static inline constexpr ArrayType b = {0.25, 0.75};
  static inline constexpr ArrayType c = {0, 2. / 3};
};

struct CrankNicolson : ButcherTable<2> {
  static inline constexpr MatrixType A = {{{0, 0}, {.5, .5}}};
  static inline constexpr ArrayType b = {.5, .5};
  static inline constexpr ArrayType c = {0, 1.};
};

struct RalstonOrder3 : ButcherTable<3> {
  static inline constexpr MatrixType A = {
      {{0, 0, 0}, {0.5, 0, 0}, {0, 0.75, 0}}};
  static inline constexpr ArrayType b = {2. / 9., 1. / 3., 4. / 9.};
  static inline constexpr ArrayType c = {0, .5, .75};
};

struct SSPRK3 : ButcherTable<3> {
  static inline constexpr MatrixType A = {
      {{0, 0, 0}, {1., 0, 0}, {0.25, 0.25, 0}}};
  static inline constexpr ArrayType b = {1. / 6., 1. / 6., 2. / 3.};
  static inline constexpr ArrayType c = {0, 1., .5};
};

struct RK4 : ButcherTable<4> {
  static inline constexpr MatrixType A = {
      {{0, 0, 0, 0}, {0.5, 0, 0, 0}, {0, 0.5, 0, 0}, {0, 0, 1., 0}}};
  static inline constexpr ArrayType b = {1. / 6., 1. / 3., 1. / 3., 1. / 6.};
  static inline constexpr ArrayType c = {0, 0.5, 0.5, 1.0};
};

struct LobattoIIIC : ButcherTable<3> {
  static inline constexpr MatrixType A = {
      {{0, 0, 0}, {.25, .25, 0}, {0.0, 1.0, 0.0}}};
  static inline constexpr ArrayType b = {1. / 6., 4. / 6., 1. / 6.};
  static inline constexpr ArrayType c = {0, 0.5, 1.0};
};

// Diagonally Implicit Runge-Kutta Methods for Ordinary Differential Equations.
// A Review. Christopher A. Kennedy, Mark H. Carpenter
// https://ntrs.nasa.gov/api/citations/20160005923/downloads/20160005923.pdf
struct CeschinoKunzmann3 : ButcherTable<3> {
  static inline constexpr MatrixType A = {
      {{0, 0, 0}, {.25, .25, 0}, {1. / 6., 4. / 6., 1. / 6.}}};
  static inline constexpr ArrayType b = {1. / 6., 4. / 6., 1. / 6.};
  static inline constexpr ArrayType c = {0, 0.5, 1.0};
};

struct CeschinoKunzmann4 : ButcherTable<4> {
  static inline constexpr MatrixType A = {
      {{0, 0, 0, 0},
       {1. / 6., 1. / 6., 0, 0},
       {1. / 12., 0.5, 1. / 12., 0},
       {1. / 8., 3. / 8., 3. / 8., 1. / 8.}}};
  static inline constexpr ArrayType b = {1. / 8., 3. / 8., 3. / 8., 1. / 8.};
  static inline constexpr ArrayType c = {0, 1. / 3., 2. / 3., 1.0};
};

struct Miller3 : ButcherTable<3> {
  static inline constexpr MatrixType A = {
      {{1, 0, 0}, {-1. / 12., 5. / 12., 0}, {0, 0.75, 0.25}}};
  static inline constexpr ArrayType b = {0.0, 0.75, 0.25};
  static inline constexpr ArrayType c = {1., 1. / 3., 1.0};
};

// Analysis and implementation of TR-BDF2
// M.E. Hosea a, L.F. Shampine
struct TRBDF2 : ButcherTable<3> {
  static inline constexpr double gamma = 0.58578643762690495124;
  static inline constexpr double d = 0.29289321881345247562;
  static inline constexpr double w = 0.3535533905932737622;
  static inline constexpr MatrixType A = {{{0, 0, 0}, {d, d, 0}, {w, w, d}}};
  static inline constexpr ArrayType b = {w, w, d};
  static inline constexpr ArrayType c = {0.0, gamma, 1.0};
};

struct LstableDIRK : ButcherTable<4> {
  static inline constexpr MatrixType A = {
      {{0.5, 0, 0, 0},
       {1. / 6., 1. / 2., 0, 0},
       {-0.5, 0.5, 0.5, 0.0},
       {1.5, -1.5, 0.5, 0.5}}};
  static inline constexpr ArrayType b = {1.5, -1.5, 0.5, 0.5};
  static inline constexpr ArrayType c = {0.5, 2. / 3., 0.5, 1.};
};

template <typename PlainButcher>
struct ExplicitButcherIMEX : ButcherTableIMEX<PlainButcher::n_stages> {
  static inline constexpr std::size_t n_stages = PlainButcher::n_stages;
  using ArrayType = ButcherTable<n_stages>::ArrayType;
  using MatrixType = ButcherTable<n_stages>::MatrixType;
  static inline constexpr bool has_explicit_part = true;
  static inline constexpr MatrixType A_ex = PlainButcher::A;
  static inline constexpr ArrayType b_ex = PlainButcher::b;
  static inline constexpr ArrayType c = PlainButcher::c;
};

template <typename PlainButcher>
struct ImplicitButcherIMEX : ButcherTableIMEX<PlainButcher::n_stages + 1> {
  static inline constexpr std::size_t n_stages = PlainButcher::n_stages + 1;
  using ArrayType = ButcherTable<n_stages>::ArrayType;
  using MatrixType = ButcherTable<n_stages>::MatrixType;
  static inline constexpr bool has_implicit_part = true;
  static inline constexpr MatrixType A_im =
      internal::padTopLeftMat(PlainButcher::A);
  static inline constexpr ArrayType b_im =
      internal::padStartArray(PlainButcher::b);
  static inline constexpr ArrayType c =
      internal::padStartArray(PlainButcher::c);
};

struct ForwardEulerIMEX : ExplicitButcherIMEX<ForwardEuler> {};
struct HeunIMEX : ExplicitButcherIMEX<Heun> {};
struct SSPRK3IMEX : ExplicitButcherIMEX<SSPRK3> {};
struct RK4IMEX : ExplicitButcherIMEX<RK4> {};

struct BackwardEulerIMEX : ImplicitButcherIMEX<BackwardEuler> {};
struct CrankNicolsonIMEX : ImplicitButcherIMEX<CrankNicolson> {};
struct LobattoIIICIMEX : ImplicitButcherIMEX<LobattoIIIC> {};
struct CeschinoKunzmann3IMEX : ImplicitButcherIMEX<CeschinoKunzmann3> {};
struct CeschinoKunzmann4IMEX : ImplicitButcherIMEX<CeschinoKunzmann4> {};
struct Miller3IMEX : ImplicitButcherIMEX<Miller3> {};
struct LstableDIRKIMEX : ImplicitButcherIMEX<LstableDIRK> {};
struct TRBDF2IMEX : ImplicitButcherIMEX<TRBDF2> {};

template <typename ButcherTableType>
class TimestepperDIRKIMEX {
  static inline constexpr std::size_t n_stages = ButcherTableType::n_stages;
  static constexpr bool FSAL =
      (ButcherTableType::c.back() == 1.0) &&
      (ButcherTableType::A_ex.back() == ButcherTableType::b_ex) &&
      (ButcherTableType::A_im.back() == ButcherTableType::b_im);

 public:
  using real_t = PetscScalar;

  using NonlinearPartFunc =
      std::function<void(const la::Vector&, real_t, la::Vector&)>;
  using ForceFunc = std::function<void(real_t, la::Vector&)>;

  TimestepperDIRKIMEX(
      real_t initial_time,
      real_t final_time,
      real_t step_size,
      const la::Vector& initial_condition,
      const la::SparseMatrix& mass_matrix,
      const la::SparseMatrix& linear_op,
      const NonlinearPartFunc& non_linear_op,
      const ForceFunc& force_func)
      : m_initial_time(initial_time),
        m_final_time(final_time),
        m_step_size(step_size),
        m_time(m_initial_time),
        m_solution(initial_condition),
        m_mass_matrix(mass_matrix),
        m_linear_op(linear_op),
        m_non_linear_op(non_linear_op),
        m_force_func(force_func),
        m_force_eval(initial_condition.getLocAndGlobSize()),
        m_stage_sol(initial_condition.getLocAndGlobSize()),
        m_internal_stages_sum_im(initial_condition.getLocAndGlobSize()),
        m_stage_rhs_ex(initial_condition.getLocAndGlobSize()),
        m_stage_rhs_im(initial_condition.getLocAndGlobSize()),
        m_non_linear_stage_eval(initial_condition.getLocAndGlobSize()),
        m_tmp(initial_condition.getLocAndGlobSize()),
        m_stage_operator(mass_matrix, MAT_DO_NOT_COPY_VALUES) {
    static_assert(ButcherTableType::has_explicit_part);
    initialize();
  }

  TimestepperDIRKIMEX(
      real_t initial_time,
      real_t final_time,
      real_t step_size,
      const la::Vector& initial_condition,
      const la::SparseMatrix& mass_matrix,
      const la::SparseMatrix& linear_op,
      const ForceFunc& force_func)
      : m_initial_time(initial_time),
        m_final_time(final_time),
        m_step_size(step_size),
        m_time(m_initial_time),
        m_solution(initial_condition),
        m_mass_matrix(mass_matrix),
        m_linear_op(linear_op),
        m_non_linear_op(nullptr),
        m_force_func(force_func),
        m_force_eval(initial_condition.getLocAndGlobSize()),
        m_stage_sol(initial_condition.getLocAndGlobSize()),
        m_internal_stages_sum_im(initial_condition.getLocAndGlobSize()),
        m_stage_rhs_ex(initial_condition.getLocAndGlobSize()),
        m_stage_rhs_im(initial_condition.getLocAndGlobSize()),
        m_non_linear_stage_eval(initial_condition.getLocAndGlobSize()),
        m_tmp(initial_condition.getLocAndGlobSize()),
        m_stage_operator(mass_matrix, MAT_DO_NOT_COPY_VALUES) {
    initialize();
  }

  void step() {
    const std::size_t first_stage = prepareFSAL();
    for (std::size_t i = first_stage; i < n_stages; ++i) {
      const double stage_time = m_time + c[i] * m_step_size;
      m_force_func(stage_time, m_force_eval);

      // U_i = U_{n-1} + \sum a_{ij} h K_j + \sum \hat{a}_{ij} h \hat{K}_j
      m_stage_sol.copy(m_solution);
      if constexpr (ButcherTableType::has_explicit_part) {
        for (std::size_t j = 0; j < i; ++j) {
          m_stage_sol.add(m_step_size * A_ex[i][j], m_internal_stages_ex[j]);
        }
      }
      if constexpr (ButcherTableType::has_implicit_part) {
        for (std::size_t j = 0; j < i; ++j) {
          m_stage_sol.add(m_step_size * A_im[i][j], m_internal_stages_im[j]);
        }
      }

      // compute U* (in stage_sol; stage_sol now holds U_i)
      // (M + h a_ii L) U* = h a_ii F + M U_i [implicit]
      // M U* = M U_i [explicit] -> nothing to do
      if constexpr (ButcherTableType::has_implicit_part) {
        if (A_im[i][i] != 0.0) {
          // tmp = M U_i
          m_mass_matrix.vmult(m_stage_sol, m_tmp);
          // tmp += h a_ii F
          m_tmp.add(m_step_size * A_im[i][i], m_force_eval);
          // stage_operator = (M + h a_ii L)
          m_stage_operator.copy(m_mass_matrix, SAME_NONZERO_PATTERN);
          m_stage_operator.addScaledMatrix(
              m_linear_op, m_step_size * A_im[i][i], SAME_NONZERO_PATTERN);
          // Solve: (M + h a_ii L) U* = h a_ii F + M U_i
          m_solver.setOperators(m_stage_operator);
          m_solver.solve(m_tmp, m_stage_sol);
        }
      }

      // compute the rhs
      // rhs [explicit] = N(U_i)
      if (m_non_linear_op) {
        m_non_linear_op(m_stage_sol, stage_time, m_stage_rhs_ex);
      }
      if constexpr (ButcherTableType::has_implicit_part) {
        // rhs = L U_i
        m_linear_op.vmult(m_stage_sol, m_stage_rhs_im);
        // rhs = F - L U_i
        m_stage_rhs_im.addScaled(-1.0, m_force_eval);
      } else {
        // rhs = N(U_i) + L U_i
        m_linear_op.vmultAdd(m_stage_sol, m_stage_rhs_ex, m_stage_rhs_ex);
        // rhs = F - N(U_i) - L U_i
        m_stage_rhs_ex.addScaled(-1.0, m_force_eval);
      }

      // Solve for new internal stages explicit/implicit
      if constexpr (ButcherTableType::has_explicit_part) {
        m_solver.setOperators(m_mass_matrix);
        m_solver.solve(m_stage_rhs_ex, m_internal_stages_ex[i]);
      }
      if constexpr (ButcherTableType::has_implicit_part) {
        m_solver.setOperators(m_mass_matrix);
        m_solver.solve(m_stage_rhs_im, m_internal_stages_im[i]);
      }
    }

    // Update the solution
    for (std::size_t i = 0; i < n_stages; ++i) {
      if constexpr (ButcherTableType::has_explicit_part) {
        m_solution.add(m_step_size * b_ex[i], m_internal_stages_ex[i]);
      }
      if constexpr (ButcherTableType::has_implicit_part) {
        m_solution.add(m_step_size * b_im[i], m_internal_stages_im[i]);
      }
    }

    // Update the time
    m_step++;
    m_time = m_initial_time + m_step_size * m_step;
  }
  auto& getSolver() { return m_solver; }
  const auto& getSolver() const { return m_solver; }
  const la::Vector& getSolution() const { return m_solution; };
  real_t getTime() const { return m_time; };

 protected:
  void initialize() {
    std::cout << "Initialize" << std::endl;
    if constexpr (ButcherTableType::has_explicit_part) {
      for (std::size_t i = 0; i < n_stages; ++i) {
        m_internal_stages_ex.emplace_back(m_solution.getLocAndGlobSize());
      }
    }
    if constexpr (ButcherTableType::has_implicit_part) {
      for (std::size_t i = 0; i < n_stages; ++i) {
        m_internal_stages_im.emplace_back(m_solution.getLocAndGlobSize());
      }
    }
    m_solver.setType(la::LinearSolver::PrecondOnly);
    m_solver.setPreconditioner(la::LinearSolver::LU);

    if (ButcherTableType::has_implicit_part) {
      // prepare the non-zero sparsity pattern
      m_stage_operator.addScaledMatrix(
          m_linear_op, 1.0, DIFFERENT_NONZERO_PATTERN);
    }
    std::cout << "Method is FSAL: " << FSAL << std::endl;
  }

  std::size_t prepareFSAL() {
    std::size_t first_stage = 0;
    if constexpr (FSAL) {
      if (m_step > 0) {
        first_stage = 1;
        if constexpr (ButcherTableType::has_explicit_part) {
          m_internal_stages_ex[0].copy(m_internal_stages_ex.back());
        }
        if constexpr (ButcherTableType::has_implicit_part) {
          m_internal_stages_im[0].copy(m_internal_stages_im.back());
        }
      }
    }
    return first_stage;
  }
  // state - time
  real_t m_initial_time;
  real_t m_final_time;
  real_t m_step_size;
  real_t m_time;
  std::size_t m_step = 0;
  la::Vector m_solution;

  // operators
  const la::SparseMatrix& m_mass_matrix;
  const la::SparseMatrix& m_linear_op;
  const NonlinearPartFunc m_non_linear_op;
  const ForceFunc m_force_func;

  la::LinearSolver m_solver;

  // temporary objects
  std::vector<la::Vector> m_internal_stages_ex;
  std::vector<la::Vector> m_internal_stages_im;
  la::Vector m_force_eval;
  la::Vector m_stage_sol;
  la::Vector m_internal_stages_sum_im;
  la::Vector m_stage_rhs_ex;
  la::Vector m_stage_rhs_im;
  la::Vector m_non_linear_stage_eval;

  la::Vector m_tmp;
  // (M + h a_ii L)
  la::SparseMatrix m_stage_operator;

  static constexpr auto& A_ex = ButcherTableType::A_ex;
  static constexpr auto& b_ex = ButcherTableType::b_ex;
  static constexpr auto& A_im = ButcherTableType::A_im;
  static constexpr auto& b_im = ButcherTableType::b_im;
  static constexpr auto& c = ButcherTableType::c;
};

struct TestcaseODE1D {
  const std::function<double(double, double)> force;
  const std::function<double(double)> solution;
  const std::string name;
  const double initial_time;
  const double final_time;
};

std::vector<TestcaseODE1D> testcases = {
    {
        .force = [](double, double y) { return -2.0 * y; },
        .solution = [](double t) { return std::exp(-2 * t); },
        .name = "linear",
        .initial_time = 0.0,
        .final_time = 1.0,
    },
    {
        .force =
            [](double t, double) {
              return 7 * t * t * t * t * t * t + 5 * t * t * t + 3 * t * t +
                     2 * t + 1;
            },
        .solution =
            [](double t) {
              return t * t * t * t * t * t * t + (5.0 / 4) * t * t * t * t +
                     t * t * t + t * t + t;
            },
        .name = "poly",
        .initial_time = 0.0,
        .final_time = 1.0,
    },
    {
        .force = [](double, double y) { return y * y; },
        .solution = [](double t) { return 1.0 / (1 - t); },
        .name = "nonlinear",
        .initial_time = 0.0,
        .final_time = 0.9,
    },
    {
        .force = [](double t, double) { return std::exp(t) * std::cos(t); },
        .solution =
            [](double t) {
              return 0.5 * std::exp(t) * (std::sin(t) + std::cos(t));
            },
        .name = "exp_trig",
        .initial_time = 0.0,
        .final_time = 2.0,
    }};

int main(int argc, char** argv) {
  using real_t = double;
  mpi::MpiHandle::init(&argc, &argv);

  std::size_t test_case_id = 0;
  const auto& testcase = testcases[test_case_id];

  la::Vector u0({1, 1});
  const auto force = [](real_t, la::Vector& x) { x.zero(); };
  const auto non_linear = [&](const la::Vector& u, real_t t, la::Vector& f) {
    f.set(-testcase.force(t, u.getValue(0)));
  };
  u0.setValue(0, testcase.solution(testcase.initial_time));
  u0.compress();

  real_t initial_time = testcase.initial_time;
  real_t final_time = testcase.final_time;

  la::SparseMatrix mass(1, 1);
  mass.insertValue(1.0, 0, 0);
  la::SparseMatrix linear_op(1, 1);
  linear_op.insertValue(2.0, 0, 0);
  mass.compress();
  linear_op.compress();

  real_t step_size = 1e-1;
  std::vector<double> errors;
  std::vector<double> dts;
  for (std::size_t lvl = 0; lvl < 10; ++lvl) {
    TimestepperDIRKIMEX<TRBDF2IMEX> solver(
        initial_time, final_time, step_size, u0, mass, linear_op, force);

    while (solver.getTime() < final_time) {
      solver.step();
    }
    const double uh = solver.getSolution().getValue(0);
    const double ufin = testcase.solution(solver.getTime());

    std::cout << std::abs(uh - ufin) << std::endl;
    errors.push_back(std::abs(uh - ufin));
    dts.push_back(step_size);
    step_size /= 2.0;
  }

  // compute and print estimated order
  std::cout << "  Estimated orders:\n";
  for (size_t i = 1; i < errors.size(); ++i) {
    double order =
        std::log(errors[i] / errors[i - 1]) / std::log(dts[i] / dts[i - 1]);
    std::cout << "    order: " << order << "\n";
  }
  std::cout << "\n";

  return 0;
}
