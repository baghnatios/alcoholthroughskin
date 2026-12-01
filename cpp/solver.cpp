// CPU kernels for the alcohol-through-skin study. Python assembles the physical model.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Workspace belongs to one worker and is reused across all its independent fits.
struct Scratch {
    explicit Scratch(int n)
        : free(n), indices(n), lower(n * n), temp(n), gradient(n) {}
    std::vector<unsigned char> free;
    std::vector<int> indices;
    std::vector<double> lower, temp, gradient;
};

// Solve the unconstrained principal system on the current free set. Variables
// outside that set are fixed at zero. The Gram matrix is shared by the batch.
static bool principal_solve(const double* gram, const double* rhs, int n, int m,
                            Scratch& work, double* x) {
    std::fill(x, x + n, 0.0);
    auto& q = work.indices;
    auto& l = work.lower;
    auto& z = work.temp;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j <= i; ++j) {
            double v = gram[q[i] * n + q[j]];
            for (int k = 0; k < j; ++k) v -= l[i * n + k] * l[j * n + k];
            if (i == j) {
                // An ill-conditioned subset is better handled by the QR reference.
                if (!(v > 0.0) || !std::isfinite(v)) return false;
                l[i * n + i] = std::sqrt(v);
            } else {
                l[i * n + j] = v / l[j * n + j];
            }
        }
        double v = rhs[q[i]];
        for (int k = 0; k < i; ++k) v -= l[i * n + k] * z[k];
        z[i] = v / l[i * n + i];
    }
    for (int i = m - 1; i >= 0; --i) {
        double v = z[i];
        for (int j = i + 1; j < m; ++j) v -= l[j * n + i] * x[q[j]];
        x[q[i]] = v / l[i * n + i];
    }
    return true;
}

// Block principal pivoting for NNLS. At a solution, free coefficients are
// positive and clamped coefficients cannot improve the objective by increasing.
// Pivot all violations while making progress; use one pivot if the block stalls.
static bool nonnegative(const double* gram, const double* rhs, const double* warm, int n,
                        Scratch& work, double* x) {
    double scale = 1.0;
    for (int i = 0; i < n; ++i) {
        work.free[i] = warm[i] > 0.0;
        scale = std::max(scale, std::abs(rhs[i]));
    }
    const double dual_tol = 1e-12 * scale;
    constexpr double primal_tol = 1e-12;
    int fewest = n + 1;
    int tries = 0;
    for (int iter = 0; iter < 4 * n; ++iter) {
        int m = 0;
        for (int i = 0; i < n; ++i)
            if (work.free[i]) work.indices[m++] = i;
        if (!principal_solve(gram, rhs, n, m, work, x)) return false;
        int violations = 0;
        int last = -1;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(x[i])) return false;
            double v = x[i];
            if (!work.free[i]) {
                v = -rhs[i];
                for (int j = 0; j < m; ++j) {
                    const int k = work.indices[j];
                    v += gram[i * n + k] * x[k];
                }
            }
            work.gradient[i] = v;
            if (v < -(work.free[i] ? primal_tol : dual_tol)) {
                ++violations;
                last = i;
            }
        }
        if (violations == 0) {
            for (int i = 0; i < n; ++i) x[i] = std::max(0.0, x[i]);
            return true;
        }
        if (violations < fewest) {
            fewest = violations;
            tries = 3;
        } else {
            --tries;
        }
        if (tries > 0) {
            for (int i = 0; i < n; ++i)
                if (work.gradient[i] < -(work.free[i] ? primal_tol : dual_tol)) work.free[i] ^= 1;
        } else {
            work.free[last] ^= 1;
        }
    }
    return false;
}

static py::tuple batch_nnls(const Array& gram, const Array& rhs, const Array& warm, int threads) {
    if (gram.ndim() != 2 || rhs.ndim() != 2 || warm.ndim() != 2 ||
        gram.shape(0) != gram.shape(1) || gram.shape(0) == 0 ||
        rhs.shape(1) != gram.shape(0) || rhs.shape(0) != warm.shape(0) ||
        rhs.shape(1) != warm.shape(1) || threads < 1)
        throw std::invalid_argument("Expected a square Gram matrix and matching 2D batches");
    const auto count = rhs.shape(0);
    const int n = static_cast<int>(gram.shape(0));
    py::array_t<double> solution({count, static_cast<py::ssize_t>(n)});
    py::array_t<std::uint8_t> ok(count);
    const double* g = gram.data();
    const double* b = rhs.data();
    const double* guess = warm.data();
    double* x = solution.mutable_data();
    std::uint8_t* status = ok.mutable_data();
    // Thread over independent examples, not over dependent iterations of a fit.
    // Small batches use one worker. Contiguous chunks keep scheduling overhead low.
    const int workers = static_cast<int>(std::min<py::ssize_t>(
        threads, std::max<py::ssize_t>(1, count / 24)));
    std::vector<std::exception_ptr> errors(workers);
    auto solve_chunk = [&](int worker) {
        try {
            Scratch work(n);
            for (auto i = count * worker / workers; i < count * (worker + 1) / workers; ++i)
                status[i] = nonnegative(g, b + i * n, guess + i * n, n, work, x + i * n);
        } catch (...) {
            errors[worker] = std::current_exception();
        }
    };
    {
        py::gil_scoped_release unlock;
        std::vector<std::thread> pool;
        pool.reserve(workers - 1);
        try {
            for (int w = 1; w < workers; ++w) pool.emplace_back(solve_chunk, w);
        } catch (...) {
            for (auto& worker : pool) worker.join();
            throw;
        }
        solve_chunk(0);
        for (auto& worker : pool) worker.join();
        for (auto& error : errors) if (error) std::rethrow_exception(error);
    }
    return py::make_tuple(solution, ok);
}

// Exact zero-order-hold update for independent diffusion modes. The caller
// supplies exp(lambda*dt) and the integrated boundary forcing coefficients.
static py::array_t<double> modal_history(const Array& decay, const Array& basal,
                                         const Array& outer, const Array& initial,
                                         const Array& blood, const Array& ambient) {
    if (decay.ndim() != 1 || basal.ndim() != 1 || outer.ndim() != 1 || initial.ndim() != 1 ||
        blood.ndim() != 1 || ambient.ndim() != 1 || blood.size() < 1 ||
        basal.size() != decay.size() || outer.size() != decay.size() ||
        initial.size() != decay.size() || blood.size() != ambient.size())
        throw std::invalid_argument("Expected matching one-dimensional mode and boundary arrays");
    const auto m = decay.size();
    const auto n = blood.size();
    py::array_t<double> history({n, m});
    double* out = history.mutable_data();
    const auto *d = decay.data(), *p = basal.data(), *q = outer.data(),
               *init = initial.data(), *b = blood.data(), *a = ambient.data();
    {
        py::gil_scoped_release unlock;
        std::copy_n(init, m, out);
        for (py::ssize_t k = 1; k < n; ++k) {
            const auto *previous = out + (k - 1) * m;
            auto* next = out + k * m;
            for (py::ssize_t j = 0; j < m; ++j)
                next[j] = d[j] * previous[j] + (p[j] * b[k - 1] + q[j] * a[k - 1]);
        }
    }
    return history;
}

PYBIND11_MODULE(_native, m) {
    m.doc() = "Threaded NNLS and modal stepping for the BME 307 diffusion solver";
    m.def("batch_nnls", &batch_nnls);
    m.def("modal_history", &modal_history);
}
