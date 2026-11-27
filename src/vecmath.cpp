// Compiled separately with -O3 -ffast-math -march=native so that std::exp is
// replaced by glibc's vectorised libmvec implementation (_ZGVdN4v_exp).
#include <cmath>
#include <cstddef>
namespace mc {
void vec_exp(double* x, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) x[i] = std::exp(x[i]);
}
}
