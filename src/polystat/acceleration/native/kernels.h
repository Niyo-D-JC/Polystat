/* Polystat ABI 1. Sizes are native size_t, indices fixed-width int64_t.
   Input buffers belong to the caller. All scratch space is zero initialized by Python. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#if defined(_WIN32)
# define EXPORT __declspec(dllexport)
#else
# define EXPORT __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
# define API extern "C" EXPORT
#else
# define API EXPORT
#endif

API int ps_abi(void) { return 1; }

API void ps_rank(size_t n, size_t groups, size_t levels, size_t signed_score,
                 const int64_t *codes, const int64_t *flags, const double *weights,
                 const int64_t *ends, double *tree, double *mass, double *out) {
    double total = 0., num = 0., den = 0.;
    size_t left = 0;
    for (size_t g=0; g<groups; ++g) {
        size_t end = (size_t)ends[g];
        if (end > n || end < left) { *out = NAN; return; }
        /* Censors enter the risk set before any same-time event is evaluated. */
        for (int phase=0; phase<2; ++phase) {
            if (phase) {
                for (size_t i=left; i<end; ++i) {
                    if (!flags[i]) continue;
                    size_t k = (size_t)codes[i];
                    double less = 0.;
                    while (k) { less += tree[k]; k &= k-1; }
                    double wins = less + 0.5*mass[codes[i]];
                    num += weights[i]*(signed_score ? 2.*wins-total : wins);
                    den += weights[i]*total;
                }
            }
            for (size_t i=left; i<end; ++i) {
                if (flags[i] != phase) continue;
                size_t k = (size_t)codes[i]+1;
                mass[k-1] += weights[i];
                total += weights[i];
                while (k <= levels) { tree[k] += weights[i]; k += k & (~k+1); }
            }
        }
        left = end;
    }
    *out = den > 0. ? num/den : NAN;
}

API void ps_gather(size_t n, size_t width, const int64_t *ix, const double *values, double *out) {
    for (size_t i=0; i<n; ++i) {
        double sum = 0.;
        for (size_t j=0; j<width; ++j) sum += values[ix[i*width+j]];
        out[i] = sum;
    }
}

API void ps_contrast(size_t n, size_t width, size_t count, const double *rows,
                     const int64_t *ends, const double *sd, double *out) {
    for (size_t i=0; i<n; ++i) {
        double sum=0., best=0.;
        size_t k=0;
        for (size_t j=0; j<count; ++j) {
            while (k < (size_t)ends[j]) sum += rows[i*width+k++];
            double candidate = fabs(sum)/sd[j];
            if (candidate > best) best=candidate;
        }
        out[i] = best;
    }
}

API void ps_paths(size_t n, size_t width, const double *noise, const double *scale,
                  const double *drift, double spot, double *state, double *out) {
    for (size_t j=0; j<width; ++j) out[j]=spot;
    for (size_t i=0; i<n; ++i) {
        for (size_t j=0; j<width; ++j) {
            state[j] += noise[i*width+j]*scale[i]+drift[i];
            out[(i+1)*width+j] = spot*exp(state[j]);
        }
    }
}

API void ps_step(size_t n, const double *carry, const double *vol, const double *dw,
                 const double *jumps, double dt, double *out) {
    for (size_t i=0; i<n; ++i)
        out[i] = carry[i]-.5*vol[i]*vol[i]*dt+vol[i]*dw[i]+jumps[i];
}

API void ps_ewma(size_t n, const double *values, double decay, double *out) {
    if (!n) return;
    out[0] = values[0];
    for (size_t i=1; i<n; ++i) out[i] = decay*out[i-1]+(1.-decay)*values[i];
}
