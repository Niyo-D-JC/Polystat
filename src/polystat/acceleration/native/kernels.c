/* Portable C11 implementation. No ISA-specific instructions required. */
#include "kernels.h"

API void ps_matmul(size_t rows, size_t depth, size_t cols, const double *a,
                   const double *b, double *out) {
    for (size_t i=0; i<rows; ++i) {
        double *dst = out+i*cols;
        for (size_t j=0; j<cols; ++j) dst[j]=0.;
        for (size_t k=0; k<depth; ++k)
            for (size_t j=0; j<cols; ++j)
                dst[j] += a[i*depth+k]*b[k*cols+j];
    }
}
