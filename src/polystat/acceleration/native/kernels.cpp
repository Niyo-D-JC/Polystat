// Share the scalar ABI with C. Tile the three matrix axes for cache reuse.
#include <algorithm>
#include "kernels.h"

template<size_t Block>
static void multiply(size_t rows, size_t depth, size_t cols, const double *a,
                     const double *b, double *out) {
    std::fill_n(out, rows*cols, 0.);
    for (size_t ii=0; ii<rows; ii+=Block)
        for (size_t kk=0; kk<depth; kk+=Block)
            for (size_t jj=0; jj<cols; jj+=Block)
                for (size_t i=ii; i<std::min(rows,ii+Block); ++i)
                    for (size_t k=kk; k<std::min(depth,kk+Block); ++k) {
                        const double x=a[i*depth+k];
                        for (size_t j=jj; j<std::min(cols,jj+Block); ++j)
                            out[i*cols+j] += x*b[k*cols+j];
                    }
}

API void ps_matmul(size_t rows, size_t depth, size_t cols, const double *a,
                   const double *b, double *out) {
    multiply<48>(rows,depth,cols,a,b,out);
}
