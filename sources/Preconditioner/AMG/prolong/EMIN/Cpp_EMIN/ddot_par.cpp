#include <omp.h>
#include "ddot_par.h"

rExt ddot_par(const int np, const iExt nn, const rExt *RESTRICT x,
              const rExt *RESTRICT y, rExt *RESTRICT reduc) {
    (void)reduc;
    rExt ddot = 0.0;
    #pragma omp parallel for num_threads(np) reduction(+:ddot)
    for (iExt i = 0; i < nn; ++i) {
        ddot += x[i] * y[i];
    }
    return ddot;
}
