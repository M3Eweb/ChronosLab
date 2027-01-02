#include <cmath>
#include <omp.h>
#include "dnrm2_par.h"

rExt dnrm2_par(const int np, const iExt nn, const rExt *RESTRICT x,
               rExt *RESTRICT reduc) {
    (void)reduc;
    rExt dnrm2 = 0.0;
    #pragma omp parallel for num_threads(np) reduction(+:dnrm2)
    for (iExt i = 0; i < nn; ++i) {
        dnrm2 += x[i] * x[i];
    }
    return std::sqrt(dnrm2);
}
