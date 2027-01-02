#include "apply_perm.h"

void apply_perm(const int np, const iExt nn, const iExt *perm, const rExt *vec_in,
                rExt *vec_out) {
    #pragma omp parallel for num_threads(np)
    for (iExt i = 0; i < nn; ++i) vec_out[i] = vec_in[perm[i]];
}
