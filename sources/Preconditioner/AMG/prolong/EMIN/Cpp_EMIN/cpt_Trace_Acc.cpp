#include <omp.h>
#include "cpt_Trace_Acc.h"
#include "get_diagpos.h"

rExt cpt_Trace_Acc(const int np, const iReg nn, const iReg *fcnode, const iExt *iat,
                   const iReg *ja, const rExt *coef) {
    rExt tr = 0.0;
    #pragma omp parallel for num_threads(np) reduction(+:tr)
    for (iReg irow = 0; irow < nn; ++irow) {
        if (fcnode[irow] >= 0) {
            iExt ind = get_diagpos(irow, iat, ja);
            if (ind >= 0) tr += coef[ind];
        }
    }
    return tr;
}
