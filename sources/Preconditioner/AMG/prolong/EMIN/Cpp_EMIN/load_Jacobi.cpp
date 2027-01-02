#include <cmath>
#include "load_Jacobi.h"
#include "get_diagpos.h"

void load_Jacobi(const int np, const iReg nn, const iExt *iat_patt,
                 const iExt *iat, const iReg *ja, const rExt *coef, rExt *scr,
                 rExt *D_inv) {
    #pragma omp parallel for num_threads(np)
    for (iReg i = 0; i < nn; ++i) {
        iExt ind = get_diagpos(i, iat, ja);
        const rExt inv_d = (ind >= 0 && std::fabs(coef[ind]) > 1e-15) ? (1.0 / coef[ind]) : 1.0;
        scr[i] = inv_d;
        const iExt istart = iat_patt[i];
        const iExt iend   = iat_patt[i + 1];
        for (iExt k = istart; k < iend; ++k) {
            D_inv[k] = inv_d;
        }
    }
}
