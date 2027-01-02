#include <omp.h>
#include "mult_K_matfree.h"
#include "mult_K_col.h"

void mult_K_matfree(const int np, const iReg nn_C, const iExt *iat_A, const iReg *ja_A,
                    const rExt *coef_A, const iExt *iat_Pcol, const iReg *ja_Pcol,
                    const rExt *vec_x, rExt *vec_y) {
    #pragma omp parallel for num_threads(np)
    for (iReg icol = 0; icol < nn_C; ++icol) {
        iExt istart = iat_Pcol[icol];
        iExt iend   = iat_Pcol[icol + 1];
        iReg n_entries = static_cast<iReg>(iend - istart);

        for (iExt j = istart; j < iend; ++j) {
            iReg irow_A = ja_Pcol[j];
            iExt ind_A = iat_A[irow_A];
            iReg len_A = static_cast<iReg>(iat_A[irow_A + 1] - ind_A);
            vec_y[j] = mult_K_col(n_entries, &(ja_Pcol[istart]), len_A, &(ja_A[ind_A]),
                                  &(coef_A[ind_A]), &(vec_x[istart]));
        }
    }
}
