#include "SymmetrizePattern.h"
#include <cstdlib>
#include <omp.h>
#include "transpose.h"
#include "merge_row_patt.h"

int SymmetrizePattern(const iReg nrows, iExt *&iat, iReg *&ja, rExt *&coef,
                      rExt *&coef_T, const int num_threads) {
    iExt *iat_T = nullptr;
    iReg *ja_T = nullptr;
    int ierr = transpose(nrows, nrows, iat, ja, coef, iat_T, ja_T, coef_T, num_threads);
    if (ierr != 0) return 1;

    iExt *iat_tmp = static_cast<iExt*>(malloc((static_cast<std::size_t>(nrows) + 1) * sizeof(iExt)));
    if (iat_tmp == nullptr) {
        free(iat_T);
        free(ja_T);
        free(coef_T);
        return 1;
    }

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (iReg i = 0; i < nrows; ++i) {
        iExt istart_A = iat[i];
        iExt len_A = iat[i + 1] - istart_A;
        iExt istart_T = iat_T[i];
        iExt len_T = iat_T[i + 1] - istart_T;
        iat_tmp[i + 1] = count_merged_row_patt(len_A, &ja[istart_A], len_T, &ja_T[istart_T]);
    }

    iat_tmp[0] = 0;
    for (iReg i = 0; i < nrows; ++i) {
        iat_tmp[i + 1] += iat_tmp[i];
    }

    iExt total_nnz = iat_tmp[nrows];
    iReg *ja_tmp = static_cast<iReg*>(malloc(static_cast<std::size_t>(total_nnz) * sizeof(iReg)));
    rExt *coef_tmp = static_cast<rExt*>(malloc(static_cast<std::size_t>(total_nnz) * sizeof(rExt)));

    if (ja_tmp == nullptr || coef_tmp == nullptr) {
        free(iat_T);
        free(ja_T);
        free(coef_T);
        free(iat_tmp);
        free(ja_tmp);
        free(coef_tmp);
        return 1;
    }

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (iReg i = 0; i < nrows; ++i) {
        iExt istart_A = iat[i];
        iExt len_A = iat[i + 1] - istart_A;
        iExt istart_T = iat_T[i];
        iExt len_T = iat_T[i + 1] - istart_T;
        iExt len_out = 0;
        iExt out_offset = iat_tmp[i];

        merge_row_patt(len_A, &ja[istart_A], &coef[istart_A],
                       len_T, &ja_T[istart_T], &coef_T[istart_T],
                       len_out, &ja_tmp[out_offset], &coef_tmp[out_offset]);
    }

    free(iat_T);
    free(ja_T);
    free(coef_T);
    free(iat);
    free(ja);
    free(coef);

    iat = iat_tmp;
    ja = ja_tmp;
    coef = coef_tmp;

    ierr = transpose(nrows, nrows, iat, ja, coef, iat_T, ja_T, coef_T, num_threads);
    if (ierr != 0) return 1;

    free(iat_T);
    free(ja_T);
    return 0;
}
