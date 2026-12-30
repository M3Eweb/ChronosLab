#include "transpose.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <omp.h>
#include <vector>

int transpose(const iReg nrows, const iReg ncols, const iExt *const iat,
              const iReg *const ja, const rExt *const coef,
              iExt *&iat_T, iReg *&ja_T, rExt *&coef_T,
              const int num_threads) {
    iat_T = static_cast<iExt*>(malloc((static_cast<std::size_t>(ncols) + 1) * sizeof(iExt)));
    iExt nterm = iat[nrows];
    ja_T = static_cast<iReg*>(malloc(static_cast<std::size_t>(nterm) * sizeof(iReg)));
    coef_T = static_cast<rExt*>(malloc(static_cast<std::size_t>(nterm) * sizeof(rExt)));
    if (iat_T == nullptr || ja_T == nullptr || coef_T == nullptr) {
        std::cout << "Allocation Error in transpose" << std::endl;
        return 1;
    }

    if (num_threads == 1) {
        iExt *ISCR = static_cast<iExt*>(malloc((static_cast<std::size_t>(ncols) + 1) * sizeof(iExt)));
        if (!ISCR) return 1;

        std::fill_n(iat_T, static_cast<std::size_t>(ncols) + 1, static_cast<iExt>(0));
        for (iReg i = 0; i < nrows; ++i) {
            for (iExt j = iat[i]; j < iat[i + 1]; ++j) iat_T[ja[j]]++;
        }

        ISCR[0] = 0;
        for (iReg i = 1; i <= ncols; ++i) ISCR[i] = ISCR[i - 1] + iat_T[i - 1];
        for (iReg i = 0; i <= ncols; ++i) iat_T[i] = ISCR[i];

        for (iReg i = 0; i < nrows; ++i) {
            for (iExt j = iat[i]; j < iat[i + 1]; ++j) {
                iExt ind = ISCR[ja[j]]++;
                ja_T[ind] = i;
                coef_T[ind] = coef[j];
            }
        }

        free(ISCR);
        return 0;
    }

    std::vector<iExt> thread_counts(static_cast<std::size_t>(num_threads) * static_cast<std::size_t>(ncols), 0);
    std::vector<iExt> thread_offsets(static_cast<std::size_t>(num_threads) * static_cast<std::size_t>(ncols), 0);
    std::vector<iExt> col_totals(static_cast<std::size_t>(ncols), 0);
    int saved_nth = num_threads;

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        int actual_nth = omp_get_num_threads();
        #pragma omp single
        saved_nth = actual_nth;

        iReg r_start = static_cast<iReg>((static_cast<long long>(tid) * static_cast<long long>(nrows)) / actual_nth);
        iReg r_end   = static_cast<iReg>((static_cast<long long>(tid + 1) * static_cast<long long>(nrows)) / actual_nth);
        iExt *my_counts = &thread_counts[static_cast<std::size_t>(tid) * static_cast<std::size_t>(ncols)];

        for (iReg i = r_start; i < r_end; ++i) {
            iExt row_end = iat[i + 1];
            for (iExt j = iat[i]; j < row_end; ++j) {
                my_counts[ja[j]]++;
            }
        }

        #pragma omp barrier

        #pragma omp for schedule(static)
        for (iReg c = 0; c < ncols; ++c) {
            iExt running_sum = 0;
            for (int t = 0; t < actual_nth; ++t) {
                std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(ncols) + static_cast<std::size_t>(c);
                thread_offsets[idx] = running_sum;
                running_sum += thread_counts[idx];
            }
            col_totals[static_cast<std::size_t>(c)] = running_sum;
        }
    }

    iat_T[0] = 0;
    for (iReg c = 0; c < ncols; ++c) {
        iat_T[c + 1] = iat_T[c] + col_totals[static_cast<std::size_t>(c)];
    }

    #pragma omp parallel num_threads(saved_nth)
    {
        int tid = omp_get_thread_num();
        iReg r_start = static_cast<iReg>((static_cast<long long>(tid) * static_cast<long long>(nrows)) / saved_nth);
        iReg r_end   = static_cast<iReg>((static_cast<long long>(tid + 1) * static_cast<long long>(nrows)) / saved_nth);
        iExt *my_offsets = &thread_offsets[static_cast<std::size_t>(tid) * static_cast<std::size_t>(ncols)];

        for (iReg c = 0; c < ncols; ++c) {
            my_offsets[static_cast<std::size_t>(c)] += iat_T[c];
        }

        for (iReg i = r_start; i < r_end; ++i) {
            iExt row_end = iat[i + 1];
            for (iExt j = iat[i]; j < row_end; ++j) {
                iReg col = ja[j];
                iExt dest = my_offsets[static_cast<std::size_t>(col)]++;
                ja_T[dest] = i;
                coef_T[dest] = coef[j];
            }
        }
    }

    return 0;
}
