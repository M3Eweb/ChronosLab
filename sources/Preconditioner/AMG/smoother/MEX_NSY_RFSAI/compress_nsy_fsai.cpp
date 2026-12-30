#include "compress_nsy_fsai.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <omp.h>
#include <vector>

using namespace std;

int compress_nsy_fsai(const iReg nn, iExt &nt_FL, iExt &nt_FU,
                      iExt *&iat_FL, iReg *&ja_FL, iExt *&iat_FU, iReg *&ja_FU,
                      rExt *&coef_FL, rExt *&coef_FU,
                      const int num_threads) {
    iExt *iat_FL_new = static_cast<iExt*>(malloc((static_cast<std::size_t>(nn) + 1) * sizeof(iExt)));
    if (iat_FL_new == nullptr) {
        cout << "Allocation Error in compress_nsy_fsai" << endl;
        return 1;
    }
    iat_FU = static_cast<iExt*>(malloc((static_cast<std::size_t>(nn) + 1) * sizeof(iExt)));
    if (iat_FU == nullptr) {
        cout << "Allocation Error in compress_nsy_fsai" << endl;
        free(iat_FL_new);
        return 1;
    }

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (iReg i = 0; i < nn; ++i) {
        iExt count = 0;
        iExt istart = iat_FL[i];
        iExt iend = iat_FL[i + 1];
        for (iExt j = istart; j < iend; ++j) {
            if (coef_FL[j] != 0.0) count++;
        }
        iat_FL_new[i + 1] = count;
    }

    iat_FL_new[0] = 0;
    for (iReg i = 0; i < nn; ++i) {
        iat_FL_new[i + 1] += iat_FL_new[i];
    }
    nt_FL = iat_FL_new[nn];

    iReg *ja_FL_new = static_cast<iReg*>(malloc(static_cast<std::size_t>(nt_FL) * sizeof(iReg)));
    rExt *coef_FL_new = static_cast<rExt*>(malloc(static_cast<std::size_t>(nt_FL) * sizeof(rExt)));
    if (ja_FL_new == nullptr || coef_FL_new == nullptr) {
        cout << "Allocation Error in compress_nsy_fsai" << endl;
        free(iat_FL_new);
        free(iat_FU);
        free(ja_FL_new);
        free(coef_FL_new);
        iat_FU = nullptr;
        return 1;
    }

    #pragma omp parallel for schedule(guided) num_threads(num_threads)
    for (iReg i = 0; i < nn; ++i) {
        iExt out_idx = iat_FL_new[i];
        iExt istart = iat_FL[i];
        iExt iend = iat_FL[i + 1];
        for (iExt j = istart; j < iend; ++j) {
            if (coef_FL[j] != 0.0) {
                ja_FL_new[out_idx] = ja_FL[j];
                coef_FL_new[out_idx] = coef_FL[j];
                out_idx++;
            }
        }
    }

    std::vector<iExt> thread_counts(static_cast<std::size_t>(num_threads) * static_cast<std::size_t>(nn), 0);
    std::vector<iExt> thread_offsets(static_cast<std::size_t>(num_threads) * static_cast<std::size_t>(nn), 0);
    std::vector<iExt> col_totals(static_cast<std::size_t>(nn), 0);
    int saved_nth = num_threads;

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        int actual_nth = omp_get_num_threads();
        #pragma omp single
        saved_nth = actual_nth;

        iReg r_start = static_cast<iReg>((static_cast<long long>(tid) * static_cast<long long>(nn)) / actual_nth);
        iReg r_end   = static_cast<iReg>((static_cast<long long>(tid + 1) * static_cast<long long>(nn)) / actual_nth);
        iExt *my_counts = &thread_counts[static_cast<std::size_t>(tid) * static_cast<std::size_t>(nn)];

        for (iReg i = r_start; i < r_end; ++i) {
            iExt row_end = iat_FL[i + 1];
            for (iExt j = iat_FL[i]; j < row_end; ++j) {
                if (coef_FU[j] != 0.0) {
                    my_counts[ja_FL[j]]++;
                }
            }
        }

        #pragma omp barrier

        #pragma omp for schedule(static)
        for (iReg c = 0; c < nn; ++c) {
            iExt running_sum = 0;
            for (int t = 0; t < actual_nth; ++t) {
                std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(nn) + static_cast<std::size_t>(c);
                thread_offsets[idx] = running_sum;
                running_sum += thread_counts[idx];
            }
            col_totals[static_cast<std::size_t>(c)] = running_sum;
        }
    }

    iat_FU[0] = 0;
    for (iReg c = 0; c < nn; ++c) {
        iat_FU[c + 1] = iat_FU[c] + col_totals[static_cast<std::size_t>(c)];
    }
    nt_FU = iat_FU[nn];

    std::size_t alloc_fu = static_cast<std::size_t>(std::max<iExt>(1, nt_FU));
    ja_FU = static_cast<iReg*>(malloc(alloc_fu * sizeof(iReg)));
    rExt *coef_FU_new = static_cast<rExt*>(malloc(alloc_fu * sizeof(rExt)));
    if (!ja_FU || !coef_FU_new) {
        free(iat_FL_new);
        free(ja_FL_new);
        free(coef_FL_new);
        free(iat_FU);
        free(ja_FU);
        free(coef_FU_new);
        iat_FU = nullptr;
        ja_FU = nullptr;
        return 1;
    }

    #pragma omp parallel num_threads(saved_nth)
    {
        int tid = omp_get_thread_num();
        iReg r_start = static_cast<iReg>((static_cast<long long>(tid) * static_cast<long long>(nn)) / saved_nth);
        iReg r_end   = static_cast<iReg>((static_cast<long long>(tid + 1) * static_cast<long long>(nn)) / saved_nth);
        iExt *my_offsets = &thread_offsets[static_cast<std::size_t>(tid) * static_cast<std::size_t>(nn)];

        for (iReg c = 0; c < nn; ++c) {
            my_offsets[static_cast<std::size_t>(c)] += iat_FU[c];
        }

        for (iReg i = r_start; i < r_end; ++i) {
            iExt row_end = iat_FL[i + 1];
            for (iExt j = iat_FL[i]; j < row_end; ++j) {
                if (coef_FU[j] != 0.0) {
                    iReg col = ja_FL[j];
                    iExt dest = my_offsets[static_cast<std::size_t>(col)]++;
                    ja_FU[dest] = i;
                    coef_FU_new[dest] = coef_FU[j];
                }
            }
        }
    }

    free(coef_FU);
    coef_FU = coef_FU_new;
    free(coef_FL);
    coef_FL = coef_FL_new;
    free(iat_FL);
    free(ja_FL);
    iat_FL = iat_FL_new;
    ja_FL = ja_FL_new;

    return 0;
}
