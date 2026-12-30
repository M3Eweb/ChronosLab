#include "mex_c_utils.h"
#include "EXTI_prolongation.h"
#include <algorithm>
#include <omp.h>
#include <vector>

// Returns MATLAB sparse matrix directly via C++ vecstart and OpenMP CSR->CSC assembly
// Inputs (11): level, np, nn_A, nt_A, iat_A, ja_A, coef_A, coef_S, fcnodes, nn_I, nc_I
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    if (nrhs != 11 || nlhs != 1) {
        mexErrMsgIdAndTxt("EXTI_Prol:badArgCount", "Expected 11 inputs and 1 output.");
    }

    const int  level    = static_cast<int>(mxGetScalar(prhs[0]));
    const int  np       = std::max(1, static_cast<int>(mxGetScalar(prhs[1])));
    const iReg nn_A     = static_cast<iReg>(mxGetScalar(prhs[2]));
    const iExt nt_A     = static_cast<iExt>(mxGetScalar(prhs[3]));
    const iExt *iat_A   = mexGetCheckedInts<iExt>(prhs[4], "EXTI_Prol:badType", "iat_A");
    const iReg *ja_A    = mexGetCheckedInts<iReg>(prhs[5], "EXTI_Prol:badType", "ja_A");
    const rExt *coef_A  = mxGetDoubles(prhs[6]);
    const iReg *coef_S  = mexGetCheckedInts<iReg>(prhs[7], "EXTI_Prol:badType", "coef_S");
    const iReg *fcn     = mexGetCheckedInts<iReg>(prhs[8], "EXTI_Prol:badType", "fcnodes");
    const iReg nn_I     = static_cast<iReg>(mxGetScalar(prhs[9]));
    const iReg nc_I     = static_cast<iReg>(mxGetScalar(prhs[10]));

    iExt  nt_I   = 0;
    iExt *iat_I  = nullptr;
    iReg *ja_I   = nullptr;
    rExt *coef_I = nullptr;

    int ierr = EXTI_prolongation(level, np, nn_A, nt_A, iat_A, ja_A, coef_A, coef_S,
                                 fcn, nn_I, nc_I, nt_I, iat_I, ja_I, coef_I);
    if (ierr != 0 || !iat_I) {
        delete[] iat_I;
        delete[] ja_I;
        delete[] coef_I;
        mexErrMsgIdAndTxt("EXTI_Prol:computeError", "EXTI_prolongation failed with error %d.", ierr);
    }

    if (nt_I > 0 && nc_I > 0 && nn_I > 0) {
        int nth_used = np;
        std::vector<iExt> thread_counts(static_cast<std::size_t>(np) * static_cast<std::size_t>(nc_I), 0);
        std::vector<iExt> thread_offsets(static_cast<std::size_t>(np) * static_cast<std::size_t>(nc_I), 0);
        std::vector<iExt> col_totals(static_cast<std::size_t>(nc_I), 0);

        #pragma omp parallel num_threads(np)
        {
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
            #pragma omp single
            nth_used = nth;

            iReg r0 = static_cast<iReg>((static_cast<long long>(tid) * static_cast<long long>(nn_I)) / nth);
            iReg r1 = static_cast<iReg>((static_cast<long long>(tid + 1) * static_cast<long long>(nn_I)) / nth);
            iExt *tc = &thread_counts[static_cast<std::size_t>(tid) * static_cast<std::size_t>(nc_I)];
            for (iReg r = r0; r < r1; ++r) {
                for (iExt k = iat_I[r]; k < iat_I[r + 1]; ++k) {
                    if (coef_I[k] != 0.0) tc[ja_I[k]]++;
                }
            }
            #pragma omp barrier
            #pragma omp for schedule(static)
            for (iReg c = 0; c < nc_I; ++c) {
                iExt sum = 0;
                for (int t = 0; t < nth; ++t) {
                    thread_offsets[static_cast<std::size_t>(t) * static_cast<std::size_t>(nc_I) + static_cast<std::size_t>(c)] = sum;
                    sum += thread_counts[static_cast<std::size_t>(t) * static_cast<std::size_t>(nc_I) + static_cast<std::size_t>(c)];
                }
                col_totals[static_cast<std::size_t>(c)] = sum;
            }
        }

        iExt nt_nz = 0;
        for (iReg c = 0; c < nc_I; ++c) nt_nz += col_totals[static_cast<std::size_t>(c)];

        plhs[0] = mxCreateSparse(static_cast<mwSize>(nn_I), static_cast<mwSize>(nc_I),
                                 static_cast<mwSize>(std::max<iExt>(1, nt_nz)), mxREAL);
        mwIndex *jc = mxGetJc(plhs[0]);
        mwIndex *ir = mxGetIr(plhs[0]);
        double  *pr = mxGetDoubles(plhs[0]);

        jc[0] = 0;
        for (iReg c = 0; c < nc_I; ++c) {
            jc[c + 1] = jc[c] + static_cast<mwIndex>(col_totals[static_cast<std::size_t>(c)]);
        }

        if (nt_nz > 0) {
            #pragma omp parallel num_threads(nth_used)
            {
                int tid = omp_get_thread_num();
                iReg r0 = static_cast<iReg>((static_cast<long long>(tid) * static_cast<long long>(nn_I)) / nth_used);
                iReg r1 = static_cast<iReg>((static_cast<long long>(tid + 1) * static_cast<long long>(nn_I)) / nth_used);
                iExt *to = &thread_offsets[static_cast<std::size_t>(tid) * static_cast<std::size_t>(nc_I)];
                for (iReg c = 0; c < nc_I; ++c) to[c] += static_cast<iExt>(jc[c]);
                for (iReg r = r0; r < r1; ++r) {
                    for (iExt k = iat_I[r]; k < iat_I[r + 1]; ++k) {
                        rExt val = coef_I[k];
                        if (val == 0.0) continue;
                        iExt dst = to[ja_I[k]]++;
                        ir[dst] = static_cast<mwIndex>(r);
                        pr[dst] = val;
                    }
                }
            }
        }
    } else {
        plhs[0] = mxCreateSparse(static_cast<mwSize>(nn_I), static_cast<mwSize>(nc_I), 1, mxREAL);
        mwIndex *jc = mxGetJc(plhs[0]);
        for (iReg c = 0; c <= nc_I; ++c) jc[c] = 0;
    }

    delete[] iat_I;
    delete[] ja_I;
    delete[] coef_I;
}
