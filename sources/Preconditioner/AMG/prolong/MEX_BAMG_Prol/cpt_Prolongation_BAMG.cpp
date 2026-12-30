#include "mex_c_utils.h"
#include "BAMG.h"
#include "BAMG_params.h"
#include "DebEnv.h"
#include <algorithm>
#include <cstdio>
#include <omp.h>
#include <vector>

// Returns [mat_I (sparse), c_mark] via zero-copy inputs, C++ TV transpose, and OpenMP CSR->CSC
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    if (nrhs != 19 || nlhs != 2) {
        mexErrMsgIdAndTxt("BAMG:badArgCount", "Expected 19 inputs and 2 outputs.");
    }

    const int  level     = static_cast<int>(mxGetScalar(prhs[0]));
    const int  np        = std::max(1, static_cast<int>(mxGetScalar(prhs[1])));
    const iReg itmax_vol = static_cast<iReg>(mxGetScalar(prhs[2]));
    const iReg dist_min  = static_cast<iReg>(mxGetScalar(prhs[3]));
    const iReg dist_max  = static_cast<iReg>(mxGetScalar(prhs[4]));
    const iReg mmax      = static_cast<iReg>(mxGetScalar(prhs[5]));
    const rExt maxcond   = mxGetScalar(prhs[6]);
    const rExt maxrownrm = mxGetScalar(prhs[7]);
    const rExt tol_vol   = mxGetScalar(prhs[8]);
    const rExt eps_prol  = mxGetScalar(prhs[9]);
    const iReg nn_S      = static_cast<iReg>(mxGetScalar(prhs[10]));
    const iExt *iat_S    = mexGetCheckedInts<iExt>(prhs[11], "BAMG:badType", "iat_S");
    const iReg *ja_S     = mexGetCheckedInts<iReg>(prhs[12], "BAMG:badType", "ja_S");
    const iReg ntv       = static_cast<iReg>(mxGetScalar(prhs[13]));
    const iReg *fcnodes  = mexGetCheckedInts<iReg>(prhs[14], "BAMG:badType", "fcnodes");
    const rExt *TV_colm  = mxGetDoubles(prhs[15]);
    const iReg nn_I      = static_cast<iReg>(mxGetScalar(prhs[16]));
    const iReg nc_I      = static_cast<iReg>(mxGetScalar(prhs[17]));
    const int  verb      = static_cast<int>(mxGetScalar(prhs[18]));

    // Transpose column-major TV [nn_S x ntv] into row-major TV pointers expected by BAMG
    std::vector<rExt> tv_flat(static_cast<std::size_t>(nn_S) * static_cast<std::size_t>(ntv));
    std::vector<rExt*> tv_ptr(static_cast<std::size_t>(nn_S));
    for (iReg i = 0; i < nn_S; ++i) {
        tv_ptr[static_cast<std::size_t>(i)] = tv_flat.data() +
            static_cast<std::size_t>(i) * static_cast<std::size_t>(ntv);
    }
    for (iReg j = 0; j < ntv; ++j) {
        const rExt *col = TV_colm + static_cast<std::size_t>(j) * static_cast<std::size_t>(nn_S);
        for (iReg i = 0; i < nn_S; ++i) {
            tv_ptr[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                col[static_cast<std::size_t>(i)];
        }
    }

    if (level == 1) {
        DebEnv.SetDebEnv(np, "w");
    } else {
        DebEnv.OpenDebugLog("a");
    }
    if (DEBUG && BAMG_DEBUG) {
        std::fprintf(DebEnv.r_logfile, "\n+++++++++++++++ LEVEL %2d +++++++++++++++\n\n", level);
        std::fflush(DebEnv.r_logfile);
        for (int i = 0; i < np; ++i) {
            std::fprintf(DebEnv.t_logfile[static_cast<std::size_t>(i)],
                         "\n+++++++++++++++ LEVEL %2d +++++++++++++++\n\n", level);
            std::fflush(DebEnv.t_logfile[static_cast<std::size_t>(i)]);
        }
    }

    BAMG_params params;
    params.verbosity = verb;
    params.itmax_vol = itmax_vol;
    params.dist_min  = dist_min;
    params.dist_max  = dist_max;
    params.mmax      = mmax;
    params.maxcond   = maxcond;
    params.maxrownrm = maxrownrm;
    params.tol_vol   = tol_vol;
    params.eps       = eps_prol;

    iExt nt_I = 0;
    std::vector<iExt> vec_iat_I;
    std::vector<iReg> vec_ja_I, vec_c_mark;
    std::vector<rExt> vec_coef_I;
    int ierr = BAMG(params, np, 0, nn_S, nn_S, iat_S, ja_S, ntv, fcnodes,
                    tv_ptr.empty() ? nullptr : const_cast<const rExt* const*>(tv_ptr.data()),
                    nt_I, vec_iat_I, vec_ja_I, vec_coef_I, vec_c_mark);
    DebEnv.CloseDebugLog();
    if (ierr != 0) {
        mexErrMsgIdAndTxt("BAMG:computeError", "BAMG failed with error code %d.", ierr);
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
                for (iExt k = vec_iat_I[r]; k < vec_iat_I[r + 1]; ++k) {
                    if (vec_coef_I[k] != 0.0) tc[vec_ja_I[k]]++;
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
                    for (iExt k = vec_iat_I[r]; k < vec_iat_I[r + 1]; ++k) {
                        rExt val = vec_coef_I[k];
                        if (val == 0.0) continue;
                        iExt dst = to[vec_ja_I[k]]++;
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

    plhs[1] = mxCreateDoubleMatrix(static_cast<mwSize>(nn_I), 1, mxREAL);
    double *cm = mxGetDoubles(plhs[1]);
    for (iReg i = 0; i < nn_I; ++i) cm[i] = static_cast<double>(vec_c_mark[i]);
}
