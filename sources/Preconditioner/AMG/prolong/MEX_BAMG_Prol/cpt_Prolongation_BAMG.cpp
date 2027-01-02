#include "mex_csc_csr.h"
#include "BAMG.h"
#include "BAMG_params.h"
#include "DebEnv.h"
#include <algorithm>
#include <cstdio>
#include <omp.h>
#include <vector>

// [mat_I, c_mark] = cpt_Prolongation_BAMG(level, np, itmax_vol, dist_min, dist_max,
//                                         mmax, maxcond, maxrownrm, tol_vol, eps_prol,
//                                         mat_S, ntv, fcnodes, TV, nn_I, nc_I, verb)
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 17 || nlhs != 2) {
        mexErrMsgIdAndTxt("BAMG:badArgCount", "Expected 17 inputs and 2 outputs.");
    }
    if (!mxIsSparse(prhs[10]) || mxIsComplex(prhs[10]) || !mxIsDouble(prhs[10])) {
        mexErrMsgIdAndTxt("BAMG:badMatrix", "mat_S must be a sparse real double matrix.");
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
    const mxArray *mat_S = prhs[10];
    const iReg nn_S      = static_cast<iReg>(mxGetM(mat_S));
    if (static_cast<iReg>(mxGetN(mat_S)) != nn_S) {
        mexErrMsgIdAndTxt("BAMG:notSquare", "mat_S must be square.");
    }
    const iReg ntv       = static_cast<iReg>(mxGetScalar(prhs[11]));
    const iReg *fcnodes  = mexGetCheckedInts<iReg>(prhs[12], "BAMG:badType", "fcnodes");
    const rExt *TV_colm  = mxGetDoubles(prhs[13]);
    const iReg nn_I      = static_cast<iReg>(mxGetScalar(prhs[14]));
    const iReg nc_I      = static_cast<iReg>(mxGetScalar(prhs[15]));
    const int  verb      = static_cast<int>(mxGetScalar(prhs[16]));

    std::vector<iExt> iat_S;
    std::vector<iReg> ja_S;
    chronos_mex::cscToCsrPattern(mat_S, np, iat_S, ja_S, false, false);

    // Parallel transpose of column-major TV [nn_S x ntv] into row-major TV pointers expected by BAMG.
    std::vector<rExt> tv_flat(static_cast<std::size_t>(nn_S) * static_cast<std::size_t>(ntv));
    std::vector<rExt*> tv_ptr(static_cast<std::size_t>(nn_S));
    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg i = 0; i < nn_S; ++i) {
        rExt *row = tv_flat.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(ntv);
        tv_ptr[static_cast<std::size_t>(i)] = row;
        for (iReg j = 0; j < ntv; ++j) {
            row[static_cast<std::size_t>(j)] =
                TV_colm[static_cast<std::size_t>(j) * static_cast<std::size_t>(nn_S) + static_cast<std::size_t>(i)];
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
    const int ierr = BAMG(params, np, 0, nn_S, nn_S, iat_S.data(), ja_S.data(), ntv, fcnodes,
                          tv_ptr.empty() ? nullptr : const_cast<const rExt* const*>(tv_ptr.data()),
                          nt_I, vec_iat_I, vec_ja_I, vec_coef_I, vec_c_mark);
    DebEnv.CloseDebugLog();
    if (ierr != 0) {
        mexErrMsgIdAndTxt("BAMG:computeError", "BAMG failed with error code %d.", ierr);
    }

    plhs[0] = chronos_mex::csrToMxSparse(nn_I, nc_I, vec_iat_I.data(), vec_ja_I.data(), vec_coef_I.data(), np);

    plhs[1] = mxCreateDoubleMatrix(static_cast<mwSize>(nn_I), 1, mxREAL);
    double *cm = mxGetDoubles(plhs[1]);
    for (iReg i = 0; i < nn_I; ++i) cm[i] = static_cast<double>(vec_c_mark[i]);
}
