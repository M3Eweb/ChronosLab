#include "mex_c_utils.h"
#include <algorithm>
#include <omp.h>
#include <vector>

// S_Fc = MEX_mkSoC_FcC(S_sym, Fclist, np)
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 3 || nlhs != 1) {
        mexErrMsgIdAndTxt("MEX_mkSoC_FcC:badArgCount",
                          "Expected 3 inputs and 1 output.");
    }
    if (!mxIsSparse(prhs[0]) || mxIsComplex(prhs[0]) || !mxIsDouble(prhs[0])) {
        mexErrMsgIdAndTxt("MEX_mkSoC_FcC:badMatrix",
                          "S_sym must be a sparse real double matrix.");
    }
    if (mxIsSparse(prhs[1]) || mxIsComplex(prhs[1]) || !mxIsDouble(prhs[1])) {
        mexErrMsgIdAndTxt("MEX_mkSoC_FcC:badFclist",
                          "Fclist must be a full real double vector.");
    }

    const mxArray *S_sym = prhs[0];
    const iReg nn = static_cast<iReg>(mxGetM(S_sym));
    if (static_cast<iReg>(mxGetN(S_sym)) != nn) {
        mexErrMsgIdAndTxt("MEX_mkSoC_FcC:notSquare", "S_sym must be square.");
    }

    const iReg nFc = static_cast<iReg>(mxGetNumberOfElements(prhs[1]));
    const double *fc_dbl = mxGetDoubles(prhs[1]);
    const int np = std::max(1, static_cast<int>(mxGetScalar(prhs[2])));

    if (nFc == 0) {
        plhs[0] = mxCreateSparse(0, 0, 1, mxREAL);
        mxGetJc(plhs[0])[0] = 0;
        return;
    }

    std::vector<iReg> g2f(static_cast<std::size_t>(nn), -1);
    std::vector<iReg> f2g(static_cast<std::size_t>(nFc));
    for (iReg f = 0; f < nFc; ++f) {
        const iReg g = static_cast<iReg>(fc_dbl[f]) - 1;
        if (g < 0 || g >= nn) {
            mexErrMsgIdAndTxt("MEX_mkSoC_FcC:indexOutOfRange",
                              "Fclist entries must lie in [1, size(S_sym,1)].");
        }
        f2g[f] = g;
        g2f[g] = f;
    }

    const mwIndex *jc = mxGetJc(S_sym);
    const mwIndex *ir = mxGetIr(S_sym);
    const double  *pr = mxGetDoubles(S_sym);

    std::vector<std::vector<iReg>> thr_ir(static_cast<std::size_t>(np));
    std::vector<int>  col_tid(static_cast<std::size_t>(nFc), 0);
    std::vector<iExt> col_off(static_cast<std::size_t>(nFc), 0);
    std::vector<iExt> col_len(static_cast<std::size_t>(nFc), 0);
    iExt nt_total = 0;

    // Build distance-two graph restricted to Fclist directly in CSC order.
    #pragma omp parallel num_threads(np) reduction(+:nt_total)
    {
        const int tid = omp_get_thread_num();
        std::vector<iReg> &arena = thr_ir[static_cast<std::size_t>(tid)];
        std::vector<int> marker(static_cast<std::size_t>(nFc), 0);
        std::vector<iReg> col_rows;
        col_rows.reserve(64);
        int stamp = 0;

        #pragma omp for schedule(dynamic, 64)
        for (iReg f1 = 0; f1 < nFc; ++f1) {
            if (stamp > 1000000000) {
                std::fill(marker.begin(), marker.end(), 0);
                stamp = 0;
            }
            stamp++;
            marker[f1] = stamp;
            col_rows.clear();

            const iReg u = f2g[f1];
            for (mwIndex p = jc[u]; p < jc[u + 1]; ++p) {
                if (pr[p] == 0.0) continue;
                const iReg k = static_cast<iReg>(ir[p]);
                if (k == u) continue;
                for (mwIndex q = jc[k]; q < jc[k + 1]; ++q) {
                    if (pr[q] == 0.0) continue;
                    const iReg v = static_cast<iReg>(ir[q]);
                    if (v == k) continue;
                    const iReg f2 = g2f[v];
                    if (f2 >= 0 && marker[f2] != stamp) {
                        marker[f2] = stamp;
                        col_rows.push_back(f2);
                    }
                }
            }

            std::sort(col_rows.begin(), col_rows.end());
            col_tid[f1] = tid;
            col_off[f1] = static_cast<iExt>(arena.size());
            const iExt len = static_cast<iExt>(col_rows.size());
            col_len[f1] = len;
            arena.insert(arena.end(), col_rows.begin(), col_rows.end());
            nt_total += len;
        }
    }

    plhs[0] = mxCreateSparse(static_cast<mwSize>(nFc), static_cast<mwSize>(nFc),
                             static_cast<mwSize>(std::max<iExt>(1, nt_total)), mxREAL);
    mwIndex *ojc = mxGetJc(plhs[0]);
    mwIndex *oir = mxGetIr(plhs[0]);
    double  *opr = mxGetDoubles(plhs[0]);

    ojc[0] = 0;
    for (iReg f1 = 0; f1 < nFc; ++f1) {
        ojc[f1 + 1] = ojc[f1] + static_cast<mwIndex>(col_len[f1]);
    }

    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg f1 = 0; f1 < nFc; ++f1) {
        const iExt len = col_len[f1];
        if (len == 0) continue;
        const iReg *src = thr_ir[static_cast<std::size_t>(col_tid[f1])].data() + col_off[f1];
        mwIndex dst = ojc[f1];
        for (iExt k = 0; k < len; ++k) {
            oir[dst + static_cast<mwIndex>(k)] = static_cast<mwIndex>(src[k]);
            opr[dst + static_cast<mwIndex>(k)] = 1.0;
        }
    }
}
