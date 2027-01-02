#include "pmis_core.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <omp.h>
#include <vector>

// [fcnode, Clist, Fclist, Fflist] = MEX_aggPMIS(S, fcnode_in, isSymS, np, rand1, seed2)
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 6 || nlhs != 4) {
        mexErrMsgIdAndTxt("MEX_aggPMIS:badArgCount",
                          "Expected 6 inputs and 4 outputs.");
    }
    if (!mxIsSparse(prhs[0]) || mxIsComplex(prhs[0]) || !mxIsDouble(prhs[0])) {
        mexErrMsgIdAndTxt("MEX_aggPMIS:badMatrix",
                          "S must be a sparse real double matrix.");
    }
    if (mxIsSparse(prhs[1]) || mxIsComplex(prhs[1]) || !mxIsDouble(prhs[1])) {
        mexErrMsgIdAndTxt("MEX_aggPMIS:badFcnode",
                          "fcnode_in must be a full real double vector.");
    }
    if (mxIsSparse(prhs[4]) || mxIsComplex(prhs[4]) || !mxIsDouble(prhs[4])) {
        mexErrMsgIdAndTxt("MEX_aggPMIS:badRand",
                          "rand1 must be a full real double vector.");
    }

    const mxArray *S = prhs[0];
    const iReg nn = static_cast<iReg>(mxGetM(S));
    if (static_cast<iReg>(mxGetN(S)) != nn) {
        mexErrMsgIdAndTxt("MEX_aggPMIS:notSquare", "S must be square.");
    }
    if (static_cast<iReg>(mxGetNumberOfElements(prhs[1])) != nn ||
        static_cast<iReg>(mxGetNumberOfElements(prhs[4])) != nn) {
        mexErrMsgIdAndTxt("MEX_aggPMIS:dimMismatch",
                          "fcnode_in and rand1 must have length size(S,1).");
    }

    const bool isSymS = mxIsLogicalScalar(prhs[2])
        ? mxIsLogicalScalarTrue(prhs[2])
        : (mxGetScalar(prhs[2]) != 0.0);
    const int np = std::max(1, static_cast<int>(mxGetScalar(prhs[3])));
    const uint64_t seed2 = static_cast<uint64_t>(mxGetScalar(prhs[5]));

    if (nn == 0) {
        plhs[0] = mxCreateDoubleMatrix(0, 1, mxREAL);
        plhs[1] = mxCreateDoubleMatrix(0, 1, mxREAL);
        plhs[2] = mxCreateDoubleMatrix(0, 1, mxREAL);
        plhs[3] = mxCreateDoubleMatrix(0, 1, mxREAL);
        return;
    }

    const mwIndex *jc = mxGetJc(S);
    const mwIndex *ir = mxGetIr(S);
    const double  *pr = mxGetDoubles(S);
    const double  *fc_in = mxGetDoubles(prhs[1]);
    const double  *rvec1 = mxGetDoubles(prhs[4]);

    std::vector<double> w1(static_cast<std::size_t>(nn));
    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        iExt deg = 0;
        for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
            if (static_cast<iReg>(ir[k]) != j && pr[k] != 0.0) deg++;
        }
        w1[j] = static_cast<double>(deg) + rvec1[j];
    }

    std::vector<iExt> sym_ptr;
    std::vector<iReg> sym_idx;
    if (!isSymS) {
        chronos_pmis::buildSymPattern(nn, S, np, sym_ptr, sym_idx);
    }

    std::unique_ptr<std::atomic<int8_t>[]> state1(new std::atomic<int8_t>[static_cast<std::size_t>(nn)]);
    for (iReg i = 0; i < nn; ++i) {
        state1[static_cast<std::size_t>(i)].store(fc_in[i] < 0.0 ? -1 : 0, std::memory_order_relaxed);
    }

    // Stage 1 PMIS on S.
    chronos_pmis::runLubyPMIS(nn, jc, ir, pr, isSymS, sym_ptr, sym_idx, state1, w1, np);

    std::vector<iReg> g2f(static_cast<std::size_t>(nn), -1);
    std::vector<iReg> f2g;
    std::vector<iReg> fflist_idx;
    f2g.reserve(static_cast<std::size_t>(nn / 4 + 1));
    fflist_idx.reserve(static_cast<std::size_t>(nn));
    for (iReg i = 0; i < nn; ++i) {
        if (state1[static_cast<std::size_t>(i)].load(std::memory_order_relaxed) > 0) {
            g2f[i] = static_cast<iReg>(f2g.size());
            f2g.push_back(i);
        } else {
            fflist_idx.push_back(i);
        }
    }
    const iReg nCFc = static_cast<iReg>(f2g.size());

    // Build distance-two graph on stage-1 coarse nodes directly in C++.
    std::vector<std::vector<iReg>> thr_ir(static_cast<std::size_t>(np));
    std::vector<int>  col_tid(static_cast<std::size_t>(nCFc), 0);
    std::vector<iExt> col_off(static_cast<std::size_t>(nCFc), 0);
    std::vector<iExt> col_len(static_cast<std::size_t>(nCFc), 0);
    iExt nt_fc = 0;

    #pragma omp parallel num_threads(np) reduction(+:nt_fc)
    {
        const int tid = omp_get_thread_num();
        std::vector<iReg> &arena = thr_ir[static_cast<std::size_t>(tid)];
        std::vector<int> marker(static_cast<std::size_t>(nCFc), 0);
        std::vector<iReg> col_rows;
        col_rows.reserve(64);
        int stamp = 0;

        #pragma omp for schedule(dynamic, 64)
        for (iReg f1 = 0; f1 < nCFc; ++f1) {
            if (stamp > 1000000000) {
                std::fill(marker.begin(), marker.end(), 0);
                stamp = 0;
            }
            stamp++;
            marker[f1] = stamp;
            col_rows.clear();

            const iReg u = f2g[f1];
            if (isSymS) {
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
            } else {
                for (iExt p = sym_ptr[u]; p < sym_ptr[u + 1]; ++p) {
                    const iReg k = sym_idx[p];
                    for (iExt q = sym_ptr[k]; q < sym_ptr[k + 1]; ++q) {
                        const iReg v = sym_idx[q];
                        const iReg f2 = g2f[v];
                        if (f2 >= 0 && marker[f2] != stamp) {
                            marker[f2] = stamp;
                            col_rows.push_back(f2);
                        }
                    }
                }
            }

            col_tid[f1] = tid;
            col_off[f1] = static_cast<iExt>(arena.size());
            const iExt len = static_cast<iExt>(col_rows.size());
            col_len[f1] = len;
            arena.insert(arena.end(), col_rows.begin(), col_rows.end());
            nt_fc += len;
        }
    }

    std::vector<iExt> fc_ptr(static_cast<std::size_t>(nCFc) + 1, 0);
    for (iReg f1 = 0; f1 < nCFc; ++f1) fc_ptr[f1 + 1] = fc_ptr[f1] + col_len[f1];
    std::vector<iReg> fc_idx(static_cast<std::size_t>(nt_fc));
    std::vector<double> w2(static_cast<std::size_t>(nCFc));

    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg f1 = 0; f1 < nCFc; ++f1) {
        const iExt len = col_len[f1];
        if (len > 0) {
            const iReg *src = thr_ir[static_cast<std::size_t>(col_tid[f1])].data() + col_off[f1];
            const iExt dst = fc_ptr[f1];
            for (iExt k = 0; k < len; ++k) fc_idx[dst + k] = src[k];
        }
        w2[f1] = static_cast<double>(len) + chronos_pmis::splitmix64ToUnitDouble(seed2, static_cast<uint64_t>(f1));
    }

    std::unique_ptr<std::atomic<int8_t>[]> state2(new std::atomic<int8_t>[static_cast<std::size_t>(nCFc)]);
    for (iReg f1 = 0; f1 < nCFc; ++f1) {
        state2[static_cast<std::size_t>(f1)].store(0, std::memory_order_relaxed);
    }

    std::vector<iExt> empty_ptr;
    std::vector<iReg> empty_idx;
    // Stage 2 PMIS on symmetric distance-two graph.
    chronos_pmis::runLubyPMIS(nCFc, fc_ptr.data(), fc_idx.data(), static_cast<const double*>(nullptr),
                              true, empty_ptr, empty_idx, state2, w2, np);

    std::vector<iReg> clist_idx;
    std::vector<iReg> fclist_idx;
    clist_idx.reserve(static_cast<std::size_t>(nCFc / 2 + 1));
    fclist_idx.reserve(static_cast<std::size_t>(nCFc));
    std::vector<unsigned char> isC(static_cast<std::size_t>(nn), 0);

    for (iReg f1 = 0; f1 < nCFc; ++f1) {
        const iReg g = f2g[f1];
        if (state2[static_cast<std::size_t>(f1)].load(std::memory_order_relaxed) > 0) {
            clist_idx.push_back(g);
            isC[g] = 1;
        } else {
            fclist_idx.push_back(g);
        }
    }

    const iReg nC  = static_cast<iReg>(clist_idx.size());
    const iReg nFc = static_cast<iReg>(fclist_idx.size());
    const iReg nFf = static_cast<iReg>(fflist_idx.size());

    plhs[0] = mxCreateDoubleMatrix(static_cast<mwSize>(nn), 1, mxREAL);
    plhs[1] = mxCreateDoubleMatrix(static_cast<mwSize>(nC), 1, mxREAL);
    plhs[2] = mxCreateDoubleMatrix(static_cast<mwSize>(nFc), 1, mxREAL);
    plhs[3] = mxCreateDoubleMatrix(static_cast<mwSize>(nFf), 1, mxREAL);

    double *fc_out = mxGetDoubles(plhs[0]);
    double *c_out  = mxGetDoubles(plhs[1]);
    double *fcl_out = mxGetDoubles(plhs[2]);
    double *ffl_out = mxGetDoubles(plhs[3]);

    iReg ic = 0;
    iReg jf = 0;
    for (iReg i = 0; i < nn; ++i) {
        if (isC[i]) {
            ic++;
            fc_out[i] = static_cast<double>(ic);
        } else {
            jf++;
            fc_out[i] = -static_cast<double>(jf);
        }
    }
    for (iReg i = 0; i < nC; ++i)  c_out[i]   = static_cast<double>(clist_idx[i] + 1);
    for (iReg i = 0; i < nFc; ++i) fcl_out[i] = static_cast<double>(fclist_idx[i] + 1);
    for (iReg i = 0; i < nFf; ++i) ffl_out[i] = static_cast<double>(fflist_idx[i] + 1);
}
