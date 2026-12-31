#include "pmis_core.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <omp.h>
#include <vector>

namespace {

mxArray *exportSymSparseFromCSC(iReg nn,
                                const mwIndex *jc,
                                const mwIndex *ir,
                                const double *pr,
                                int np)
{
    std::vector<iExt> cnt(static_cast<std::size_t>(nn), 0);
    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        iExt c = 0;
        for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
            if (static_cast<iReg>(ir[k]) != j && pr[k] != 0.0) c++;
        }
        cnt[j] = c;
    }

    iExt nt = 0;
    for (iReg j = 0; j < nn; ++j) nt += cnt[j];

    mxArray *res = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                                  static_cast<mwSize>(std::max<iExt>(1, nt)), mxREAL);
    mwIndex *ojc = mxGetJc(res);
    mwIndex *oir = mxGetIr(res);
    double  *opr = mxGetDoubles(res);
    ojc[0] = 0;
    for (iReg j = 0; j < nn; ++j) ojc[j + 1] = ojc[j] + static_cast<mwIndex>(cnt[j]);

    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        mwIndex dst = ojc[j];
        for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
            const mwIndex row = ir[k];
            if (static_cast<iReg>(row) != j && pr[k] != 0.0) {
                oir[dst] = row;
                opr[dst] = 1.0;
                dst++;
            }
        }
    }
    return res;
}

mxArray *exportSymSparseFromPattern(iReg nn,
                                    const std::vector<iExt> &sym_ptr,
                                    const std::vector<iReg> &sym_idx,
                                    int np)
{
    const iExt nt = sym_ptr[nn];
    mxArray *res = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                                  static_cast<mwSize>(std::max<iExt>(1, nt)), mxREAL);
    mwIndex *ojc = mxGetJc(res);
    mwIndex *oir = mxGetIr(res);
    double  *opr = mxGetDoubles(res);

    for (iReg j = 0; j <= nn; ++j) ojc[j] = static_cast<mwIndex>(sym_ptr[j]);
    #pragma omp parallel for schedule(static) num_threads(np)
    for (iExt p = 0; p < nt; ++p) {
        oir[p] = static_cast<mwIndex>(sym_idx[p]);
        opr[p] = 1.0;
    }
    return res;
}

} // namespace

// [fcnode, clist, flist, S_sym] = MEX_cptPMIS(S, fcnode_in, isSymS, np, rand_vec)
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 5 || (nlhs != 3 && nlhs != 4)) {
        mexErrMsgIdAndTxt("MEX_cptPMIS:badArgCount",
                          "Expected 5 inputs and 3 or 4 outputs.");
    }
    if (!mxIsSparse(prhs[0]) || mxIsComplex(prhs[0]) || !mxIsDouble(prhs[0])) {
        mexErrMsgIdAndTxt("MEX_cptPMIS:badMatrix",
                          "S must be a sparse real double matrix.");
    }
    if (mxIsSparse(prhs[1]) || mxIsComplex(prhs[1]) || !mxIsDouble(prhs[1])) {
        mexErrMsgIdAndTxt("MEX_cptPMIS:badFcnode",
                          "fcnode_in must be a full real double vector.");
    }
    if (mxIsSparse(prhs[4]) || mxIsComplex(prhs[4]) || !mxIsDouble(prhs[4])) {
        mexErrMsgIdAndTxt("MEX_cptPMIS:badRand",
                          "rand_vec must be a full real double vector.");
    }

    const mxArray *S = prhs[0];
    const iReg nn = static_cast<iReg>(mxGetM(S));
    if (static_cast<iReg>(mxGetN(S)) != nn) {
        mexErrMsgIdAndTxt("MEX_cptPMIS:notSquare", "S must be square.");
    }
    if (static_cast<iReg>(mxGetNumberOfElements(prhs[1])) != nn ||
        static_cast<iReg>(mxGetNumberOfElements(prhs[4])) != nn) {
        mexErrMsgIdAndTxt("MEX_cptPMIS:dimMismatch",
                          "fcnode_in and rand_vec must have length size(S,1).");
    }

    const bool isSymS = mxIsLogicalScalar(prhs[2])
        ? mxIsLogicalScalarTrue(prhs[2])
        : (mxGetScalar(prhs[2]) != 0.0);
    const int np = std::max(1, static_cast<int>(mxGetScalar(prhs[3])));
    const bool need_sym = (nlhs >= 4);

    if (nn == 0) {
        plhs[0] = mxCreateDoubleMatrix(0, 1, mxREAL);
        plhs[1] = mxCreateDoubleMatrix(0, 1, mxREAL);
        plhs[2] = mxCreateDoubleMatrix(0, 1, mxREAL);
        if (need_sym) {
            plhs[3] = mxCreateSparse(0, 0, 1, mxREAL);
            mxGetJc(plhs[3])[0] = 0;
        }
        return;
    }

    const mwIndex *jc = mxGetJc(S);
    const mwIndex *ir = mxGetIr(S);
    const double  *pr = mxGetDoubles(S);
    const double  *fc_in = mxGetDoubles(prhs[1]);
    const double  *rvec  = mxGetDoubles(prhs[4]);

    std::vector<double> w(static_cast<std::size_t>(nn));
    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        iExt deg = 0;
        for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
            if (static_cast<iReg>(ir[k]) != j && pr[k] != 0.0) deg++;
        }
        w[j] = static_cast<double>(deg) + rvec[j];
    }

    std::vector<iExt> sym_ptr;
    std::vector<iReg> sym_idx;
    if (!isSymS) {
        chronos_pmis::buildSymPattern(nn, S, np, sym_ptr, sym_idx);
    }

    std::unique_ptr<std::atomic<int8_t>[]> state(new std::atomic<int8_t>[static_cast<std::size_t>(nn)]);
    for (iReg i = 0; i < nn; ++i) {
        state[static_cast<std::size_t>(i)].store(fc_in[i] < 0.0 ? -1 : 0, std::memory_order_relaxed);
    }

    chronos_pmis::runLubyPMIS(nn, jc, ir, pr, isSymS, sym_ptr, sym_idx, state, w, np);

    plhs[0] = mxCreateDoubleMatrix(static_cast<mwSize>(nn), 1, mxREAL);
    double *fc_out = mxGetDoubles(plhs[0]);

    iReg nc = 0;
    iReg nf = 0;
    for (iReg i = 0; i < nn; ++i) {
        if (state[static_cast<std::size_t>(i)].load(std::memory_order_relaxed) > 0) nc++;
        else nf++;
    }

    plhs[1] = mxCreateDoubleMatrix(static_cast<mwSize>(nc), 1, mxREAL);
    plhs[2] = mxCreateDoubleMatrix(static_cast<mwSize>(nf), 1, mxREAL);
    double *clist = mxGetDoubles(plhs[1]);
    double *flist = mxGetDoubles(plhs[2]);

    iReg ic = 0;
    iReg jf = 0;
    for (iReg i = 0; i < nn; ++i) {
        if (state[static_cast<std::size_t>(i)].load(std::memory_order_relaxed) > 0) {
            ic++;
            fc_out[i] = static_cast<double>(ic);
            clist[ic - 1] = static_cast<double>(i + 1);
        } else {
            jf++;
            fc_out[i] = -static_cast<double>(jf);
            flist[jf - 1] = static_cast<double>(i + 1);
        }
    }

    if (need_sym) {
        if (isSymS) {
            plhs[3] = exportSymSparseFromCSC(nn, jc, ir, pr, np);
        } else {
            plhs[3] = exportSymSparseFromPattern(nn, sym_ptr, sym_idx, np);
        }
    }
}
