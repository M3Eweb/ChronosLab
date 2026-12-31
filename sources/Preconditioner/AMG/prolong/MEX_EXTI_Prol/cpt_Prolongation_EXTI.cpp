#include "mex_csc_csr.h"
#include "EXTI_prolongation.h"
#include <algorithm>
#include <vector>

namespace {

mxArray *runOneStageEXTI(int level, int np, iReg nn_A, iExt nt_A,
                         const iExt *iat_A, const iReg *ja_A,
                         const rExt *coef_A, const iReg *coef_S,
                         const mxArray *fcn_mx, iReg nn_I, iReg nc_I)
{
    if (static_cast<iReg>(mxGetNumberOfElements(fcn_mx)) != nn_A) {
        mexErrMsgIdAndTxt("EXTI_Prol:dimMismatch", "fcnodes length must match size(A,1).");
    }
    const iReg *fcn = mexGetCheckedInts<iReg>(fcn_mx, "EXTI_Prol:badType", "fcnodes");

    iExt  nt_I   = 0;
    iExt *iat_I  = nullptr;
    iReg *ja_I   = nullptr;
    rExt *coef_I = nullptr;

    const int ierr = EXTI_prolongation(level, np, nn_A, nt_A, iat_A, ja_A, coef_A, coef_S,
                                       fcn, nn_I, nc_I, nt_I, iat_I, ja_I, coef_I);
    if (ierr != 0 || !iat_I) {
        delete[] iat_I;
        delete[] ja_I;
        delete[] coef_I;
        mexErrMsgIdAndTxt("EXTI_Prol:computeError", "EXTI_prolongation failed with error %d.", ierr);
    }

    mxArray *out = chronos_mex::csrToMxSparse(nn_I, nc_I, iat_I, ja_I, coef_I, np);
    delete[] iat_I;
    delete[] ja_I;
    delete[] coef_I;
    return out;
}

} // namespace

// 1-stage: P = cpt_Prolongation_EXTI(level, np, A, S_patt, fcnodes, nn_I, nc_I)
// 2-stage: [P1, P2] = cpt_Prolongation_EXTI(level, np, A, S_patt, fcn1, nn_I1, nc_I1, fcn2, nn_I2, nc_I2)
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    const bool two_stage = (nrhs == 10 && nlhs == 2);
    const bool one_stage = (nrhs == 7  && nlhs == 1);
    if (!one_stage && !two_stage) {
        mexErrMsgIdAndTxt("EXTI_Prol:badArgCount",
                          "Expected (7 inputs, 1 output) or (10 inputs, 2 outputs).");
    }

    const int level = static_cast<int>(mxGetScalar(prhs[0]));
    const int np    = std::max(1, static_cast<int>(mxGetScalar(prhs[1])));
    const mxArray *A      = prhs[2];
    const mxArray *S_patt = prhs[3];

    std::vector<iExt> iat_A;
    std::vector<iReg> ja_A;
    std::vector<rExt> coef_A;
    std::vector<iReg> coef_S;
    chronos_mex::cscPairToCsr(A, S_patt, np, iat_A, ja_A, coef_A, coef_S);

    const iReg nn_A = static_cast<iReg>(mxGetM(A));
    const iExt nt_A = iat_A[static_cast<std::size_t>(nn_A)];

    const iReg nn_I1 = static_cast<iReg>(mxGetScalar(prhs[5]));
    const iReg nc_I1 = static_cast<iReg>(mxGetScalar(prhs[6]));
    plhs[0] = runOneStageEXTI(level, np, nn_A, nt_A, iat_A.data(), ja_A.data(),
                              coef_A.data(), coef_S.data(), prhs[4], nn_I1, nc_I1);

    if (two_stage) {
        const iReg nn_I2 = static_cast<iReg>(mxGetScalar(prhs[8]));
        const iReg nc_I2 = static_cast<iReg>(mxGetScalar(prhs[9]));
        plhs[1] = runOneStageEXTI(level, np, nn_A, nt_A, iat_A.data(), ja_A.data(),
                                  coef_A.data(), coef_S.data(), prhs[7], nn_I2, nc_I2);
    }
}
