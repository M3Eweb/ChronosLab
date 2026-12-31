#include "mex_csc_csr.h"
#include "HybridClas_prolongation.h"
#include <algorithm>
#include <cstdlib>
#include <vector>

namespace {
struct FreeGuard {
    void *ptr = nullptr;
    explicit FreeGuard(void *p) : ptr(p) {}
    ~FreeGuard() { std::free(ptr); }
    FreeGuard(const FreeGuard&) = delete;
    FreeGuard& operator=(const FreeGuard&) = delete;
};
} // namespace

// mat_I = cpt_Prolongation_HybridClas(level, np, A, S_patt, fcnodes, nn_I, nc_I)
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 7 || nlhs != 1) {
        mexErrMsgIdAndTxt("HybridClas_Prol:badArgCount", "Expected 7 inputs and 1 output.");
    }

    const int level = static_cast<int>(mxGetScalar(prhs[0]));
    const int np    = std::max(1, static_cast<int>(mxGetScalar(prhs[1])));
    const mxArray *A      = prhs[2];
    const mxArray *S_patt = prhs[3];
    const iReg nn_I = static_cast<iReg>(mxGetScalar(prhs[5]));
    const iReg nc_I = static_cast<iReg>(mxGetScalar(prhs[6]));

    std::vector<iExt> iat_A;
    std::vector<iReg> ja_A;
    std::vector<rExt> coef_A;
    std::vector<iReg> coef_S;
    chronos_mex::cscPairToCsr(A, S_patt, np, iat_A, ja_A, coef_A, coef_S);

    const iReg nn_A = static_cast<iReg>(mxGetM(A));
    const iExt nt_A = iat_A[static_cast<std::size_t>(nn_A)];
    if (static_cast<iReg>(mxGetNumberOfElements(prhs[4])) != nn_A) {
        mexErrMsgIdAndTxt("HybridClas_Prol:dimMismatch", "fcnodes length must match size(A,1).");
    }
    const iReg *fcnodes = mexGetCheckedInts<iReg>(prhs[4], "HybridClas_Prol:badType", "fcnodes");

    std::vector<iReg> vecstart(static_cast<std::size_t>(np) + 1, 0);
    const iReg bsize = nn_A / np;
    const iReg resto = nn_A % np;
    for (int i = 1; i <= resto; ++i) vecstart[i] = vecstart[i - 1] + bsize + 1;
    for (int i = resto + 1; i <= np; ++i) vecstart[i] = vecstart[i - 1] + bsize;

    iExt  nt_I   = 0;
    iExt *iat_I  = nullptr;
    iReg *ja_I   = nullptr;
    rExt *coef_I = nullptr;

    const int ierr = HybridClas_prolongation(
        level, np, vecstart.data(), nn_A, nt_A,
        iat_A.data(), ja_A.data(), coef_A.data(), coef_S.data(),
        fcnodes, nn_I, nc_I, nt_I, iat_I, ja_I, coef_I);

    FreeGuard g_iat(iat_I);
    FreeGuard g_ja(ja_I);
    FreeGuard g_coef(coef_I);

    if (ierr != 0 || !iat_I || !ja_I || !coef_I) {
        mexErrMsgIdAndTxt("HybridClas_Prol:computeError",
                          "HybridClas_prolongation failed with error %d.", ierr);
    }

    plhs[0] = chronos_mex::csrToMxSparse(nn_I, nc_I, iat_I, ja_I, coef_I, np);
}
