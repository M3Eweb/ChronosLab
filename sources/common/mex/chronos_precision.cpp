#include "mex.h"
#include "precision.h"

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    (void)prhs;
    if (nrhs != 0 || nlhs > 1) {
        mexErrMsgIdAndTxt("chronos_precision:badArgCount",
                          "Usage: p = chronos_precision()");
    }

    const char *fields[] = {"iReg", "iExt", "iGlo", "iRegBits", "iExtBits", "iGloBits"};
    mxArray *out = mxCreateStructMatrix(1, 1, 6, fields);

    mxSetFieldByNumber(out, 0, 0, mxCreateString(IREG_LONG ? "int64" : "int32"));
    mxSetFieldByNumber(out, 0, 1, mxCreateString(IEXT_LONG ? "int64" : "int32"));
    mxSetFieldByNumber(out, 0, 2, mxCreateString(IGLO_LONG ? "int64" : "int32"));
    mxSetFieldByNumber(out, 0, 3, mxCreateDoubleScalar(IREG_LONG ? 64.0 : 32.0));
    mxSetFieldByNumber(out, 0, 4, mxCreateDoubleScalar(IEXT_LONG ? 64.0 : 32.0));
    mxSetFieldByNumber(out, 0, 5, mxCreateDoubleScalar(IGLO_LONG ? 64.0 : 32.0));

    plhs[0] = out;
}
