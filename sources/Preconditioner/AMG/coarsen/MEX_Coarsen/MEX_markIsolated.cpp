#include "mex_c_utils.h"
#include <algorithm>
#include <omp.h>

// [fcnode, ndir] = MEX_markIsolated(A, np)
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 2 || nlhs != 2) {
        mexErrMsgIdAndTxt("MEX_markIsolated:badArgCount",
                          "Expected 2 inputs and 2 outputs.");
    }
    if (!mxIsSparse(prhs[0]) || mxIsComplex(prhs[0]) || !mxIsDouble(prhs[0])) {
        mexErrMsgIdAndTxt("MEX_markIsolated:badMatrix",
                          "A must be a sparse real double matrix.");
    }

    const mxArray *A = prhs[0];
    const iReg nn = static_cast<iReg>(mxGetM(A));
    if (static_cast<iReg>(mxGetN(A)) != nn) {
        mexErrMsgIdAndTxt("MEX_markIsolated:notSquare", "A must be square.");
    }
    const int np = std::max(1, static_cast<int>(mxGetScalar(prhs[1])));

    plhs[0] = mxCreateDoubleMatrix(static_cast<mwSize>(nn), 1, mxREAL);
    double *fcnode = mxGetDoubles(plhs[0]);

    const mwIndex *jc = mxGetJc(A);
    const double  *pr = mxGetDoubles(A);
    iReg ndir = 0;

    #pragma omp parallel for schedule(static) num_threads(np) reduction(+:ndir)
    for (iReg j = 0; j < nn; ++j) {
        int cnt = 0;
        for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
            if (pr[k] != 0.0) {
                cnt++;
                if (cnt > 1) break;
            }
        }
        if (cnt == 1) {
            fcnode[j] = -2.0;
            ndir++;
        } else {
            fcnode[j] = 0.0;
        }
    }

    plhs[1] = mxCreateDoubleScalar(static_cast<double>(ndir));
}
