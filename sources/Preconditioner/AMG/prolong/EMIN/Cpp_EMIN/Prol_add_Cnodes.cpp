#include <cstdlib>
#include <omp.h>
#include "Prol_add_Cnodes.h"

int Prol_add_Cnodes(const int np, const iReg nn, const iReg nn_C,
                    const iReg *RESTRICT fcnode, const iExt *RESTRICT iat_in,
                    const iReg *RESTRICT ja_in, const rExt *RESTRICT coef_in,
                    iExt *&iat_out, iReg *&ja_out, rExt *&coef_out) {
    iExt nt_out = iat_in[nn] + static_cast<iExt>(nn_C);
    iat_out  = static_cast<iExt*>(std::malloc((static_cast<std::size_t>(nn) + 1) * sizeof(iExt)));
    ja_out   = static_cast<iReg*>(std::malloc(static_cast<std::size_t>(nt_out) * sizeof(iReg)));
    coef_out = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(nt_out) * sizeof(rExt)));
    if (!iat_out || !ja_out || !coef_out) return 1;

    iExt *pt_loc = static_cast<iExt*>(std::malloc((static_cast<std::size_t>(np) + 1) * sizeof(iExt)));
    if (!pt_loc) return 2;

    #pragma omp parallel num_threads(np)
    {
        int mythid = omp_get_thread_num();
        iReg bsize = nn / np;
        iReg resto = nn % np;
        iReg firstrow, nrowth;
        if (mythid <= resto) {
            nrowth = bsize + 1;
            firstrow = mythid * nrowth;
            if (mythid == resto) nrowth--;
        } else {
            nrowth = bsize;
            firstrow = mythid * bsize + resto;
        }
        iReg lastrow = firstrow + nrowth;

        iExt count = 0;
        for (iReg i = firstrow; i < lastrow; ++i) {
            if (fcnode[i] >= 0) ++count;
        }
        pt_loc[mythid + 1] = count;
        #pragma omp barrier

        #pragma omp single
        {
            pt_loc[0] = 0;
            for (int i = 0; i < np; ++i) pt_loc[i + 1] += pt_loc[i];
        }

        iExt iend = iat_in[firstrow];
        iExt ind_out = iend + pt_loc[mythid];
        for (iReg irow = firstrow; irow < lastrow; ++irow) {
            iat_out[irow] = ind_out;
            iExt istart = iend;
            iend = iat_in[irow + 1];
            iReg node = fcnode[irow];
            if (node >= 0) {
                ja_out[ind_out] = node;
                coef_out[ind_out] = 1.0;
                ++ind_out;
            } else {
                for (iExt j = istart; j < iend; ++j) {
                    ja_out[ind_out] = ja_in[j];
                    coef_out[ind_out] = coef_in[j];
                    ++ind_out;
                }
            }
        }
        if (mythid == np - 1) iat_out[nn] = nt_out;
    }

    std::free(pt_loc);
    return 0;
}
