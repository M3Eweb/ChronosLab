#include "KapGrad_NSY.h"

void KapGrad_NSY(const int istep, const iReg irow, iReg &mrow, const iReg jendbloc,
                 const iReg lfil, const iExt *RESTRICT iat, const iReg *RESTRICT ja,
                 const rExt *RESTRICT coef, const rExt *RESTRICT coef_T,
                 const rExt *RESTRICT sol_L, const rExt *RESTRICT sol_U,
                 iReg *RESTRICT IWN, iReg *RESTRICT JWN,
                 rExt *RESTRICT WR_L, rExt *RESTRICT WR_U) {
    iReg ind_WR = 0;

    iExt jend = iat[irow + 1];
    for (iExt j = iat[irow]; j < jend; ++j) {
        iReg jjcol = ja[j];
        if (jjcol >= jendbloc) break;
        if (JWN[jjcol] >= 0) {
            ++ind_WR;
            JWN[jjcol] = ind_WR;
            IWN[mrow + ind_WR - 1] = jjcol;
            WR_L[ind_WR - 1] = coef[j];
            WR_U[ind_WR - 1] = coef_T[j];
        }
    }

    for (iReg i = 0; i < mrow; ++i) {
        iReg iirow = IWN[i];
        for (iExt j = iat[iirow]; j < iat[iirow + 1]; ++j) {
            iReg jjcol = ja[j];
            if (jjcol < jendbloc) {
                iReg ind = JWN[jjcol];
                if (ind == 0) {
                    ++ind_WR;
                    JWN[jjcol] = ind_WR;
                    IWN[mrow + ind_WR - 1] = jjcol;
                    WR_L[ind_WR - 1] = sol_L[i] * coef[j];
                    WR_U[ind_WR - 1] = sol_U[i] * coef_T[j];
                } else if (ind > 0) {
                    WR_L[ind - 1] += sol_L[i] * coef[j];
                    WR_U[ind - 1] += sol_U[i] * coef_T[j];
                }
            }
        }
    }

    for (iReg i = 0; i < ind_WR; ++i) {
        WR_L[i] = std::fabs(WR_L[i]) + std::fabs(WR_U[i]);
    }

    if (DEBUG) {
        std::fprintf(dbfile, "IWN: ");
        for (iReg i = 0; i < ind_WR; ++i) {
            std::fprintf(dbfile, " %6" PRIiReg, IWN[mrow + i]);
        }
        std::fprintf(dbfile, "\n");
        std::fprintf(dbfile, "GRAD: ");
        for (iReg i = 0; i < ind_WR; ++i) {
            std::fprintf(dbfile, " %15.6e", 0.5 * WR_L[i]);
        }
        std::fprintf(dbfile, "\n");
    }

    iReg ncut = std::min(lfil, ind_WR);
    ri_sortsplit_nsy(ind_WR, ncut, WR_L, &IWN[mrow]);

    for (iReg i = mrow; i < mrow + ncut; ++i) {
        JWN[IWN[i]] = -istep;
    }
    for (iReg i = mrow + ncut; i < mrow + ind_WR; ++i) {
        JWN[IWN[i]] = 0;
    }

    mrow += ncut;
    heapsort(IWN, mrow);
}
