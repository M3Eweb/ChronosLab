#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "ONELP_ProlStripe_EXTI.h"
#include "heapsort.hpp"

static const rExt ONE = 1.0;
static const rExt ZERO = 0.0;
static const rExt EPS = std::numeric_limits<rExt>::epsilon();

int ONELP_ProlStripe_EXTI(const iReg firstrow, const iReg lastrow, const iReg nn_loc,
                          const iReg nn_A, const iExt nt_A,
                          const iExt *const iat_A, const iReg *const ja_A,
                          const rExt *const coef_A, const iReg *const coef_S,
                          const iReg *const fcnodes,
                          iReg &nn_P, iExt &nt_P, iExt *iat_P,
                          std::vector<iReg> &ja_P, std::vector<rExt> &coef_P) {
    if (firstrow >= lastrow || nn_loc <= 0) {
        nn_P = 0;
        nt_P = 0;
        iat_P[0] = 0;
        return 0;
    }

    double avg_nnz = (nn_A > 0) ? (20.0 * static_cast<double>(nt_A) / static_cast<double>(nn_A)) : 50.0;
    std::size_t size_scr = static_cast<std::size_t>(std::max(64, static_cast<int>(avg_nnz)));

    // WI stores positive 1-based positions or negative -(j + 1) edge offsets into A.
    std::vector<iExt> WI(static_cast<std::size_t>(nn_A), 0);
    std::vector<iReg> ja_FS;
    std::vector<rExt> coef_FS;
    std::vector<iReg> list_weak;
    ja_FS.reserve(size_scr);
    coef_FS.reserve(size_scr);
    list_weak.reserve(size_scr);

    nn_P = 0;
    iExt ind_P = 0;
    iat_P[0] = ind_P;

    for (iReg inod = firstrow; inod < lastrow; ++inod) {
        iReg inod_coarse = fcnodes[inod];

        if (inod_coarse >= 0) {
            nn_P++;
            ja_P.push_back(inod_coarse);
            coef_P.push_back(ONE);
            ind_P++;
        } else if (inod_coarse == -1) {
            nn_P++;
            iReg n_int = 0;
            list_weak.clear();
            rExt denom = ZERO;
            rExt a_ii = ZERO;

            for (iExt j = iat_A[inod]; j < iat_A[inod + 1]; ++j) {
                iReg jcol = ja_A[j];
                if (jcol == inod) {
                    a_ii = coef_A[j];
                    denom += a_ii;
                } else if (fcnodes[jcol] >= 0) {
                    if (coef_S[j] > 0) {
                        ja_P.push_back(jcol);
                        coef_P.push_back(coef_A[j]);
                        WI[jcol] = static_cast<iExt>(n_int) + 1;
                        n_int++;
                    } else {
                        denom += coef_A[j];
                        WI[jcol] = -(j + 1);
                        list_weak.push_back(jcol);
                    }
                } else if (coef_S[j] < 0) {
                    denom += coef_A[j];
                }
            }

            for (iExt j = iat_A[inod]; j < iat_A[inod + 1]; ++j) {
                if (coef_S[j] <= 0) continue;
                iReg jcol = ja_A[j];
                if (jcol != inod && fcnodes[jcol] < 0) {
                    rExt a_ik = coef_A[j];
                    rExt a_ki_bar = ZERO;
                    rExt ext_sum = ZERO;
                    ja_FS.clear();
                    coef_FS.clear();

                    for (iExt k = iat_A[jcol]; k < iat_A[jcol + 1]; ++k) {
                        if (coef_S[k] <= 0) continue;
                        iReg kcol = ja_A[k];
                        if (kcol == inod) {
                            a_ki_bar = std::min(ZERO, coef_A[k]);
                            ext_sum += a_ki_bar;
                        } else if (fcnodes[kcol] >= 0) {
                            rExt a_kj_bar = std::min(ZERO, coef_A[k]);
                            ja_FS.push_back(kcol);
                            coef_FS.push_back(a_kj_bar);
                            ext_sum += a_kj_bar;
                            if (WI[kcol] <= 0) {
                                rExt value = ZERO;
                                if (WI[kcol] < 0) {
                                    value = coef_A[-WI[kcol] - 1];
                                    denom -= value;
                                }
                                ja_P.push_back(kcol);
                                coef_P.push_back(value);
                                WI[kcol] = static_cast<iExt>(n_int) + 1;
                                n_int++;
                            }
                        }
                    }

                    if (std::fabs(ext_sum) > EPS * std::fabs(a_ii)) {
                        for (std::size_t k = 0; k < ja_FS.size(); ++k) {
                            iExt pos = WI[ja_FS[k]] - 1;
                            coef_P[ind_P + pos] += (a_ik * coef_FS[k]) / ext_sum;
                        }
                        denom += (a_ik * a_ki_bar) / ext_sum;
                    } else {
                        rExt fac = ONE / static_cast<rExt>(ja_FS.size() + 1);
                        denom += a_ik * fac;
                        for (std::size_t k = 0; k < ja_FS.size(); ++k) {
                            iExt pos = WI[ja_FS[k]] - 1;
                            coef_P[ind_P + pos] += a_ik * fac;
                        }
                    }
                }
            }

            if (std::fabs(denom) < EPS) {
                denom = (std::fabs(a_ii) > EPS) ? a_ii : ONE;
            }

            for (iExt i = ind_P; i < ind_P + n_int; ++i) {
                WI[ja_P[i]] = 0;
                ja_P[i] = fcnodes[ja_P[i]];
                coef_P[i] = -coef_P[i] / denom;
            }
            if (n_int > 0) {
                ir_heapsort(&(ja_P[ind_P]), &(coef_P[ind_P]), n_int);
            }
            ind_P += n_int;

            for (iReg w : list_weak) WI[w] = 0;
        }

        iat_P[nn_P] = ind_P;
    }

    nt_P = ind_P;
    return 0;
}
