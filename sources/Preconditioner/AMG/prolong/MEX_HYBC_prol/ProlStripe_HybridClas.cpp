#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include "ProlStripe_HybridClas.h"
#include "heapsort.hpp"
#include "find_bad_FS.h"
#include "find_dist2CC.h"

static const rExt ONE = 1.0;
static const rExt ZERO = 0.0;
static const rExt EPS = std::numeric_limits<rExt>::epsilon();

int ProlStripe_HybridClas(const iReg firstrow, const iReg lastrow,
                          const iReg nn_loc, const iReg nn_A, const iExt nt_A,
                          const iExt ntmax_P, const iExt *const iat_A, const iReg *const ja_A,
                          const rExt *const coef_A, const iReg *const coef_S,
                          const iReg *const fcnodes, iExt &nt_P, iExt *iat_P, iReg *ja_P,
                          rExt *coef_P) {
    (void)nn_loc;
    (void)ntmax_P;

    rExt avg_nnz = 1.2 * static_cast<rExt>(nt_A) / static_cast<rExt>(lastrow - firstrow);
    iReg avg_i = static_cast<iReg>(avg_nnz);
    iReg size_scr = std::max<iReg>(1, avg_i * avg_i);

    std::vector<iReg> WI(static_cast<std::size_t>(nn_A), 0);
    std::vector<iReg> ja_CC(static_cast<std::size_t>(size_scr), 0);
    std::vector<iReg> ja_FS(static_cast<std::size_t>(size_scr), 0);
    std::vector<iReg> pos_kj(static_cast<std::size_t>(size_scr), 0);
    std::vector<rExt> coef_CC(static_cast<std::size_t>(size_scr), 0.0);
    std::vector<rExt> coef_FS(static_cast<std::size_t>(size_scr), 0.0);
    std::vector<rExt> a_kj(static_cast<std::size_t>(size_scr), 0.0);

    std::vector<iReg> ind_bad_FS(static_cast<std::size_t>(size_scr), 0);
    std::vector<iReg> ja_CC_2(static_cast<std::size_t>(size_scr), 0);
    std::vector<rExt> coef_CC_2(static_cast<std::size_t>(size_scr), 0.0);
    std::vector<iReg> deg_CC_2(static_cast<std::size_t>(nn_A), 0);

    iExt ind_P = 0;
    iat_P[0] = ind_P;

    iReg shift = firstrow - 1;
    for (iReg inod = firstrow; inod < lastrow; ++inod) {
        iReg inod_coarse = fcnodes[inod];

        if (inod_coarse >= 0) {
            ja_P[ind_P] = inod_coarse;
            coef_P[ind_P] = ONE;
            ind_P++;
        } else {
            iReg n_FS = 0;
            iReg n_CC = 0;
            rExt a_ii = ZERO;
            rExt denom = ZERO;
            for (iExt j = iat_A[inod]; j < iat_A[inod + 1]; ++j) {
                iReg jcol = ja_A[j];
                if (jcol == inod) {
                    a_ii = coef_A[j];
                    denom += a_ii;
                } else if (coef_S[j] > 0) {
                    iReg jnod = fcnodes[jcol];
                    if (jnod >= 0) {
                        ja_CC[n_CC] = jcol;
                        coef_CC[n_CC] = coef_A[j];
                        WI[jcol] = n_CC + 1;
                        n_CC++;
                    } else {
                        ja_FS[n_FS] = jcol;
                        coef_FS[n_FS] = coef_A[j];
                        n_FS++;
                    }
                } else {
                    denom += coef_A[j];
                }
            }

            iReg n_bad_FS = 0;
            find_bad_FS(n_FS, ja_FS.data(), WI.data(), iat_A, ja_A, n_bad_FS, ind_bad_FS.data());

            while (n_bad_FS > 0) {
                iReg n_CC_2 = 0;
                find_dist2CC(n_bad_FS, ind_bad_FS.data(), ja_FS.data(), iat_A, ja_A,
                             coef_A, coef_S, fcnodes, n_CC_2, ja_CC_2.data(),
                             coef_CC_2.data(), deg_CC_2.data());
                iReg ind_max = 0;
                iReg max_deg = 0;
                for (iReg l = 0; l < n_CC_2; ++l) {
                    iReg lcol = ja_CC_2[l];
                    if (deg_CC_2[lcol] > max_deg) {
                        ind_max = l;
                        max_deg = deg_CC_2[lcol];
                    }
                }
                ja_CC[n_CC] = ja_CC_2[ind_max];
                coef_CC[n_CC] = 0.0;
                WI[ja_CC_2[ind_max]] = n_CC + 1;
                n_CC++;

                for (iReg k = 0; k < n_CC_2; ++k) {
                    deg_CC_2[ja_CC_2[k]] = 0;
                }

                find_bad_FS(n_FS, ja_FS.data(), WI.data(), iat_A, ja_A, n_bad_FS, ind_bad_FS.data());
            }

            iReg n_int = 0;
            for (iReg i = 0; i < n_CC; ++i) {
                iReg jcol = ja_CC[i];
                ja_P[ind_P + n_int] = jcol;
                coef_P[ind_P + n_int] = coef_CC[i];
                WI[jcol] = n_int + 1;
                n_int++;
            }

            for (iReg k = 0; k < n_FS; ++k) {
                iReg knod = ja_FS[k];
                rExt a_ik = coef_FS[k];
                rExt ext_sum = ZERO;
                iReg ind = 0;
                for (iExt l = iat_A[knod]; l < iat_A[knod + 1]; ++l) {
                    iReg lcol = ja_A[l];
                    if (WI[lcol] > 0) {
                        rExt a_kl = std::min(ZERO, coef_A[l]);
                        ext_sum += a_kl;
                        a_kj[ind] = a_kl;
                        pos_kj[ind] = WI[lcol] - 1;
                        ind++;
                    }
                }
                if (std::fabs(ext_sum) > EPS * a_ii) {
                    for (iReg jj = 0; jj < ind; ++jj) {
                        coef_P[ind_P + pos_kj[jj]] += a_ik * a_kj[jj] / ext_sum;
                    }
                } else {
                    denom += a_ik;
                }
            }

            for (iExt i = ind_P; i < ind_P + n_int; ++i) {
                WI[ja_P[i]] = 0;
                ja_P[i] = fcnodes[ja_P[i]];
                coef_P[i] = -coef_P[i] / denom;
            }
            ir_heapsort(&(ja_P[ind_P]), &(coef_P[ind_P]), n_int);
            ind_P += n_int;
        }

        iat_P[inod - shift] = ind_P;
    }

    nt_P = ind_P;
    return 0;
}
