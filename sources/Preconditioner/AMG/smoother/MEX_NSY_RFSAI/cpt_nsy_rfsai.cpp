#include "cpt_nsy_rfsai.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <omp.h>
#include <vector>
#include "KapGrad_NSY.h"
#include "gather_fullsys.h"
#include "inl_blas1.h"
#include "DEBUG.h"

#if defined(USE_MKL)
#include "mkl_lapacke.h"
#else
#include "lapacke.h"
#endif

namespace {
struct FSAIThreadWorkspace {
    std::vector<iReg> JWN;
    std::vector<rExt> WR_L;
    std::vector<rExt> WR_U;
    std::vector<iReg> IWN_local;
    std::vector<rExt> full_A;
    std::vector<rExt> rhs_L;
    std::vector<rExt> rhs_U;
    std::vector<rExt> rhs_L_sav;
    std::vector<rExt> rhs_U_sav;
    std::vector<lapack_int> ipvt;

    void init(iReg nn, std::size_t max_m) {
        JWN.assign(static_cast<std::size_t>(nn), 0);
        WR_L.resize(static_cast<std::size_t>(nn));
        WR_U.resize(static_cast<std::size_t>(nn));
        IWN_local.resize(static_cast<std::size_t>(nn));
        full_A.resize(max_m * max_m);
        rhs_L.resize(max_m);
        rhs_U.resize(max_m);
        rhs_L_sav.resize(max_m);
        rhs_U_sav.resize(max_m);
        ipvt.resize(max_m);
    }
};
}

int cpt_nsy_rfsai(const int nstep, const int step_size, const rExt eps,
                  const iReg nn_A, const iExt nt_A, const rExt *diag_A,
                  const iExt *iat_A, const iReg *ja_A, const rExt *coef_A,
                  const rExt *coef_AT, iExt *&iat_FL, iReg *&ja_FL,
                  rExt *&coef_FL, rExt *&coef_FUT,
                  const int num_threads) {
    (void)nt_A;
    Open_DebugLog();

    iReg mmax = static_cast<iReg>(nstep) * static_cast<iReg>(step_size);

    std::size_t max_mrow = static_cast<std::size_t>(mmax) + 1;
    std::vector<std::size_t> row_start_offset(static_cast<std::size_t>(nn_A) + 1, 0);
    for (iReg i = 0; i < nn_A; ++i) {
        std::size_t max_row_cap = static_cast<std::size_t>(iat_A[i + 1] - iat_A[i]) +
                                  static_cast<std::size_t>(mmax) + 1;
        row_start_offset[static_cast<std::size_t>(i) + 1] =
            row_start_offset[static_cast<std::size_t>(i)] + max_row_cap;
        if (max_row_cap > max_mrow) max_mrow = max_row_cap;
    }
    std::size_t total_temp_cap = row_start_offset[static_cast<std::size_t>(nn_A)];

    iReg *row_nnz = static_cast<iReg*>(calloc(static_cast<std::size_t>(nn_A), sizeof(iReg)));
    iReg *ja_FL_temp = static_cast<iReg*>(malloc(total_temp_cap * sizeof(iReg)));
    rExt *coef_FL_temp = static_cast<rExt*>(malloc(total_temp_cap * sizeof(rExt)));
    rExt *coef_FUT_temp = static_cast<rExt*>(malloc(total_temp_cap * sizeof(rExt)));

    if (!row_nnz || !ja_FL_temp || !coef_FL_temp || !coef_FUT_temp) {
        free(row_nnz);
        free(ja_FL_temp);
        free(coef_FL_temp);
        free(coef_FUT_temp);
        return 1;
    }

    std::size_t dense_dim = static_cast<std::size_t>(std::max<iReg>(1, mmax));
    std::vector<FSAIThreadWorkspace> workspaces(static_cast<std::size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        workspaces[static_cast<std::size_t>(t)].init(nn_A, dense_dim);
    }

    int global_ierr = 0;

    #pragma omp parallel for schedule(guided) num_threads(num_threads)
    for (iReg irow = 0; irow < nn_A; ++irow) {
        if (global_ierr != 0) continue;

        int tid = omp_get_thread_num();
        FSAIThreadWorkspace &ws = workspaces[static_cast<std::size_t>(tid)];

        iReg *JWN = ws.JWN.data();
        rExt *WR_L = ws.WR_L.data();
        rExt *WR_U = ws.WR_U.data();
        iReg *IWN = ws.IWN_local.data();
        rExt *full_A = ws.full_A.data();
        rExt *rhs_L = ws.rhs_L.data();
        rExt *rhs_U = ws.rhs_U.data();
        rExt *rhs_L_sav = ws.rhs_L_sav.data();
        rExt *rhs_U_sav = ws.rhs_U_sav.data();
        lapack_int *ipvt = ws.ipvt.data();

        iReg mrow = 0;
        int istep = 0;
        rExt DKap_old = 0.0;
        bool Refine = (nstep >= 1);

        while (Refine) {
            ++istep;
            if (DEBUG) std::fprintf(dbfile, "istep %6d mroww %6" PRIiReg "\n", istep, mrow);

            iReg mrow_old = mrow;
            KapGrad_NSY(istep, irow, mrow, irow, static_cast<iReg>(step_size),
                        iat_A, ja_A, coef_A, coef_AT, rhs_L, rhs_U, IWN, JWN, WR_L, WR_U);

            if (mrow > mrow_old) {
                bool null_L = true;
                bool null_U = true;
                gather_fullsys(irow, mrow, IWN, nn_A, iat_A, ja_A, coef_A, full_A,
                               rhs_L, rhs_U, null_L, null_U);

                if (DEBUG) {
                    std::fprintf(dbfile, "full_A:\n");
                    for (iReg i = 0; i < mrow; ++i) {
                        for (iReg j = 0; j < mrow; ++j) {
                            std::fprintf(dbfile, " %15.6e", full_A[static_cast<std::size_t>(j) * mrow + i]);
                        }
                        std::fprintf(dbfile, "\n");
                    }
                    std::fprintf(dbfile, "JCOLS: ");
                    for (iReg i = 0; i < mrow; ++i) std::fprintf(dbfile, " %15" PRIiReg, IWN[i]);
                    std::fprintf(dbfile, "\n");
                    std::fprintf(dbfile, "RHS_L: ");
                    for (iReg i = 0; i < mrow; ++i) std::fprintf(dbfile, " %15.6e", rhs_L[i]);
                    std::fprintf(dbfile, "\n");
                    std::fprintf(dbfile, "RHS_U: ");
                    for (iReg i = 0; i < mrow; ++i) std::fprintf(dbfile, " %15.6e", rhs_U[i]);
                    std::fprintf(dbfile, "\n");
                }

                const lapack_int lm = static_cast<lapack_int>(mrow);
                if (!null_L || !null_U) {
                    lapack_int info = LAPACKE_dgetrf(LAPACK_COL_MAJOR, lm, lm, full_A, lm, ipvt);
                    if (info != 0) {
                        #pragma omp atomic write
                        global_ierr = 3;
                        break;
                    }
                }

                for (iReg k = 0; k < mrow; ++k) rhs_L_sav[k] = rhs_L[k];
                for (iReg k = 0; k < mrow; ++k) rhs_U_sav[k] = rhs_U[k];

                if (!null_L) {
                    lapack_int info = LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'N', lm, 1, full_A, lm, ipvt, rhs_L, lm);
                    if (info != 0) {
                        #pragma omp atomic write
                        global_ierr = 3;
                        break;
                    }
                }
                if (!null_U) {
                    lapack_int info = LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'T', lm, 1, full_A, lm, ipvt, rhs_U, lm);
                    if (info != 0) {
                        #pragma omp atomic write
                        global_ierr = 3;
                        break;
                    }
                }

                if (DEBUG) {
                    std::fprintf(dbfile, "SOL_L: ");
                    for (iReg i = 0; i < mrow; ++i) std::fprintf(dbfile, " %15.6e", rhs_L[i]);
                    std::fprintf(dbfile, "\n");
                    std::fprintf(dbfile, "SOL_U: ");
                    for (iReg i = 0; i < mrow; ++i) std::fprintf(dbfile, " %15.6e", rhs_U[i]);
                    std::fprintf(dbfile, "\n");
                }

                rExt DKap_L_new = inl_ddot(mrow, rhs_L, 1, rhs_U_sav, 1);
                rExt DKap_U_new = inl_ddot(mrow, rhs_U, 1, rhs_L_sav, 1);
                rExt DKap_new = std::fabs(DKap_L_new + DKap_U_new);

                if (istep == nstep) {
                    Refine = false;
                } else {
                    Refine = (std::fabs(DKap_new - DKap_old) >= eps * DKap_old) && (DKap_new != 0.0);
                    DKap_old = std::fabs(DKap_new);
                }
            } else {
                Refine = false;
            }
        }

        if (global_ierr != 0) continue;

        rExt diag_entry = diag_A[irow];
        rExt scal_fac = diag_entry - 0.5 * (inl_ddot(mrow, rhs_U, 1, rhs_L_sav, 1) +
                                            inl_ddot(mrow, rhs_L, 1, rhs_U_sav, 1));

        if (DEBUG) {
            std::fprintf(dbfile, "mrow: %" PRIiReg "\n", mrow);
            std::fprintf(dbfile, "SCAL FACTOR: %15.6e\n", scal_fac);
        }

        if (std::fabs(scal_fac) < 1.e-15) {
            #pragma omp atomic write
            global_ierr = 3;
            continue;
        }

        std::size_t row_dest = row_start_offset[static_cast<std::size_t>(irow)];
        rExt fac = 1.0 / std::sqrt(std::fabs(scal_fac));

        for (iReg k = 0; k < mrow; ++k) {
            ja_FL_temp[row_dest + static_cast<std::size_t>(k)] = IWN[k];
            coef_FL_temp[row_dest + static_cast<std::size_t>(k)] = fac * rhs_L[k];
        }
        ja_FL_temp[row_dest + static_cast<std::size_t>(mrow)] = irow;
        coef_FL_temp[row_dest + static_cast<std::size_t>(mrow)] = fac;

        rExt fac_U = (scal_fac < 0.0) ? -fac : fac;
        for (iReg k = 0; k < mrow; ++k) {
            coef_FUT_temp[row_dest + static_cast<std::size_t>(k)] = fac_U * rhs_U[k];
        }
        coef_FUT_temp[row_dest + static_cast<std::size_t>(mrow)] = fac_U;

        for (iReg k = 0; k < mrow; ++k) JWN[IWN[k]] = 0;
        row_nnz[irow] = mrow + 1;
    }

    if (global_ierr != 0) {
        free(row_nnz);
        free(ja_FL_temp);
        free(coef_FL_temp);
        free(coef_FUT_temp);
        return global_ierr;
    }

    iat_FL = static_cast<iExt*>(malloc((static_cast<std::size_t>(nn_A) + 1) * sizeof(iExt)));
    if (!iat_FL) {
        free(row_nnz);
        free(ja_FL_temp);
        free(coef_FL_temp);
        free(coef_FUT_temp);
        return 1;
    }

    iat_FL[0] = 0;
    for (iReg i = 0; i < nn_A; ++i) {
        iat_FL[i + 1] = iat_FL[i] + static_cast<iExt>(row_nnz[i]);
    }

    iExt nt_F = iat_FL[nn_A];
    ja_FL = static_cast<iReg*>(malloc(static_cast<std::size_t>(nt_F) * sizeof(iReg)));
    coef_FL = static_cast<rExt*>(malloc(static_cast<std::size_t>(nt_F) * sizeof(rExt)));
    coef_FUT = static_cast<rExt*>(malloc(static_cast<std::size_t>(nt_F) * sizeof(rExt)));

    if (!ja_FL || !coef_FL || !coef_FUT) {
        free(row_nnz);
        free(ja_FL_temp);
        free(coef_FL_temp);
        free(coef_FUT_temp);
        return 1;
    }

    #pragma omp parallel for schedule(guided) num_threads(num_threads)
    for (iReg i = 0; i < nn_A; ++i) {
        std::size_t src_offset = row_start_offset[static_cast<std::size_t>(i)];
        iExt dst_offset = iat_FL[i];
        iReg cnt = row_nnz[i];

        for (iReg k = 0; k < cnt; ++k) {
            ja_FL[dst_offset + k] = ja_FL_temp[src_offset + static_cast<std::size_t>(k)];
            coef_FL[dst_offset + k] = coef_FL_temp[src_offset + static_cast<std::size_t>(k)];
            coef_FUT[dst_offset + k] = coef_FUT_temp[src_offset + static_cast<std::size_t>(k)];
        }
    }

    free(row_nnz);
    free(ja_FL_temp);
    free(coef_FL_temp);
    free(coef_FUT_temp);

    Close_DebugLog();
    return 0;
}
