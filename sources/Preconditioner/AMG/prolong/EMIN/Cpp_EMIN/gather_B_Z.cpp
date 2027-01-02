#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>
#include "emin_blas.h"
#include "gather_B_Z.h"
#include "gather_f.h"

int gather_B_Z(const int np, const iReg nn, const iReg nn_C, const iReg ntv,
               const iReg *fcnode, const iExt *iat_patt, const iReg *ja_patt,
               const iExt *iat_Tpatt, const iReg *ja_Tpatt,
               const iExt *iat_A, const iReg *ja_A, const rExt *coef_A,
               const rExt *const *TV, iExt *&pt_Z, iReg *&pt_col_Z, rExt *&mat_Z,
               rExt *&vec_f, rExt *coef_P0) {
    int ierr = 0;

    std::vector<iExt> THpart_vec(static_cast<std::size_t>(np) + 1);
    std::vector<iReg> THcol_vec(static_cast<std::size_t>(np) + 1);
    iExt *pt_THpart = THpart_vec.data();
    iReg *pt_THcol  = THcol_vec.data();

    iReg nrmax_blk = 0;
    #pragma omp parallel num_threads(np)
    {
        int mythid = omp_get_thread_num();
        iReg bsize = nn / np;
        iReg resto = nn % np;
        iReg firstcol, ncolth;
        if (mythid <= resto) {
            ncolth = bsize + 1;
            firstcol = mythid * ncolth;
            if (mythid == resto) ncolth--;
        } else {
            ncolth = bsize;
            firstcol = mythid * bsize + resto;
        }
        iReg lastcol = firstcol + ncolth;
        iExt nt = 0;
        iReg nc = 0;
        iReg local_max = 0;
        iExt iend = iat_patt[firstcol];
        for (iReg i = firstcol; i < lastcol; ++i) {
            iExt istart = iend;
            iend = iat_patt[i + 1];
            iReg len = static_cast<iReg>(iend - istart);
            iReg lenc = len - ntv;
            if (lenc > 0) {
                nc += lenc;
                nt += static_cast<iExt>(len) * static_cast<iExt>(lenc);
            }
            local_max = std::max(local_max, len);
        }
        #pragma omp critical
        {
            nrmax_blk = std::max(nrmax_blk, local_max);
        }
        pt_THpart[mythid + 1] = nt;
        pt_THcol[mythid + 1] = nc;
    }

    pt_THpart[0] = 0;
    for (int ip = 0; ip < np; ++ip) pt_THpart[ip + 1] += pt_THpart[ip];
    pt_THcol[0] = 0;
    for (int ip = 0; ip < np; ++ip) pt_THcol[ip + 1] += pt_THcol[ip];

    iExt nrows_Z = iat_patt[nn];
    iReg ncols_Z = pt_THcol[np];
    iExt nterm_Z = pt_THpart[np];
    pt_Z     = static_cast<iExt*>(std::malloc((static_cast<std::size_t>(nn) + 1) * sizeof(iExt)));
    pt_col_Z = static_cast<iReg*>(std::malloc((static_cast<std::size_t>(nn) + 1) * sizeof(iReg)));
    mat_Z    = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(nterm_Z) * sizeof(rExt)));
    vec_f    = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(nrows_Z) * sizeof(rExt)));
    if (!mat_Z || !pt_Z || !pt_col_Z || !vec_f) return 3;

    iReg *c2glo = static_cast<iReg*>(std::malloc(static_cast<std::size_t>(nn_C) * sizeof(iReg)));
    rExt *vec_g = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(nrows_Z) * sizeof(rExt)));
    if (!c2glo || !vec_g) return 1;

    #pragma omp parallel num_threads(np)
    {
        int mythid = omp_get_thread_num();
        iReg bsize = nn / np;
        iReg resto = nn % np;
        iReg firstcol, ncolth;
        if (mythid <= resto) {
            ncolth = bsize + 1;
            firstcol = mythid * ncolth;
            if (mythid == resto) ncolth--;
        } else {
            ncolth = bsize;
            firstcol = mythid * bsize + resto;
        }
        iReg lastcol = firstcol + ncolth;

        iExt pos_g = iat_patt[firstcol];
        iExt ind_Z = pt_THpart[mythid];
        iReg ind_col_Z = pt_THcol[mythid];
        rExt *g_scr = &(vec_g[pos_g]);

        lapack_int ierr_lapack;
        lapack_int l_nn = static_cast<lapack_int>(std::max(ntv, nrmax_blk));
        lapack_int l_mm = static_cast<lapack_int>(ntv);
        lapack_int l_kk = static_cast<lapack_int>(ntv);
        rExt query_work_1 = 0.0, query_work_2 = 0.0;
        rExt *BB_scr = nullptr, *tau = nullptr, *work = nullptr;

        lapack_int lwork = -1;
        dgeqrf(&l_nn, &l_mm, BB_scr, &l_nn, tau, &query_work_1, &lwork, &ierr_lapack);
        if (ierr_lapack != 0) {
            #pragma omp atomic write
            ierr = 4;
        }
        dorgqr(&l_nn, &l_nn, &l_kk, BB_scr, &l_nn, tau, &query_work_2, &lwork, &ierr_lapack);
        if (ierr_lapack != 0) {
            #pragma omp atomic write
            ierr = 4;
        }
        #pragma omp barrier
        if (ierr > 0) goto exit_pragma;
        lwork = static_cast<lapack_int>(std::max(query_work_1, query_work_2));

        BB_scr = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(nrmax_blk) * static_cast<std::size_t>(nrmax_blk) * sizeof(rExt)));
        tau    = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(ntv) * sizeof(rExt)));
        work   = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(lwork) * sizeof(rExt)));
        if (!BB_scr || !tau || !work) {
            #pragma omp atomic write
            ierr = 2;
        }
        if (ierr > 0) goto exit_pragma;

        #pragma omp for
        for (iReg i = 0; i < nn; ++i) {
            iReg k = fcnode[i];
            if (k >= 0) c2glo[k] = i;
        }

        {
            std::size_t ind_g = 0;
            iExt iend_patt = iat_patt[firstcol];
            for (iReg icol = firstcol; icol < lastcol; ++icol) {
                pt_Z[icol] = ind_Z;
                pt_col_Z[icol] = ind_col_Z;
                if (fcnode[icol] < 0) {
                    iExt istart_patt = iend_patt;
                    iend_patt = iat_patt[icol + 1];
                    iReg nr_BB_loc = static_cast<iReg>(iend_patt - istart_patt);
                    if (nr_BB_loc > 0) {
                        std::size_t k = 0;
                        for (iExt i = istart_patt; i < iend_patt; ++i) {
                            iReg i_F = c2glo[ja_patt[i]];
                            std::size_t kk = k;
                            for (iReg j = 0; j < ntv; ++j) {
                                BB_scr[kk] = TV[i_F][j];
                                kk += static_cast<std::size_t>(nr_BB_loc);
                            }
                            ++k;
                        }
                        for (iReg j = 0; j < ntv; ++j) g_scr[ind_g + static_cast<std::size_t>(j)] = TV[icol][j];

                        const char *chn = "N", *cht = "T", *chu = "U";
                        const rExt one = 1.0, mone = -1.0;
                        const lapack_int oneint = 1;
                        const lapack_int b_m = static_cast<lapack_int>(nr_BB_loc);
                        const lapack_int b_n = static_cast<lapack_int>(ntv);

                        dgemv(cht, &b_m, &b_n, &mone, BB_scr, &b_m, &(coef_P0[istart_patt]),
                              &oneint, &one, &(g_scr[ind_g]), &oneint);

                        l_nn = static_cast<lapack_int>(nr_BB_loc);
                        lapack_int l_ll = l_nn;
                        lapack_int i_lpk_1, i_lpk_2, i_lpk_3;
                        dgeqrf(&l_nn, &l_mm, BB_scr, &l_ll, tau, work, &lwork, &i_lpk_1);
                        dtrtrs(chu, cht, chn, &l_mm, &oneint, BB_scr, &l_ll, &(g_scr[ind_g]), &l_mm, &i_lpk_2);
                        dorgqr(&l_nn, &l_nn, &l_kk, BB_scr, &l_ll, tau, work, &lwork, &i_lpk_3);
                        if (i_lpk_1 || i_lpk_2 || i_lpk_3) {
                            #pragma omp atomic write
                            ierr = 4;
                            goto exit_loop_icol;
                        }

                        dgemv(chn, &b_m, &b_n, &one, BB_scr, &b_m, &(g_scr[ind_g]),
                              &oneint, &one, &(coef_P0[istart_patt]), &oneint);

                        std::size_t nt_blk_Z = static_cast<std::size_t>(nr_BB_loc) * static_cast<std::size_t>(nr_BB_loc - ntv);
                        std::memcpy(&(mat_Z[ind_Z]),
                                    &(BB_scr[static_cast<std::size_t>(nr_BB_loc) * static_cast<std::size_t>(ntv)]),
                                    nt_blk_Z * sizeof(rExt));
                        ind_Z += static_cast<iExt>(nt_blk_Z);
                        ind_col_Z += nr_BB_loc - ntv;
                        ind_g += static_cast<std::size_t>(ntv);
                    }
                }
            }
        }
    exit_loop_icol:
        std::free(BB_scr);
        std::free(tau);
        std::free(work);
    exit_pragma:
        ;
    }

    #pragma omp parallel for num_threads(np)
    for (iReg icol = 0; icol < nn_C; ++icol) {
        iExt istart = iat_Tpatt[icol];
        iExt iend = iat_Tpatt[icol + 1];
        iReg irow = c2glo[icol];
        iExt istart_A = iat_A[irow];
        iExt iend_A = iat_A[irow + 1];
        gather_f(static_cast<iReg>(iend - istart), &(ja_Tpatt[istart]),
                 static_cast<iReg>(iend_A - istart_A), &(ja_A[istart_A]),
                 &(coef_A[istart_A]), &(vec_f[istart]));
    }

    pt_Z[nn] = nterm_Z;
    pt_col_Z[nn] = ncols_Z;

    std::free(c2glo);
    std::free(vec_g);
    return ierr;
}
