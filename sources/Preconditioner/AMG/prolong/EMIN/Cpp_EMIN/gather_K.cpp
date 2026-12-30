#include <algorithm>
#include <cstdlib>
#include <omp.h>

#include "gather_K.h"
#include "get_diagpos.h"
#include "gather_col.h"

int gather_K(const int np, const iReg nn, const iReg nn_C,
             const iExt *iat_A, const iReg *ja_A, const rExt *coef_A,
             const iExt *iat_Pcol, const iReg *ja_Pcol, iReg &max_nrows_blk,
             iExt &max_nterm_blk, iExt &nn_K, iExt *&iat_K, iReg *&ja_K,
             rExt *&coef_K) {
    int ierr = 0;
    iExt avg_nnzr_A = iat_A[nn] / static_cast<iExt>(nn) + 1;

    iExt *indrow_scr = static_cast<iExt*>(std::malloc((static_cast<std::size_t>(np) + 1) * sizeof(iExt)));
    iExt *pt_scr     = static_cast<iExt*>(std::malloc((static_cast<std::size_t>(np) + 1) * sizeof(iExt)));
    if (!indrow_scr || !pt_scr) {
        std::free(indrow_scr);
        std::free(pt_scr);
        return 1;
    }

    iExt nt_K = 0;
    max_nrows_blk = 0;
    max_nterm_blk = 0;

    #pragma omp parallel num_threads(np)
    {
        iReg local_max_nrows = 0;
        iExt local_max_nterm = 0;

        int mythid = omp_get_thread_num();
        iReg bsize = nn_C / np;
        iReg resto = nn_C % np;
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

        iExt iend = iat_Pcol[firstcol];
        iReg max_nnzr = 0;
        for (iReg icol = firstcol; icol < lastcol; ++icol) {
            iExt istart = iend;
            iend = iat_Pcol[icol + 1];
            max_nnzr = std::max(max_nnzr, static_cast<iReg>(iend - istart));
        }

        iExt nrows_scr = iat_Pcol[lastcol] - iat_Pcol[firstcol];
        iExt scr_size = avg_nnzr_A * nrows_scr + static_cast<iExt>(max_nnzr) * static_cast<iExt>(max_nnzr);
        if (scr_size < 1) scr_size = 1;
        iExt *iat_scr  = static_cast<iExt*>(std::malloc((static_cast<std::size_t>(nrows_scr) + 1) * sizeof(iExt)));
        iExt *ja_scr   = static_cast<iExt*>(std::malloc(static_cast<std::size_t>(scr_size) * sizeof(iExt)));
        rExt *coef_scr = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(scr_size) * sizeof(rExt)));
        if (!iat_scr || !ja_scr || !coef_scr) {
            #pragma omp atomic write
            ierr = 2;
        }
        #pragma omp barrier
        if (ierr > 0) goto exit_pragma;

        {
            iExt k_scr = 0;
            iExt ind_scr = 0;
            iExt nrows_prev = iat_Pcol[firstcol];
            iat_scr[0] = 0;
            iend = iat_Pcol[firstcol];
            for (iReg icol = firstcol; icol < lastcol; ++icol) {
                iExt istart = iend;
                iend = iat_Pcol[icol + 1];
                iReg n_entries = static_cast<iReg>(iend - istart);
                if (ind_scr + static_cast<iExt>(n_entries) * static_cast<iExt>(n_entries) >= scr_size) {
                    double exp_fact = 1.2 * static_cast<double>(lastcol - firstcol) /
                                      static_cast<double>(std::max<iReg>(1, icol));
                    iExt new_scr_size = std::max(ind_scr + static_cast<iExt>(n_entries) * static_cast<iExt>(n_entries) + 1,
                                                 static_cast<iExt>(exp_fact * static_cast<double>(scr_size)));
                    ja_scr   = static_cast<iExt*>(std::realloc(ja_scr,   static_cast<std::size_t>(new_scr_size) * sizeof(iExt)));
                    coef_scr = static_cast<rExt*>(std::realloc(coef_scr, static_cast<std::size_t>(new_scr_size) * sizeof(rExt)));
                    if (!ja_scr || !coef_scr) {
                        #pragma omp atomic write
                        ierr = 2;
                        goto exit_loop_icol;
                    }
                    scr_size = new_scr_size;
                }
                iExt offset = k_scr + nrows_prev;
                iExt ind_scr_old = ind_scr;
                for (iReg j = 0; j < n_entries; ++j) {
                    iReg irow = ja_Pcol[istart];
                    iExt ind_diag = get_diagpos(irow, iat_A, ja_A);
                    iReg len_A = static_cast<iReg>(iat_A[irow + 1] - ind_diag);
                    iReg n_added = 0;
                    gather_col(n_entries - j, offset + j, &(ja_Pcol[istart]), len_A, &(ja_A[ind_diag]),
                               &(coef_A[ind_diag]), n_added, &(ja_scr[ind_scr]), &(coef_scr[ind_scr]));
                    ind_scr += n_added;
                    ++k_scr;
                    iat_scr[k_scr] = ind_scr;
                    ++istart;
                }
                if (max_nnzr > local_max_nrows) local_max_nrows = max_nnzr;
                if (ind_scr - ind_scr_old > local_max_nterm) local_max_nterm = ind_scr - ind_scr_old;
            }
        exit_loop_icol:
            #pragma omp critical
            {
                if (local_max_nrows > max_nrows_blk) max_nrows_blk = local_max_nrows;
                if (local_max_nterm > max_nterm_blk) max_nterm_blk = local_max_nterm;
            }
            indrow_scr[mythid + 1] = k_scr;
            pt_scr[mythid + 1] = ind_scr;
            #pragma omp barrier
            if (ierr > 0) goto exit_pragma;

            #pragma omp single
            {
                indrow_scr[0] = 0;
                pt_scr[0] = 0;
                for (int ip = 0; ip < np; ++ip) {
                    indrow_scr[ip + 1] += indrow_scr[ip];
                    pt_scr[ip + 1] += pt_scr[ip];
                }
                nn_K = indrow_scr[np];
                nt_K = pt_scr[np];
                iat_K  = static_cast<iExt*>(std::malloc((static_cast<std::size_t>(nn_K) + 1) * sizeof(iExt)));
                ja_K   = static_cast<iReg*>(std::malloc(static_cast<std::size_t>(nt_K) * sizeof(iReg)));
                coef_K = static_cast<rExt*>(std::malloc(static_cast<std::size_t>(nt_K) * sizeof(rExt)));
                if (!iat_K || !ja_K || !coef_K) ierr = 3;
            }
            if (ierr > 0) goto exit_pragma;

            iExt row_offset = indrow_scr[mythid];
            iExt nterm_offset = pt_scr[mythid];
            for (iExt k = 0; k < k_scr; ++k) iat_K[row_offset + k] = iat_scr[k] + nterm_offset;
            if (mythid == np - 1) iat_K[nn_K] = nt_K;
            for (iExt k = 0; k < ind_scr; ++k) {
                ja_K[nterm_offset + k] = static_cast<iReg>(ja_scr[k]);
                coef_K[nterm_offset + k] = coef_scr[k];
            }
        }
    exit_pragma:
        std::free(iat_scr);
        std::free(ja_scr);
        std::free(coef_scr);
    }

    std::free(indrow_scr);
    std::free(pt_scr);
    return ierr;
}
