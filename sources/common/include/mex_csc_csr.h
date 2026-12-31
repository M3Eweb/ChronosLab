#pragma once

#include "mex_c_utils.h"
#include <algorithm>
#include <atomic>
#include <memory>
#include <omp.h>
#include <vector>

namespace chronos_mex {

inline bool useThreadOffsets(int np, std::size_t target_dim)
{
    return (np > 1 && static_cast<std::size_t>(np) * target_dim <= 16000000ULL);
}

// Convert MATLAB CSC sparse pattern to sorted-row CSR pattern (O(nrows) memory at high np*nrows).
inline void cscToCsrPattern(const mxArray *M,
                            int np,
                            std::vector<iExt> &iat,
                            std::vector<iReg> &ja,
                            bool skipDiag = false,
                            bool skipZero = false)
{
    const iReg nrows = static_cast<iReg>(mxGetM(M));
    const iReg ncols = static_cast<iReg>(mxGetN(M));
    const mwIndex *jc = mxGetJc(M);
    const mwIndex *ir = mxGetIr(M);
    const double  *pr = mxGetDoubles(M);

    iat.assign(static_cast<std::size_t>(nrows) + 1, 0);
    const mwIndex nnz_total = (ncols > 0) ? jc[ncols] : 0;
    if (nrows == 0 || ncols == 0 || nnz_total == 0) {
        ja.clear();
        return;
    }

    if (np <= 1 || nnz_total < 4096) {
        std::vector<iExt> counts(static_cast<std::size_t>(nrows), 0);
        for (iReg c = 0; c < ncols; ++c) {
            for (mwIndex k = jc[c]; k < jc[c + 1]; ++k) {
                const iReg r = static_cast<iReg>(ir[k]);
                if (skipDiag && r == c) continue;
                if (skipZero && pr[k] == 0.0) continue;
                counts[r]++;
            }
        }
        for (iReg r = 0; r < nrows; ++r) iat[r + 1] = iat[r] + counts[r];
        ja.resize(static_cast<std::size_t>(iat[nrows]));
        std::vector<iExt> pos = iat;
        for (iReg c = 0; c < ncols; ++c) {
            for (mwIndex k = jc[c]; k < jc[c + 1]; ++k) {
                const iReg r = static_cast<iReg>(ir[k]);
                if (skipDiag && r == c) continue;
                if (skipZero && pr[k] == 0.0) continue;
                ja[pos[r]++] = c;
            }
        }
        return;
    }

    if (useThreadOffsets(np, static_cast<std::size_t>(nrows))) {
        std::vector<iReg> thr_cnt(static_cast<std::size_t>(np) * static_cast<std::size_t>(nrows), 0);
        std::vector<iReg> thr_off(static_cast<std::size_t>(np) * static_cast<std::size_t>(nrows), 0);
        std::vector<iExt> row_tot(static_cast<std::size_t>(nrows), 0);

        #pragma omp parallel num_threads(np)
        {
            const int tid = omp_get_thread_num();
            const int nth = omp_get_num_threads();
            const iReg c0 = static_cast<iReg>((static_cast<long long>(tid) * static_cast<long long>(ncols)) / nth);
            const iReg c1 = static_cast<iReg>((static_cast<long long>(tid + 1) * static_cast<long long>(ncols)) / nth);
            iReg *tc = &thr_cnt[static_cast<std::size_t>(tid) * static_cast<std::size_t>(nrows)];

            for (iReg c = c0; c < c1; ++c) {
                for (mwIndex k = jc[c]; k < jc[c + 1]; ++k) {
                    const iReg r = static_cast<iReg>(ir[k]);
                    if (skipDiag && r == c) continue;
                    if (skipZero && pr[k] == 0.0) continue;
                    tc[r]++;
                }
            }
            #pragma omp barrier

            #pragma omp for schedule(static)
            for (iReg r = 0; r < nrows; ++r) {
                iReg sum = 0;
                for (int t = 0; t < nth; ++t) {
                    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(nrows) + static_cast<std::size_t>(r);
                    thr_off[idx] = sum;
                    sum += thr_cnt[idx];
                }
                row_tot[r] = static_cast<iExt>(sum);
            }

            #pragma omp single
            {
                for (iReg r = 0; r < nrows; ++r) iat[r + 1] = iat[r] + row_tot[r];
                ja.resize(static_cast<std::size_t>(iat[nrows]));
            }

            iReg *to = &thr_off[static_cast<std::size_t>(tid) * static_cast<std::size_t>(nrows)];
            for (iReg c = c0; c < c1; ++c) {
                for (mwIndex k = jc[c]; k < jc[c + 1]; ++k) {
                    const iReg r = static_cast<iReg>(ir[k]);
                    if (skipDiag && r == c) continue;
                    if (skipZero && pr[k] == 0.0) continue;
                    ja[iat[r] + static_cast<iExt>(to[r]++)] = c;
                }
            }
        }
        return;
    }

    // High np * nrows path: O(nrows) atomic scatter followed by parallel per-row sort.
    std::unique_ptr<std::atomic<iReg>[]> counts(new std::atomic<iReg>[static_cast<std::size_t>(nrows)]);
    std::unique_ptr<std::atomic<iReg>[]> write_off(new std::atomic<iReg>[static_cast<std::size_t>(nrows)]);

    #pragma omp parallel num_threads(np)
    {
        #pragma omp for schedule(static)
        for (iReg r = 0; r < nrows; ++r) {
            counts[static_cast<std::size_t>(r)].store(0, std::memory_order_relaxed);
            write_off[static_cast<std::size_t>(r)].store(0, std::memory_order_relaxed);
        }

        #pragma omp for schedule(static)
        for (iReg c = 0; c < ncols; ++c) {
            for (mwIndex k = jc[c]; k < jc[c + 1]; ++k) {
                const iReg r = static_cast<iReg>(ir[k]);
                if (skipDiag && r == c) continue;
                if (skipZero && pr[k] == 0.0) continue;
                counts[static_cast<std::size_t>(r)].fetch_add(1, std::memory_order_relaxed);
            }
        }

        #pragma omp single
        {
            for (iReg r = 0; r < nrows; ++r) {
                iat[r + 1] = iat[r] + static_cast<iExt>(counts[static_cast<std::size_t>(r)].load(std::memory_order_relaxed));
            }
            ja.resize(static_cast<std::size_t>(iat[nrows]));
        }

        #pragma omp for schedule(static)
        for (iReg c = 0; c < ncols; ++c) {
            for (mwIndex k = jc[c]; k < jc[c + 1]; ++k) {
                const iReg r = static_cast<iReg>(ir[k]);
                if (skipDiag && r == c) continue;
                if (skipZero && pr[k] == 0.0) continue;
                const iReg off = write_off[static_cast<std::size_t>(r)].fetch_add(1, std::memory_order_relaxed);
                ja[iat[r] + static_cast<iExt>(off)] = c;
            }
        }

        #pragma omp for schedule(static)
        for (iReg r = 0; r < nrows; ++r) {
            std::sort(ja.begin() + static_cast<std::ptrdiff_t>(iat[r]),
                      ja.begin() + static_cast<std::ptrdiff_t>(iat[r + 1]));
        }
    }
}

// Validate matching CSC patterns of (A, S_patt) and transpose both into sorted CSR in one pass.
inline void cscPairToCsr(const mxArray *A,
                         const mxArray *S_patt,
                         int np,
                         std::vector<iExt> &iat,
                         std::vector<iReg> &ja,
                         std::vector<rExt> &coef_A,
                         std::vector<iReg> &coef_S)
{
    if (!mxIsSparse(A) || mxIsComplex(A) || !mxIsDouble(A) ||
        !mxIsSparse(S_patt) || mxIsComplex(S_patt) || !mxIsDouble(S_patt)) {
        mexErrMsgIdAndTxt("ChronosMEX:badSparseInput",
                          "A and S_patt must be sparse real double matrices.");
    }

    const iReg nn = static_cast<iReg>(mxGetM(A));
    if (static_cast<iReg>(mxGetN(A)) != nn ||
        static_cast<iReg>(mxGetM(S_patt)) != nn ||
        static_cast<iReg>(mxGetN(S_patt)) != nn) {
        mexErrMsgIdAndTxt("ChronosMEX:patternMismatch",
                          "A and S_patt must be square matrices of identical size.");
    }

    const mwIndex *jc_A = mxGetJc(A);
    const mwIndex *ir_A = mxGetIr(A);
    const double  *pr_A = mxGetDoubles(A);
    const mwIndex *jc_S = mxGetJc(S_patt);
    const mwIndex *ir_S = mxGetIr(S_patt);
    const double  *pr_S = mxGetDoubles(S_patt);

    const mwIndex nt = (nn > 0) ? jc_A[nn] : 0;
    if (nn > 0 && jc_S[nn] != nt) {
        mexErrMsgIdAndTxt("ChronosMEX:patternMismatch",
                          "S_patt and A must have identical sparsity pattern.");
    }

    iReg mismatch = 0;
    #pragma omp parallel for schedule(static) num_threads(np) reduction(+:mismatch)
    for (iReg c = 0; c < nn; ++c) {
        if (jc_A[c] != jc_S[c] || jc_A[c + 1] != jc_S[c + 1]) {
            mismatch++;
            continue;
        }
        for (mwIndex k = jc_A[c]; k < jc_A[c + 1]; ++k) {
            if (ir_A[k] != ir_S[k]) {
                mismatch++;
                break;
            }
        }
    }
    if (mismatch != 0) {
        mexErrMsgIdAndTxt("ChronosMEX:patternMismatch",
                          "S_patt and A must have identical sparsity pattern.");
    }

    iat.assign(static_cast<std::size_t>(nn) + 1, 0);
    if (nn == 0 || nt == 0) {
        ja.clear();
        coef_A.clear();
        coef_S.clear();
        return;
    }

    if (np <= 1 || nt < 4096) {
        std::vector<iExt> counts(static_cast<std::size_t>(nn), 0);
        for (mwIndex k = 0; k < nt; ++k) counts[ir_A[k]]++;
        for (iReg r = 0; r < nn; ++r) iat[r + 1] = iat[r] + counts[r];
        ja.resize(static_cast<std::size_t>(nt));
        coef_A.resize(static_cast<std::size_t>(nt));
        coef_S.resize(static_cast<std::size_t>(nt));
        std::vector<iExt> pos = iat;
        for (iReg c = 0; c < nn; ++c) {
            for (mwIndex k = jc_A[c]; k < jc_A[c + 1]; ++k) {
                const iExt dst = pos[ir_A[k]]++;
                ja[dst] = c;
                coef_A[dst] = pr_A[k];
                coef_S[dst] = static_cast<iReg>(pr_S[k]);
            }
        }
        return;
    }

    if (useThreadOffsets(np, static_cast<std::size_t>(nn))) {
        std::vector<iReg> thr_cnt(static_cast<std::size_t>(np) * static_cast<std::size_t>(nn), 0);
        std::vector<iReg> thr_off(static_cast<std::size_t>(np) * static_cast<std::size_t>(nn), 0);
        std::vector<iExt> row_tot(static_cast<std::size_t>(nn), 0);

        #pragma omp parallel num_threads(np)
        {
            const int tid = omp_get_thread_num();
            const int nth = omp_get_num_threads();
            const iReg c0 = static_cast<iReg>((static_cast<long long>(tid) * static_cast<long long>(nn)) / nth);
            const iReg c1 = static_cast<iReg>((static_cast<long long>(tid + 1) * static_cast<long long>(nn)) / nth);
            iReg *tc = &thr_cnt[static_cast<std::size_t>(tid) * static_cast<std::size_t>(nn)];

            for (iReg c = c0; c < c1; ++c) {
                for (mwIndex k = jc_A[c]; k < jc_A[c + 1]; ++k) tc[ir_A[k]]++;
            }
            #pragma omp barrier

            #pragma omp for schedule(static)
            for (iReg r = 0; r < nn; ++r) {
                iReg sum = 0;
                for (int t = 0; t < nth; ++t) {
                    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(nn) + static_cast<std::size_t>(r);
                    thr_off[idx] = sum;
                    sum += thr_cnt[idx];
                }
                row_tot[r] = static_cast<iExt>(sum);
            }

            #pragma omp single
            {
                for (iReg r = 0; r < nn; ++r) iat[r + 1] = iat[r] + row_tot[r];
                ja.resize(static_cast<std::size_t>(nt));
                coef_A.resize(static_cast<std::size_t>(nt));
                coef_S.resize(static_cast<std::size_t>(nt));
            }

            iReg *to = &thr_off[static_cast<std::size_t>(tid) * static_cast<std::size_t>(nn)];
            for (iReg c = c0; c < c1; ++c) {
                for (mwIndex k = jc_A[c]; k < jc_A[c + 1]; ++k) {
                    const iReg r = static_cast<iReg>(ir_A[k]);
                    const iExt dst = iat[r] + static_cast<iExt>(to[r]++);
                    ja[dst] = c;
                    coef_A[dst] = pr_A[k];
                    coef_S[dst] = static_cast<iReg>(pr_S[k]);
                }
            }
        }
        return;
    }

    // High np * nn path: O(nn) atomic scatter followed by parallel per-row sort.
    std::unique_ptr<std::atomic<iReg>[]> counts(new std::atomic<iReg>[static_cast<std::size_t>(nn)]);
    std::unique_ptr<std::atomic<iReg>[]> write_off(new std::atomic<iReg>[static_cast<std::size_t>(nn)]);

    #pragma omp parallel num_threads(np)
    {
        #pragma omp for schedule(static)
        for (iReg r = 0; r < nn; ++r) {
            counts[static_cast<std::size_t>(r)].store(0, std::memory_order_relaxed);
            write_off[static_cast<std::size_t>(r)].store(0, std::memory_order_relaxed);
        }

        #pragma omp for schedule(static)
        for (iReg c = 0; c < nn; ++c) {
            for (mwIndex k = jc_A[c]; k < jc_A[c + 1]; ++k) {
                counts[ir_A[k]].fetch_add(1, std::memory_order_relaxed);
            }
        }

        #pragma omp single
        {
            for (iReg r = 0; r < nn; ++r) {
                iat[r + 1] = iat[r] + static_cast<iExt>(counts[static_cast<std::size_t>(r)].load(std::memory_order_relaxed));
            }
            ja.resize(static_cast<std::size_t>(nt));
            coef_A.resize(static_cast<std::size_t>(nt));
            coef_S.resize(static_cast<std::size_t>(nt));
        }

        #pragma omp for schedule(static)
        for (iReg c = 0; c < nn; ++c) {
            for (mwIndex k = jc_A[c]; k < jc_A[c + 1]; ++k) {
                const iReg r = static_cast<iReg>(ir_A[k]);
                const iReg off = write_off[static_cast<std::size_t>(r)].fetch_add(1, std::memory_order_relaxed);
                const iExt dst = iat[r] + static_cast<iExt>(off);
                ja[dst] = c;
                coef_A[dst] = pr_A[k];
                coef_S[dst] = static_cast<iReg>(pr_S[k]);
            }
        }

        std::vector<iReg> perm;
        std::vector<iReg> jtmp;
        std::vector<rExt> atmp;
        std::vector<iReg> stmp;

        #pragma omp for schedule(static)
        for (iReg r = 0; r < nn; ++r) {
            const iExt s = iat[r];
            const iExt e = iat[r + 1];
            const iReg len = static_cast<iReg>(e - s);
            if (len <= 1) continue;
            perm.resize(static_cast<std::size_t>(len));
            for (iReg i = 0; i < len; ++i) perm[i] = i;
            std::sort(perm.begin(), perm.end(), [&ja, s](iReg a, iReg b) {
                return ja[s + a] < ja[s + b];
            });
            jtmp.resize(static_cast<std::size_t>(len));
            atmp.resize(static_cast<std::size_t>(len));
            stmp.resize(static_cast<std::size_t>(len));
            for (iReg i = 0; i < len; ++i) {
                const iExt src = s + perm[i];
                jtmp[i] = ja[src];
                atmp[i] = coef_A[src];
                stmp[i] = coef_S[src];
            }
            for (iReg i = 0; i < len; ++i) {
                ja[s + i] = jtmp[i];
                coef_A[s + i] = atmp[i];
                coef_S[s + i] = stmp[i];
            }
        }
    }
}

// Convert CSR matrix into a MATLAB CSC sparse matrix (drops exact zeros).
inline mxArray *csrToMxSparse(iReg nrows,
                              iReg ncols,
                              const iExt *iat,
                              const iReg *ja,
                              const rExt *coef,
                              int np)
{
    if (nrows <= 0 || ncols <= 0 || !iat || iat[nrows] <= 0) {
        mxArray *res = mxCreateSparse(static_cast<mwSize>(std::max<iReg>(0, nrows)),
                                      static_cast<mwSize>(std::max<iReg>(0, ncols)),
                                      1, mxREAL);
        mwIndex *jc = mxGetJc(res);
        for (iReg c = 0; c <= ncols; ++c) jc[c] = 0;
        return res;
    }

    const iExt nt_in = iat[nrows];
    if (np <= 1 || nt_in < 4096) {
        std::vector<iExt> col_cnt(static_cast<std::size_t>(ncols), 0);
        for (iReg r = 0; r < nrows; ++r) {
            for (iExt k = iat[r]; k < iat[r + 1]; ++k) {
                if (coef[k] != 0.0) col_cnt[ja[k]]++;
            }
        }
        iExt nt_nz = 0;
        for (iReg c = 0; c < ncols; ++c) nt_nz += col_cnt[c];
        mxArray *res = mxCreateSparse(static_cast<mwSize>(nrows), static_cast<mwSize>(ncols),
                                      static_cast<mwSize>(std::max<iExt>(1, nt_nz)), mxREAL);
        mwIndex *jc = mxGetJc(res);
        mwIndex *ir = mxGetIr(res);
        double  *pr = mxGetDoubles(res);
        jc[0] = 0;
        for (iReg c = 0; c < ncols; ++c) jc[c + 1] = jc[c] + static_cast<mwIndex>(col_cnt[c]);
        if (nt_nz > 0) {
            std::vector<iExt> pos(static_cast<std::size_t>(ncols));
            for (iReg c = 0; c < ncols; ++c) pos[c] = static_cast<iExt>(jc[c]);
            for (iReg r = 0; r < nrows; ++r) {
                for (iExt k = iat[r]; k < iat[r + 1]; ++k) {
                    const rExt v = coef[k];
                    if (v == 0.0) continue;
                    const iExt dst = pos[ja[k]]++;
                    ir[dst] = static_cast<mwIndex>(r);
                    pr[dst] = v;
                }
            }
        }
        return res;
    }

    if (useThreadOffsets(np, static_cast<std::size_t>(ncols))) {
        std::vector<iReg> thr_cnt(static_cast<std::size_t>(np) * static_cast<std::size_t>(ncols), 0);
        std::vector<iReg> thr_off(static_cast<std::size_t>(np) * static_cast<std::size_t>(ncols), 0);
        std::vector<iExt> col_tot(static_cast<std::size_t>(ncols), 0);
        iExt nt_nz = 0;
        mxArray *res = nullptr;

        #pragma omp parallel num_threads(np)
        {
            const int tid = omp_get_thread_num();
            const int nth = omp_get_num_threads();
            const iReg r0 = static_cast<iReg>((static_cast<long long>(tid) * static_cast<long long>(nrows)) / nth);
            const iReg r1 = static_cast<iReg>((static_cast<long long>(tid + 1) * static_cast<long long>(nrows)) / nth);
            iReg *tc = &thr_cnt[static_cast<std::size_t>(tid) * static_cast<std::size_t>(ncols)];

            for (iReg r = r0; r < r1; ++r) {
                for (iExt k = iat[r]; k < iat[r + 1]; ++k) {
                    if (coef[k] != 0.0) tc[ja[k]]++;
                }
            }
            #pragma omp barrier

            #pragma omp for schedule(static)
            for (iReg c = 0; c < ncols; ++c) {
                iReg sum = 0;
                for (int t = 0; t < nth; ++t) {
                    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(ncols) + static_cast<std::size_t>(c);
                    thr_off[idx] = sum;
                    sum += thr_cnt[idx];
                }
                col_tot[c] = static_cast<iExt>(sum);
            }

            #pragma omp single
            {
                for (iReg c = 0; c < ncols; ++c) nt_nz += col_tot[c];
                res = mxCreateSparse(static_cast<mwSize>(nrows), static_cast<mwSize>(ncols),
                                     static_cast<mwSize>(std::max<iExt>(1, nt_nz)), mxREAL);
                mwIndex *jc = mxGetJc(res);
                jc[0] = 0;
                for (iReg c = 0; c < ncols; ++c) jc[c + 1] = jc[c] + static_cast<mwIndex>(col_tot[c]);
            }

            if (nt_nz > 0) {
                mwIndex *jc = mxGetJc(res);
                mwIndex *ir = mxGetIr(res);
                double  *pr = mxGetDoubles(res);
                iReg *to = &thr_off[static_cast<std::size_t>(tid) * static_cast<std::size_t>(ncols)];
                for (iReg r = r0; r < r1; ++r) {
                    for (iExt k = iat[r]; k < iat[r + 1]; ++k) {
                        const rExt v = coef[k];
                        if (v == 0.0) continue;
                        const iReg c = ja[k];
                        const iExt dst = static_cast<iExt>(jc[c]) + static_cast<iExt>(to[c]++);
                        ir[dst] = static_cast<mwIndex>(r);
                        pr[dst] = v;
                    }
                }
            }
        }
        return res;
    }

    // High np * ncols path: O(ncols) atomic scatter followed by parallel per-column sort.
    std::unique_ptr<std::atomic<iReg>[]> counts(new std::atomic<iReg>[static_cast<std::size_t>(ncols)]);
    std::unique_ptr<std::atomic<iReg>[]> write_off(new std::atomic<iReg>[static_cast<std::size_t>(ncols)]);
    iExt nt_nz = 0;
    mxArray *res = nullptr;

    #pragma omp parallel num_threads(np)
    {
        #pragma omp for schedule(static)
        for (iReg c = 0; c < ncols; ++c) {
            counts[static_cast<std::size_t>(c)].store(0, std::memory_order_relaxed);
            write_off[static_cast<std::size_t>(c)].store(0, std::memory_order_relaxed);
        }

        #pragma omp for schedule(static)
        for (iReg r = 0; r < nrows; ++r) {
            for (iExt k = iat[r]; k < iat[r + 1]; ++k) {
                if (coef[k] != 0.0) {
                    counts[static_cast<std::size_t>(ja[k])].fetch_add(1, std::memory_order_relaxed);
                }
            }
        }

        #pragma omp single
        {
            for (iReg c = 0; c < ncols; ++c) {
                nt_nz += static_cast<iExt>(counts[static_cast<std::size_t>(c)].load(std::memory_order_relaxed));
            }
            res = mxCreateSparse(static_cast<mwSize>(nrows), static_cast<mwSize>(ncols),
                                 static_cast<mwSize>(std::max<iExt>(1, nt_nz)), mxREAL);
            mwIndex *jc = mxGetJc(res);
            jc[0] = 0;
            for (iReg c = 0; c < ncols; ++c) {
                jc[c + 1] = jc[c] + static_cast<mwIndex>(counts[static_cast<std::size_t>(c)].load(std::memory_order_relaxed));
            }
        }

        if (nt_nz > 0) {
            mwIndex *jc = mxGetJc(res);
            mwIndex *ir = mxGetIr(res);
            double  *pr = mxGetDoubles(res);

            #pragma omp for schedule(static)
            for (iReg r = 0; r < nrows; ++r) {
                for (iExt k = iat[r]; k < iat[r + 1]; ++k) {
                    const rExt v = coef[k];
                    if (v == 0.0) continue;
                    const iReg c = ja[k];
                    const iReg off = write_off[static_cast<std::size_t>(c)].fetch_add(1, std::memory_order_relaxed);
                    const iExt dst = static_cast<iExt>(jc[c]) + static_cast<iExt>(off);
                    ir[dst] = static_cast<mwIndex>(r);
                    pr[dst] = v;
                }
            }

            std::vector<iReg> perm;
            std::vector<mwIndex> itmp;
            std::vector<double> vtmp;

            #pragma omp for schedule(static)
            for (iReg c = 0; c < ncols; ++c) {
                const mwIndex s = jc[c];
                const mwIndex e = jc[c + 1];
                const iReg len = static_cast<iReg>(e - s);
                if (len <= 1) continue;
                perm.resize(static_cast<std::size_t>(len));
                for (iReg i = 0; i < len; ++i) perm[i] = i;
                std::sort(perm.begin(), perm.end(), [ir, s](iReg a, iReg b) {
                    return ir[s + a] < ir[s + b];
                });
                itmp.resize(static_cast<std::size_t>(len));
                vtmp.resize(static_cast<std::size_t>(len));
                for (iReg i = 0; i < len; ++i) {
                    const mwIndex src = s + static_cast<mwIndex>(perm[i]);
                    itmp[i] = ir[src];
                    vtmp[i] = pr[src];
                }
                for (iReg i = 0; i < len; ++i) {
                    ir[s + static_cast<mwIndex>(i)] = itmp[i];
                    pr[s + static_cast<mwIndex>(i)] = vtmp[i];
                }
            }
        }
    }
    return res;
}

} // namespace chronos_mex
