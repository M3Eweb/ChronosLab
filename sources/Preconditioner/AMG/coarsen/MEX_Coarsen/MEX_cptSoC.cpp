#include "mex_csc_csr.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <omp.h>
#include <vector>

namespace {

inline uint64_t nonnegDoubleToBits(double v)
{
    if (v <= 0.0) return 0ULL;
    uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

inline uint64_t doubleToBits(double v)
{
    uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

inline double bitsToDouble(uint64_t b)
{
    double v = 0.0;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

inline void atomicMinDouble(std::atomic<uint64_t> &target, double val)
{
    uint64_t old_bits = target.load(std::memory_order_relaxed);
    while (val < bitsToDouble(old_bits)) {
        const uint64_t new_bits = doubleToBits(val);
        if (target.compare_exchange_weak(old_bits, new_bits,
                                         std::memory_order_relaxed,
                                         std::memory_order_relaxed)) {
            break;
        }
    }
}

// Parallel IEEE-754 radix selection for k-th largest nonnegative double (1-based).
double parallelSelectKthLargest(const std::vector<double> &vals,
                                iExt k_largest,
                                bool skipZeros,
                                int np)
{
    const iExt N = static_cast<iExt>(vals.size());
    const int shifts[6] = {52, 41, 30, 19, 8, 0};
    const int widths[6] = {11, 11, 11, 11, 11, 8};

    uint64_t prefix = 0ULL;
    uint64_t prefix_mask = 0ULL;
    iExt rem = k_largest;

    std::vector<std::vector<iExt>> thr_hist(static_cast<std::size_t>(np));
    std::vector<iExt> hist;

    for (int pass = 0; pass < 6; ++pass) {
        const int shift = shifts[pass];
        const int nbins = 1 << widths[pass];
        const uint64_t mask = static_cast<uint64_t>(nbins - 1);

        for (int t = 0; t < np; ++t) {
            thr_hist[static_cast<std::size_t>(t)].assign(static_cast<std::size_t>(nbins), 0);
        }

        #pragma omp parallel num_threads(np)
        {
            const int tid = omp_get_thread_num();
            iExt *lh = thr_hist[static_cast<std::size_t>(tid)].data();
            #pragma omp for schedule(static)
            for (iExt p = 0; p < N; ++p) {
                const double v = vals[static_cast<std::size_t>(p)];
                if (skipZeros && v <= 0.0) continue;
                const uint64_t b = nonnegDoubleToBits(v);
                if ((b & prefix_mask) == prefix) {
                    lh[(b >> shift) & mask]++;
                }
            }
        }

        hist.assign(static_cast<std::size_t>(nbins), 0);
        for (int t = 0; t < np; ++t) {
            const iExt *lh = thr_hist[static_cast<std::size_t>(t)].data();
            for (int bin = 0; bin < nbins; ++bin) {
                hist[static_cast<std::size_t>(bin)] += lh[bin];
            }
        }

        int target_bin = 0;
        iExt bucket_cnt = 0;
        for (int bin = nbins - 1; bin >= 0; --bin) {
            const iExt c = hist[static_cast<std::size_t>(bin)];
            if (rem <= c) {
                target_bin = bin;
                bucket_cnt = c;
                break;
            }
            rem -= c;
        }

        prefix |= (static_cast<uint64_t>(target_bin) << shift);
        prefix_mask |= (mask << shift);

        if (bucket_cnt <= 131072) {
            std::vector<std::vector<double>> thr_cand(static_cast<std::size_t>(np));
            #pragma omp parallel num_threads(np)
            {
                const int tid = omp_get_thread_num();
                std::vector<double> &loc = thr_cand[static_cast<std::size_t>(tid)];
                #pragma omp for schedule(static)
                for (iExt p = 0; p < N; ++p) {
                    const double v = vals[static_cast<std::size_t>(p)];
                    if (skipZeros && v <= 0.0) continue;
                    const uint64_t b = nonnegDoubleToBits(v);
                    if ((b & prefix_mask) == prefix) {
                        loc.push_back(v);
                    }
                }
            }
            std::vector<double> cand;
            cand.reserve(static_cast<std::size_t>(bucket_cnt));
            for (int t = 0; t < np; ++t) {
                cand.insert(cand.end(),
                            thr_cand[static_cast<std::size_t>(t)].begin(),
                            thr_cand[static_cast<std::size_t>(t)].end());
            }
            std::nth_element(cand.begin(),
                             cand.begin() + static_cast<std::ptrdiff_t>(rem - 1),
                             cand.end(),
                             std::greater<double>());
            return cand[static_cast<std::size_t>(rem - 1)];
        }
    }

    return bitsToDouble(prefix);
}

mxArray *makeEmptySparse(iReg nrows, iReg ncols)
{
    mxArray *res = mxCreateSparse(static_cast<mwSize>(nrows),
                                  static_cast<mwSize>(ncols),
                                  1, mxREAL);
    mwIndex *jc = mxGetJc(res);
    for (iReg c = 0; c <= ncols; ++c) {
        jc[c] = 0;
    }
    return res;
}

// Fused symmetric CSC assembly of S and optional S_patt from strictly-lower entries.
void assembleSymPairFromLower(iReg nn,
                              const std::vector<iExt> &low_ptr,
                              const std::vector<iReg> &raw_row,
                              const std::vector<double> &raw_ss,
                              iExt E_nz,
                              bool need_patt,
                              bool keep_all,
                              bool strict_gt,
                              double lim_val,
                              bool keep_diag,
                              int np,
                              mxArray *&out_S,
                              mxArray *&out_Sp)
{
    auto isKept = [keep_all, strict_gt, lim_val](double val) -> bool {
        if (keep_all) return true;
        return strict_gt ? (val > lim_val) : (val >= lim_val);
    };

    const double p_diag_val = keep_diag ? 1.0 : -1.0;

    std::vector<iExt> s_low_cnt(static_cast<std::size_t>(nn), 0);
    std::vector<iExt> s_up_cnt(static_cast<std::size_t>(nn), 0);
    std::vector<iExt> p_low_cnt;
    std::vector<iExt> p_up_cnt;
    if (need_patt) {
        p_low_cnt.assign(static_cast<std::size_t>(nn), 0);
        p_up_cnt.assign(static_cast<std::size_t>(nn), 0);
    }

    if (np <= 1 || E_nz < 4096) {
        for (iReg c = 0; c < nn; ++c) {
            for (iExt p = low_ptr[c]; p < low_ptr[c + 1]; ++p) {
                const double val = raw_ss[p];
                if (val <= 0.0) continue;
                const iReg r = raw_row[p];
                if (need_patt) {
                    p_low_cnt[c]++;
                    p_up_cnt[r]++;
                }
                if (isKept(val)) {
                    s_low_cnt[c]++;
                    s_up_cnt[r]++;
                }
            }
        }

        iExt nt_S = 0;
        iExt nt_P = 0;
        for (iReg c = 0; c < nn; ++c) {
            nt_S += s_up_cnt[c] + (keep_diag ? 1 : 0) + s_low_cnt[c];
            if (need_patt) nt_P += p_up_cnt[c] + 1 + p_low_cnt[c];
        }

        out_S = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                               static_cast<mwSize>(std::max<iExt>(1, nt_S)), mxREAL);
        mwIndex *s_jc = mxGetJc(out_S);
        mwIndex *s_ir = mxGetIr(out_S);
        double  *s_pr = mxGetDoubles(out_S);
        s_jc[0] = 0;
        for (iReg c = 0; c < nn; ++c) {
            s_jc[c + 1] = s_jc[c] + static_cast<mwIndex>(s_up_cnt[c] + (keep_diag ? 1 : 0) + s_low_cnt[c]);
        }

        mwIndex *p_jc = nullptr;
        mwIndex *p_ir = nullptr;
        double  *p_pr = nullptr;
        if (need_patt) {
            out_Sp = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                                    static_cast<mwSize>(std::max<iExt>(1, nt_P)), mxREAL);
            p_jc = mxGetJc(out_Sp);
            p_ir = mxGetIr(out_Sp);
            p_pr = mxGetDoubles(out_Sp);
            p_jc[0] = 0;
            for (iReg c = 0; c < nn; ++c) {
                p_jc[c + 1] = p_jc[c] + static_cast<mwIndex>(p_up_cnt[c] + 1 + p_low_cnt[c]);
            }
        }

        std::vector<iExt> s_up_pos(static_cast<std::size_t>(nn));
        std::vector<iExt> s_low_pos(static_cast<std::size_t>(nn));
        std::vector<iExt> p_up_pos;
        std::vector<iExt> p_low_pos;
        if (need_patt) {
            p_up_pos.resize(static_cast<std::size_t>(nn));
            p_low_pos.resize(static_cast<std::size_t>(nn));
        }
        for (iReg c = 0; c < nn; ++c) {
            s_up_pos[c] = static_cast<iExt>(s_jc[c]);
            const iExt sd = s_up_pos[c] + s_up_cnt[c];
            if (keep_diag) {
                s_ir[sd] = static_cast<mwIndex>(c);
                s_pr[sd] = 1.0;
            }
            s_low_pos[c] = sd + (keep_diag ? 1 : 0);
            if (need_patt) {
                p_up_pos[c] = static_cast<iExt>(p_jc[c]);
                const iExt pd = p_up_pos[c] + p_up_cnt[c];
                p_ir[pd] = static_cast<mwIndex>(c);
                p_pr[pd] = p_diag_val;
                p_low_pos[c] = pd + 1;
            }
        }

        for (iReg c = 0; c < nn; ++c) {
            for (iExt p = low_ptr[c]; p < low_ptr[c + 1]; ++p) {
                const double val = raw_ss[p];
                if (val <= 0.0) continue;
                const iReg r = raw_row[p];
                const bool kept = isKept(val);
                if (kept) {
                    const iExt ld = s_low_pos[c]++;
                    s_ir[ld] = static_cast<mwIndex>(r);
                    s_pr[ld] = val;
                    const iExt ud = s_up_pos[r]++;
                    s_ir[ud] = static_cast<mwIndex>(c);
                    s_pr[ud] = val;
                }
                if (need_patt) {
                    const double pv = kept ? 1.0 : -1.0;
                    const iExt ld = p_low_pos[c]++;
                    p_ir[ld] = static_cast<mwIndex>(r);
                    p_pr[ld] = pv;
                    const iExt ud = p_up_pos[r]++;
                    p_ir[ud] = static_cast<mwIndex>(c);
                    p_pr[ud] = pv;
                }
            }
        }
        return;
    }

    if (chronos_mex::useThreadOffsets(np, static_cast<std::size_t>(nn))) {
        std::vector<iReg> thr_s_cnt(static_cast<std::size_t>(np) * static_cast<std::size_t>(nn), 0);
        std::vector<iReg> thr_s_off(static_cast<std::size_t>(np) * static_cast<std::size_t>(nn), 0);
        std::vector<iReg> thr_p_cnt;
        std::vector<iReg> thr_p_off;
        if (need_patt) {
            thr_p_cnt.assign(static_cast<std::size_t>(np) * static_cast<std::size_t>(nn), 0);
            thr_p_off.assign(static_cast<std::size_t>(np) * static_cast<std::size_t>(nn), 0);
        }

        iExt nt_S = 0;
        iExt nt_P = 0;
        #pragma omp parallel num_threads(np)
        {
            const int tid = omp_get_thread_num();
            const int nth = omp_get_num_threads();
            const iReg c0 = static_cast<iReg>((static_cast<long long>(tid) * static_cast<long long>(nn)) / nth);
            const iReg c1 = static_cast<iReg>((static_cast<long long>(tid + 1) * static_cast<long long>(nn)) / nth);
            iReg *tsc = &thr_s_cnt[static_cast<std::size_t>(tid) * static_cast<std::size_t>(nn)];
            iReg *tpc = need_patt ? &thr_p_cnt[static_cast<std::size_t>(tid) * static_cast<std::size_t>(nn)] : nullptr;

            for (iReg c = c0; c < c1; ++c) {
                iExt slc = 0;
                iExt plc = 0;
                for (iExt p = low_ptr[c]; p < low_ptr[c + 1]; ++p) {
                    const double val = raw_ss[p];
                    if (val <= 0.0) continue;
                    const iReg r = raw_row[p];
                    if (need_patt) {
                        plc++;
                        tpc[r]++;
                    }
                    if (isKept(val)) {
                        slc++;
                        tsc[r]++;
                    }
                }
                s_low_cnt[c] = slc;
                if (need_patt) p_low_cnt[c] = plc;
            }
            #pragma omp barrier

            #pragma omp for schedule(static)
            for (iReg r = 0; r < nn; ++r) {
                iReg ssum = 0;
                iReg psum = 0;
                for (int t = 0; t < nth; ++t) {
                    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(nn) + static_cast<std::size_t>(r);
                    thr_s_off[idx] = ssum;
                    ssum += thr_s_cnt[idx];
                    if (need_patt) {
                        thr_p_off[idx] = psum;
                        psum += thr_p_cnt[idx];
                    }
                }
                s_up_cnt[r] = static_cast<iExt>(ssum);
                if (need_patt) p_up_cnt[r] = static_cast<iExt>(psum);
            }

            #pragma omp single
            {
                for (iReg c = 0; c < nn; ++c) {
                    nt_S += s_up_cnt[c] + (keep_diag ? 1 : 0) + s_low_cnt[c];
                    if (need_patt) nt_P += p_up_cnt[c] + 1 + p_low_cnt[c];
                }
                out_S = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                                       static_cast<mwSize>(std::max<iExt>(1, nt_S)), mxREAL);
                mwIndex *s_jc = mxGetJc(out_S);
                s_jc[0] = 0;
                for (iReg c = 0; c < nn; ++c) {
                    s_jc[c + 1] = s_jc[c] + static_cast<mwIndex>(s_up_cnt[c] + (keep_diag ? 1 : 0) + s_low_cnt[c]);
                }
                if (need_patt) {
                    out_Sp = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                                            static_cast<mwSize>(std::max<iExt>(1, nt_P)), mxREAL);
                    mwIndex *p_jc = mxGetJc(out_Sp);
                    p_jc[0] = 0;
                    for (iReg c = 0; c < nn; ++c) {
                        p_jc[c + 1] = p_jc[c] + static_cast<mwIndex>(p_up_cnt[c] + 1 + p_low_cnt[c]);
                    }
                }
            }

            mwIndex *s_jc = mxGetJc(out_S);
            mwIndex *s_ir = mxGetIr(out_S);
            double  *s_pr = mxGetDoubles(out_S);
            iReg *tso = &thr_s_off[static_cast<std::size_t>(tid) * static_cast<std::size_t>(nn)];

            mwIndex *p_jc = need_patt ? mxGetJc(out_Sp) : nullptr;
            mwIndex *p_ir = need_patt ? mxGetIr(out_Sp) : nullptr;
            double  *p_pr = need_patt ? mxGetDoubles(out_Sp) : nullptr;
            iReg *tpo = need_patt ? &thr_p_off[static_cast<std::size_t>(tid) * static_cast<std::size_t>(nn)] : nullptr;

            // Ascending disjoint thread ranges guarantee sorted upper segments with no sort.
            for (iReg c = c0; c < c1; ++c) {
                const iExt sd = static_cast<iExt>(s_jc[c]) + s_up_cnt[c];
                if (keep_diag) {
                    s_ir[sd] = static_cast<mwIndex>(c);
                    s_pr[sd] = 1.0;
                }
                iExt slp = sd + (keep_diag ? 1 : 0);

                iExt plp = 0;
                if (need_patt) {
                    const iExt pd = static_cast<iExt>(p_jc[c]) + p_up_cnt[c];
                    p_ir[pd] = static_cast<mwIndex>(c);
                    p_pr[pd] = p_diag_val;
                    plp = pd + 1;
                }

                for (iExt p = low_ptr[c]; p < low_ptr[c + 1]; ++p) {
                    const double val = raw_ss[p];
                    if (val <= 0.0) continue;
                    const iReg r = raw_row[p];
                    const bool kept = isKept(val);
                    if (kept) {
                        s_ir[slp] = static_cast<mwIndex>(r);
                        s_pr[slp] = val;
                        slp++;
                        const iExt sud = static_cast<iExt>(s_jc[r]) + static_cast<iExt>(tso[r]++);
                        s_ir[sud] = static_cast<mwIndex>(c);
                        s_pr[sud] = val;
                    }
                    if (need_patt) {
                        const double pv = kept ? 1.0 : -1.0;
                        p_ir[plp] = static_cast<mwIndex>(r);
                        p_pr[plp] = pv;
                        plp++;
                        const iExt pud = static_cast<iExt>(p_jc[r]) + static_cast<iExt>(tpo[r]++);
                        p_ir[pud] = static_cast<mwIndex>(c);
                        p_pr[pud] = pv;
                    }
                }
            }
        }
        return;
    }

    // High np * nn path: O(nn) atomic scatter followed by parallel per-column upper sort.
    std::unique_ptr<std::atomic<iReg>[]> s_up_at(new std::atomic<iReg>[static_cast<std::size_t>(nn)]);
    std::unique_ptr<std::atomic<iReg>[]> s_wo_at(new std::atomic<iReg>[static_cast<std::size_t>(nn)]);
    std::unique_ptr<std::atomic<iReg>[]> p_up_at;
    std::unique_ptr<std::atomic<iReg>[]> p_wo_at;
    if (need_patt) {
        p_up_at.reset(new std::atomic<iReg>[static_cast<std::size_t>(nn)]);
        p_wo_at.reset(new std::atomic<iReg>[static_cast<std::size_t>(nn)]);
    }

    iExt nt_S = 0;
    iExt nt_P = 0;
    #pragma omp parallel num_threads(np)
    {
        #pragma omp for schedule(static)
        for (iReg i = 0; i < nn; ++i) {
            s_up_at[static_cast<std::size_t>(i)].store(0, std::memory_order_relaxed);
            s_wo_at[static_cast<std::size_t>(i)].store(0, std::memory_order_relaxed);
            if (need_patt) {
                p_up_at[static_cast<std::size_t>(i)].store(0, std::memory_order_relaxed);
                p_wo_at[static_cast<std::size_t>(i)].store(0, std::memory_order_relaxed);
            }
        }

        #pragma omp for schedule(static)
        for (iReg c = 0; c < nn; ++c) {
            iExt slc = 0;
            iExt plc = 0;
            for (iExt p = low_ptr[c]; p < low_ptr[c + 1]; ++p) {
                const double val = raw_ss[p];
                if (val <= 0.0) continue;
                const iReg r = raw_row[p];
                if (need_patt) {
                    plc++;
                    p_up_at[static_cast<std::size_t>(r)].fetch_add(1, std::memory_order_relaxed);
                }
                if (isKept(val)) {
                    slc++;
                    s_up_at[static_cast<std::size_t>(r)].fetch_add(1, std::memory_order_relaxed);
                }
            }
            s_low_cnt[c] = slc;
            if (need_patt) p_low_cnt[c] = plc;
        }

        #pragma omp single
        {
            for (iReg c = 0; c < nn; ++c) {
                s_up_cnt[c] = static_cast<iExt>(s_up_at[static_cast<std::size_t>(c)].load(std::memory_order_relaxed));
                nt_S += s_up_cnt[c] + (keep_diag ? 1 : 0) + s_low_cnt[c];
                if (need_patt) {
                    p_up_cnt[c] = static_cast<iExt>(p_up_at[static_cast<std::size_t>(c)].load(std::memory_order_relaxed));
                    nt_P += p_up_cnt[c] + 1 + p_low_cnt[c];
                }
            }
            out_S = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                                   static_cast<mwSize>(std::max<iExt>(1, nt_S)), mxREAL);
            mwIndex *s_jc = mxGetJc(out_S);
            s_jc[0] = 0;
            for (iReg c = 0; c < nn; ++c) {
                s_jc[c + 1] = s_jc[c] + static_cast<mwIndex>(s_up_cnt[c] + (keep_diag ? 1 : 0) + s_low_cnt[c]);
            }
            if (need_patt) {
                out_Sp = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                                        static_cast<mwSize>(std::max<iExt>(1, nt_P)), mxREAL);
                mwIndex *p_jc = mxGetJc(out_Sp);
                p_jc[0] = 0;
                for (iReg c = 0; c < nn; ++c) {
                    p_jc[c + 1] = p_jc[c] + static_cast<mwIndex>(p_up_cnt[c] + 1 + p_low_cnt[c]);
                }
            }
        }

        mwIndex *s_jc = mxGetJc(out_S);
        mwIndex *s_ir = mxGetIr(out_S);
        double  *s_pr = mxGetDoubles(out_S);
        mwIndex *p_jc = need_patt ? mxGetJc(out_Sp) : nullptr;
        mwIndex *p_ir = need_patt ? mxGetIr(out_Sp) : nullptr;
        double  *p_pr = need_patt ? mxGetDoubles(out_Sp) : nullptr;

        #pragma omp for schedule(static)
        for (iReg c = 0; c < nn; ++c) {
            const iExt sd = static_cast<iExt>(s_jc[c]) + s_up_cnt[c];
            if (keep_diag) {
                s_ir[sd] = static_cast<mwIndex>(c);
                s_pr[sd] = 1.0;
            }
            iExt slp = sd + (keep_diag ? 1 : 0);

            iExt plp = 0;
            if (need_patt) {
                const iExt pd = static_cast<iExt>(p_jc[c]) + p_up_cnt[c];
                p_ir[pd] = static_cast<mwIndex>(c);
                p_pr[pd] = p_diag_val;
                plp = pd + 1;
            }

            for (iExt p = low_ptr[c]; p < low_ptr[c + 1]; ++p) {
                const double val = raw_ss[p];
                if (val <= 0.0) continue;
                const iReg r = raw_row[p];
                const bool kept = isKept(val);
                if (kept) {
                    s_ir[slp] = static_cast<mwIndex>(r);
                    s_pr[slp] = val;
                    slp++;
                    const iReg off = s_wo_at[static_cast<std::size_t>(r)].fetch_add(1, std::memory_order_relaxed);
                    const iExt sud = static_cast<iExt>(s_jc[r]) + static_cast<iExt>(off);
                    s_ir[sud] = static_cast<mwIndex>(c);
                    s_pr[sud] = val;
                }
                if (need_patt) {
                    const double pv = kept ? 1.0 : -1.0;
                    p_ir[plp] = static_cast<mwIndex>(r);
                    p_pr[plp] = pv;
                    plp++;
                    const iReg off = p_wo_at[static_cast<std::size_t>(r)].fetch_add(1, std::memory_order_relaxed);
                    const iExt pud = static_cast<iExt>(p_jc[r]) + static_cast<iExt>(off);
                    p_ir[pud] = static_cast<mwIndex>(c);
                    p_pr[pud] = pv;
                }
            }
        }

        std::vector<iReg> perm;
        std::vector<mwIndex> itmp;
        std::vector<double> vtmp;

        #pragma omp for schedule(static)
        for (iReg c = 0; c < nn; ++c) {
            const iReg slen = static_cast<iReg>(s_up_cnt[c]);
            if (slen > 1) {
                const mwIndex s = s_jc[c];
                perm.resize(static_cast<std::size_t>(slen));
                for (iReg i = 0; i < slen; ++i) perm[i] = i;
                std::sort(perm.begin(), perm.end(), [s_ir, s](iReg a, iReg b) {
                    return s_ir[s + a] < s_ir[s + b];
                });
                itmp.resize(static_cast<std::size_t>(slen));
                vtmp.resize(static_cast<std::size_t>(slen));
                for (iReg i = 0; i < slen; ++i) {
                    const mwIndex src = s + static_cast<mwIndex>(perm[i]);
                    itmp[i] = s_ir[src];
                    vtmp[i] = s_pr[src];
                }
                for (iReg i = 0; i < slen; ++i) {
                    s_ir[s + static_cast<mwIndex>(i)] = itmp[i];
                    s_pr[s + static_cast<mwIndex>(i)] = vtmp[i];
                }
            }
            if (need_patt) {
                const iReg plen = static_cast<iReg>(p_up_cnt[c]);
                if (plen > 1) {
                    const mwIndex s = p_jc[c];
                    perm.resize(static_cast<std::size_t>(plen));
                    for (iReg i = 0; i < plen; ++i) perm[i] = i;
                    std::sort(perm.begin(), perm.end(), [p_ir, s](iReg a, iReg b) {
                        return p_ir[s + a] < p_ir[s + b];
                    });
                    itmp.resize(static_cast<std::size_t>(plen));
                    vtmp.resize(static_cast<std::size_t>(plen));
                    for (iReg i = 0; i < plen; ++i) {
                        const mwIndex src = s + static_cast<mwIndex>(perm[i]);
                        itmp[i] = p_ir[src];
                        vtmp[i] = p_pr[src];
                    }
                    for (iReg i = 0; i < plen; ++i) {
                        p_ir[s + static_cast<mwIndex>(i)] = itmp[i];
                        p_pr[s + static_cast<mwIndex>(i)] = vtmp[i];
                    }
                }
            }
        }
    }
}

void computeDOM(double tau, const mxArray *A, bool need_patt, int np,
                mxArray *&out_S, mxArray *&out_Sp)
{
    const iReg nn = static_cast<iReg>(mxGetM(A));
    const mwIndex *jc = mxGetJc(A);
    const mwIndex *ir = mxGetIr(A);
    const double  *pr = mxGetDoubles(A);

    std::vector<double> inv_sqrt_dd(static_cast<std::size_t>(nn),
                                    std::numeric_limits<double>::infinity());
    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        const mwIndex *beg = ir + jc[j];
        const mwIndex *end = ir + jc[j + 1];
        const mwIndex *it  = std::lower_bound(beg, end, static_cast<mwIndex>(j));
        if (it != end && *it == static_cast<mwIndex>(j)) {
            const mwIndex pos = static_cast<mwIndex>(it - ir);
            const double dj = pr[pos];
            if (dj > 0.0) {
                inv_sqrt_dd[j] = 1.0 / std::sqrt(dj);
            } else if (dj < 0.0) {
                inv_sqrt_dd[j] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    }

    if (tau >= 0.0) {
        std::vector<iExt> s_cnt(static_cast<std::size_t>(nn), 0);
        std::vector<iExt> p_cnt(static_cast<std::size_t>(nn), 0);

        #pragma omp parallel for schedule(static) num_threads(np)
        for (iReg j = 0; j < nn; ++j) {
            const double isdj = inv_sqrt_dd[j];
            iExt sc = 0;
            iExt pc = 0;
            for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
                const double a = pr[k];
                if (a == 0.0) continue;
                const iReg i = static_cast<iReg>(ir[k]);
                const double val = std::fabs(a) * inv_sqrt_dd[i] * isdj;
                pc++;
                if (val > tau) sc++;
            }
            s_cnt[j] = sc;
            p_cnt[j] = pc;
        }

        iExt nt_S = 0;
        iExt nt_P = 0;
        for (iReg j = 0; j < nn; ++j) {
            nt_S += s_cnt[j];
            nt_P += p_cnt[j];
        }

        out_S = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                               static_cast<mwSize>(std::max<iExt>(1, nt_S)), mxREAL);
        mwIndex *s_jc = mxGetJc(out_S);
        mwIndex *s_ir = mxGetIr(out_S);
        double  *s_pr = mxGetDoubles(out_S);
        s_jc[0] = 0;
        for (iReg j = 0; j < nn; ++j) s_jc[j + 1] = s_jc[j] + static_cast<mwIndex>(s_cnt[j]);

        mwIndex *p_jc = nullptr;
        mwIndex *p_ir = nullptr;
        double  *p_pr = nullptr;
        if (need_patt) {
            out_Sp = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                                    static_cast<mwSize>(std::max<iExt>(1, nt_P)), mxREAL);
            p_jc = mxGetJc(out_Sp);
            p_ir = mxGetIr(out_Sp);
            p_pr = mxGetDoubles(out_Sp);
            p_jc[0] = 0;
            for (iReg j = 0; j < nn; ++j) p_jc[j + 1] = p_jc[j] + static_cast<mwIndex>(p_cnt[j]);
        }

        #pragma omp parallel for schedule(static) num_threads(np)
        for (iReg j = 0; j < nn; ++j) {
            const double isdj = inv_sqrt_dd[j];
            mwIndex sp = s_jc[j];
            mwIndex pp = need_patt ? p_jc[j] : 0;
            for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
                const double a = pr[k];
                if (a == 0.0) continue;
                const mwIndex row = ir[k];
                const double val = std::fabs(a) * inv_sqrt_dd[static_cast<iReg>(row)] * isdj;
                const bool kept = (val > tau);
                if (kept) {
                    s_ir[sp] = row;
                    s_pr[sp] = val;
                    sp++;
                }
                if (need_patt) {
                    p_ir[pp] = row;
                    p_pr[pp] = kept ? 1.0 : -1.0;
                    pp++;
                }
            }
        }
        return;
    }

    // Negative tau: parallel IEEE-754 radix selection with zero copy of ss.
    std::vector<iExt> nz_cnt(static_cast<std::size_t>(nn), 0);
    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        iExt cnt = 0;
        for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
            if (pr[k] != 0.0) cnt++;
        }
        nz_cnt[j] = cnt;
    }

    std::vector<iExt> nz_ptr(static_cast<std::size_t>(nn) + 1, 0);
    for (iReg j = 0; j < nn; ++j) nz_ptr[j + 1] = nz_ptr[j] + nz_cnt[j];
    const iExt nnz_nz = nz_ptr[nn];

    std::vector<double> ss(static_cast<std::size_t>(nnz_nz));
    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        const double isdj = inv_sqrt_dd[j];
        iExt p = nz_ptr[j];
        for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
            const double a = pr[k];
            if (a == 0.0) continue;
            const iReg i = static_cast<iReg>(ir[k]);
            ss[p++] = std::fabs(a) * inv_sqrt_dd[i] * isdj;
        }
    }

    const iExt ncut = static_cast<iExt>(std::ceil(-static_cast<double>(nn) * tau));
    if (ncut <= 0 || nnz_nz == 0) {
        out_S = makeEmptySparse(nn, nn);
        if (need_patt) {
            out_Sp = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                                    static_cast<mwSize>(std::max<iExt>(1, nnz_nz)), mxREAL);
            mwIndex *p_jc = mxGetJc(out_Sp);
            mwIndex *p_ir = mxGetIr(out_Sp);
            double  *p_pr = mxGetDoubles(out_Sp);
            for (iReg j = 0; j <= nn; ++j) p_jc[j] = static_cast<mwIndex>(nz_ptr[j]);
            #pragma omp parallel for schedule(static) num_threads(np)
            for (iReg j = 0; j < nn; ++j) {
                iExt p = nz_ptr[j];
                for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
                    if (pr[k] == 0.0) continue;
                    p_ir[p] = ir[k];
                    p_pr[p] = -1.0;
                    p++;
                }
            }
        }
        return;
    }

    const bool keep_all = (ncut >= nnz_nz);
    double lim_val = 0.0;
    iExt tie_end = nnz_nz;
    std::vector<iExt> s_cnt(static_cast<std::size_t>(nn), 0);

    if (keep_all) {
        s_cnt = nz_cnt;
    } else {
        lim_val = parallelSelectKthLargest(ss, ncut, false, np);

        std::vector<iExt> eq_cnt(static_cast<std::size_t>(nn), 0);
        iExt n_gt = 0;
        #pragma omp parallel for schedule(static) num_threads(np) reduction(+:n_gt)
        for (iReg j = 0; j < nn; ++j) {
            iExt g = 0;
            iExt e = 0;
            for (iExt p = nz_ptr[j]; p < nz_ptr[j + 1]; ++p) {
                if (ss[p] > lim_val) g++;
                else if (ss[p] == lim_val) e++;
            }
            s_cnt[j] = g;
            eq_cnt[j] = e;
            n_gt += g;
        }

        // Break ties in CSC order to match MATLAB's stable descending sort.
        const iExt rem = ncut - n_gt;
        tie_end = -1;
        if (rem > 0) {
            iExt eq_seen = 0;
            for (iReg j = 0; j < nn; ++j) {
                if (eq_seen + eq_cnt[j] >= rem) {
                    const iExt need = rem - eq_seen;
                    iExt found = 0;
                    for (iExt p = nz_ptr[j]; p < nz_ptr[j + 1]; ++p) {
                        if (ss[p] == lim_val) {
                            found++;
                            s_cnt[j]++;
                            if (found == need) {
                                tie_end = p;
                                break;
                            }
                        }
                    }
                    break;
                }
                s_cnt[j] += eq_cnt[j];
                eq_seen += eq_cnt[j];
            }
        }
    }

    iExt nt_S = 0;
    for (iReg j = 0; j < nn; ++j) nt_S += s_cnt[j];

    out_S = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                           static_cast<mwSize>(std::max<iExt>(1, nt_S)), mxREAL);
    mwIndex *s_jc = mxGetJc(out_S);
    mwIndex *s_ir = mxGetIr(out_S);
    double  *s_pr = mxGetDoubles(out_S);
    s_jc[0] = 0;
    for (iReg j = 0; j < nn; ++j) s_jc[j + 1] = s_jc[j] + static_cast<mwIndex>(s_cnt[j]);

    mwIndex *p_jc = nullptr;
    mwIndex *p_ir = nullptr;
    double  *p_pr = nullptr;
    if (need_patt) {
        out_Sp = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                                static_cast<mwSize>(std::max<iExt>(1, nnz_nz)), mxREAL);
        p_jc = mxGetJc(out_Sp);
        p_ir = mxGetIr(out_Sp);
        p_pr = mxGetDoubles(out_Sp);
        for (iReg j = 0; j <= nn; ++j) p_jc[j] = static_cast<mwIndex>(nz_ptr[j]);
    }

    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        mwIndex sp = s_jc[j];
        iExt p = nz_ptr[j];
        for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
            if (pr[k] == 0.0) continue;
            const double val = ss[p];
            const bool kept = keep_all || (val > lim_val) || (val == lim_val && p <= tie_end);
            if (kept) {
                s_ir[sp] = ir[k];
                s_pr[sp] = val;
                sp++;
            }
            if (need_patt) {
                p_ir[p] = ir[k];
                p_pr[p] = kept ? 1.0 : -1.0;
            }
            p++;
        }
    }
}

void computeCLA(double tau, const mxArray *A, bool need_patt, int np,
                mxArray *&out_S, mxArray *&out_Sp)
{
    const iReg nn = static_cast<iReg>(mxGetM(A));
    const mwIndex *jc = mxGetJc(A);
    const mwIndex *ir = mxGetIr(A);
    const double  *pr = mxGetDoubles(A);

    std::vector<double> min_col(static_cast<std::size_t>(nn), 0.0);
    std::vector<double> max_abs_col(static_cast<std::size_t>(nn), 0.0);
    std::vector<unsigned char> has_diag(static_cast<std::size_t>(nn), 0);
    std::vector<iExt> nz_cnt(static_cast<std::size_t>(nn), 0);
    iReg n_neg = 0;

    #pragma omp parallel for schedule(static) num_threads(np) reduction(+:n_neg)
    for (iReg j = 0; j < nn; ++j) {
        double mc = 0.0;
        double ma = 0.0;
        unsigned char hd = 0;
        iExt cnt = 0;
        for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
            const double a = pr[k];
            if (a == 0.0) continue;
            cnt++;
            if (static_cast<iReg>(ir[k]) == j) {
                hd = 1;
            } else {
                if (a < mc) mc = a;
                const double aa = std::fabs(a);
                if (aa > ma) ma = aa;
            }
        }
        min_col[j] = mc;
        max_abs_col[j] = ma;
        has_diag[j] = hd;
        nz_cnt[j] = cnt;
        if (mc < 0.0) n_neg++;
    }

    const bool use_abs = (n_neg == 0);
    std::vector<double> denom(static_cast<std::size_t>(nn));
    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        const double d = use_abs ? max_abs_col[j] : min_col[j];
        denom[j] = (d == 0.0) ? 1.0 : d;
    }

    std::vector<iExt> s_cnt(static_cast<std::size_t>(nn), 0);
    std::vector<iExt> p_cnt(static_cast<std::size_t>(nn), 0);

    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        const double dj = denom[j];
        iExt sc = 0;
        for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
            const double a = pr[k];
            if (a == 0.0) continue;
            const iReg i = static_cast<iReg>(ir[k]);
            const double den = std::max(denom[i], dj);
            const double val = (use_abs ? std::fabs(a) : a) / den;
            if (i == j) {
                const double dval = (val > tau ? val : 0.0) + 1.0;
                if (dval != 0.0) sc++;
            } else if (val > tau) {
                sc++;
            }
        }
        if (!has_diag[j]) sc++;
        s_cnt[j] = sc;
        p_cnt[j] = nz_cnt[j] + (has_diag[j] ? 0 : 1);
    }

    iExt nt_S = 0;
    iExt nt_P = 0;
    for (iReg j = 0; j < nn; ++j) {
        nt_S += s_cnt[j];
        nt_P += p_cnt[j];
    }

    out_S = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                           static_cast<mwSize>(std::max<iExt>(1, nt_S)), mxREAL);
    mwIndex *s_jc = mxGetJc(out_S);
    mwIndex *s_ir = mxGetIr(out_S);
    double  *s_pr = mxGetDoubles(out_S);
    s_jc[0] = 0;
    for (iReg j = 0; j < nn; ++j) s_jc[j + 1] = s_jc[j] + static_cast<mwIndex>(s_cnt[j]);

    mwIndex *p_jc = nullptr;
    mwIndex *p_ir = nullptr;
    double  *p_pr = nullptr;
    if (need_patt) {
        out_Sp = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                                static_cast<mwSize>(std::max<iExt>(1, nt_P)), mxREAL);
        p_jc = mxGetJc(out_Sp);
        p_ir = mxGetIr(out_Sp);
        p_pr = mxGetDoubles(out_Sp);
        p_jc[0] = 0;
        for (iReg j = 0; j < nn; ++j) p_jc[j + 1] = p_jc[j] + static_cast<mwIndex>(p_cnt[j]);
    }

    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        const double dj = denom[j];
        mwIndex sp = s_jc[j];
        mwIndex pp = need_patt ? p_jc[j] : 0;
        bool diag_done = (has_diag[j] != 0);

        for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
            const double a = pr[k];
            if (a == 0.0) continue;
            const mwIndex row = ir[k];
            const iReg i = static_cast<iReg>(row);

            if (!diag_done && i > j) {
                s_ir[sp] = static_cast<mwIndex>(j);
                s_pr[sp] = 1.0;
                sp++;
                if (need_patt) {
                    p_ir[pp] = static_cast<mwIndex>(j);
                    p_pr[pp] = 1.0;
                    pp++;
                }
                diag_done = true;
            }

            const double den = std::max(denom[i], dj);
            const double val = (use_abs ? std::fabs(a) : a) / den;
            if (i == j) {
                const double dval = (val > tau ? val : 0.0) + 1.0;
                if (dval != 0.0) {
                    s_ir[sp] = row;
                    s_pr[sp] = dval;
                    sp++;
                }
                if (need_patt) {
                    p_ir[pp] = row;
                    p_pr[pp] = 1.0;
                    pp++;
                }
            } else {
                const bool kept = (val > tau);
                if (kept) {
                    s_ir[sp] = row;
                    s_pr[sp] = val;
                    sp++;
                }
                if (need_patt) {
                    p_ir[pp] = row;
                    p_pr[pp] = kept ? 1.0 : -1.0;
                    pp++;
                }
            }
        }

        if (!diag_done) {
            s_ir[sp] = static_cast<mwIndex>(j);
            s_pr[sp] = 1.0;
            if (need_patt) {
                p_ir[pp] = static_cast<mwIndex>(j);
                p_pr[pp] = 1.0;
            }
        }
    }
}

void computeCLANSY(double tau, const mxArray *A, bool need_patt, int np,
                   mxArray *&out_S, mxArray *&out_Sp)
{
    const iReg nn = static_cast<iReg>(mxGetM(A));
    const mwIndex *jc = mxGetJc(A);
    const mwIndex *ir = mxGetIr(A);
    const double  *pr = mxGetDoubles(A);

    std::vector<double> min_row(static_cast<std::size_t>(nn), 0.0);
    std::vector<unsigned char> has_diag(static_cast<std::size_t>(nn), 0);
    std::vector<iExt> nz_cnt(static_cast<std::size_t>(nn), 0);

    // Lock-free atomic double min uses O(nn) memory at any mesh size and thread count.
    std::unique_ptr<std::atomic<uint64_t>[]> min_row_at(
        new std::atomic<uint64_t>[static_cast<std::size_t>(nn)]);
    const uint64_t zero_bits = doubleToBits(0.0);

    #pragma omp parallel num_threads(np)
    {
        #pragma omp for schedule(static)
        for (iReg i = 0; i < nn; ++i) {
            min_row_at[static_cast<std::size_t>(i)].store(zero_bits, std::memory_order_relaxed);
        }

        #pragma omp for schedule(static)
        for (iReg j = 0; j < nn; ++j) {
            unsigned char hd = 0;
            iExt cnt = 0;
            for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
                const double a = pr[k];
                if (a == 0.0) continue;
                cnt++;
                const iReg i = static_cast<iReg>(ir[k]);
                if (i == j) {
                    hd = 1;
                } else if (a < 0.0) {
                    atomicMinDouble(min_row_at[static_cast<std::size_t>(i)], a);
                }
            }
            has_diag[j] = hd;
            nz_cnt[j] = cnt;
        }

        #pragma omp for schedule(static)
        for (iReg i = 0; i < nn; ++i) {
            const double m = bitsToDouble(min_row_at[static_cast<std::size_t>(i)].load(std::memory_order_relaxed));
            min_row[i] = (m == 0.0) ? 1.0 : m;
        }
    }

    std::vector<iExt> s_cnt(static_cast<std::size_t>(nn), 0);
    std::vector<iExt> p_cnt(static_cast<std::size_t>(nn), 0);

    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        iExt sc = 0;
        for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
            const double a = pr[k];
            if (a == 0.0) continue;
            const iReg i = static_cast<iReg>(ir[k]);
            const double val = a / min_row[i];
            if (i == j) {
                const double dval = (val > tau ? val : 0.0) + 1.0;
                if (dval != 0.0) sc++;
            } else if (val > tau) {
                sc++;
            }
        }
        if (!has_diag[j]) sc++;
        s_cnt[j] = sc;
        p_cnt[j] = nz_cnt[j] + (has_diag[j] ? 0 : 1);
    }

    iExt nt_S = 0;
    iExt nt_P = 0;
    for (iReg j = 0; j < nn; ++j) {
        nt_S += s_cnt[j];
        nt_P += p_cnt[j];
    }

    out_S = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                           static_cast<mwSize>(std::max<iExt>(1, nt_S)), mxREAL);
    mwIndex *s_jc = mxGetJc(out_S);
    mwIndex *s_ir = mxGetIr(out_S);
    double  *s_pr = mxGetDoubles(out_S);
    s_jc[0] = 0;
    for (iReg j = 0; j < nn; ++j) s_jc[j + 1] = s_jc[j] + static_cast<mwIndex>(s_cnt[j]);

    mwIndex *p_jc = nullptr;
    mwIndex *p_ir = nullptr;
    double  *p_pr = nullptr;
    if (need_patt) {
        out_Sp = mxCreateSparse(static_cast<mwSize>(nn), static_cast<mwSize>(nn),
                                static_cast<mwSize>(std::max<iExt>(1, nt_P)), mxREAL);
        p_jc = mxGetJc(out_Sp);
        p_ir = mxGetIr(out_Sp);
        p_pr = mxGetDoubles(out_Sp);
        p_jc[0] = 0;
        for (iReg j = 0; j < nn; ++j) p_jc[j + 1] = p_jc[j] + static_cast<mwIndex>(p_cnt[j]);
    }

    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        mwIndex sp = s_jc[j];
        mwIndex pp = need_patt ? p_jc[j] : 0;
        bool diag_done = (has_diag[j] != 0);

        for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
            const double a = pr[k];
            if (a == 0.0) continue;
            const mwIndex row = ir[k];
            const iReg i = static_cast<iReg>(row);

            if (!diag_done && i > j) {
                s_ir[sp] = static_cast<mwIndex>(j);
                s_pr[sp] = 1.0;
                sp++;
                if (need_patt) {
                    p_ir[pp] = static_cast<mwIndex>(j);
                    p_pr[pp] = 1.0;
                    pp++;
                }
                diag_done = true;
            }

            const double val = a / min_row[i];
            if (i == j) {
                const double dval = (val > tau ? val : 0.0) + 1.0;
                if (dval != 0.0) {
                    s_ir[sp] = row;
                    s_pr[sp] = dval;
                    sp++;
                }
                if (need_patt) {
                    p_ir[pp] = row;
                    p_pr[pp] = 1.0;
                    pp++;
                }
            } else {
                const bool kept = (val > tau);
                if (kept) {
                    s_ir[sp] = row;
                    s_pr[sp] = val;
                    sp++;
                }
                if (need_patt) {
                    p_ir[pp] = row;
                    p_pr[pp] = kept ? 1.0 : -1.0;
                    pp++;
                }
            }
        }

        if (!diag_done) {
            s_ir[sp] = static_cast<mwIndex>(j);
            s_pr[sp] = 1.0;
            if (need_patt) {
                p_ir[pp] = static_cast<mwIndex>(j);
                p_pr[pp] = 1.0;
            }
        }
    }
}

void computeAFF(double tau, const mxArray *A, const mxArray *TV_mx, bool need_patt, int np,
                mxArray *&out_S, mxArray *&out_Sp)
{
    const iReg nn = static_cast<iReg>(mxGetM(A));
    if (mxIsSparse(TV_mx) || mxIsComplex(TV_mx) || !mxIsDouble(TV_mx)) {
        mexErrMsgIdAndTxt("MEX_cptSoC:badTV", "TV must be a full real double matrix.");
    }
    if (static_cast<iReg>(mxGetM(TV_mx)) != nn) {
        mexErrMsgIdAndTxt("MEX_cptSoC:dimMismatch", "Number of rows of TV must match A.");
    }

    const iReg ntv = static_cast<iReg>(mxGetN(TV_mx));
    const double *TV_col = mxGetDoubles(TV_mx);
    const mwIndex *jc = mxGetJc(A);
    const mwIndex *ir = mxGetIr(A);
    const double  *pr = mxGetDoubles(A);

    std::vector<iExt> low_ptr(static_cast<std::size_t>(nn) + 1, 0);
    std::vector<iReg> raw_row;
    std::vector<double> raw_ss;
    iExt E_nz = 0;
    iExt n_gt1 = 0;

    if (ntv > 0) {
        std::vector<double> TV_norm(static_cast<std::size_t>(nn) * static_cast<std::size_t>(ntv));
        #pragma omp parallel for schedule(static) num_threads(np)
        for (iReg i = 0; i < nn; ++i) {
            double nrm2 = 0.0;
            for (iReg k = 0; k < ntv; ++k) {
                const double v = TV_col[static_cast<std::size_t>(k) * static_cast<std::size_t>(nn) + static_cast<std::size_t>(i)];
                nrm2 += v * v;
            }
            const double nrm = std::sqrt(nrm2);
            const double inv = (nrm >= 1.0e-10) ? (1.0 / nrm) : 0.0;
            double *dst = &TV_norm[static_cast<std::size_t>(i) * static_cast<std::size_t>(ntv)];
            for (iReg k = 0; k < ntv; ++k) {
                const double v = TV_col[static_cast<std::size_t>(k) * static_cast<std::size_t>(nn) + static_cast<std::size_t>(i)];
                dst[k] = v * inv;
            }
        }

        std::vector<iExt> low_cnt(static_cast<std::size_t>(nn), 0);
        #pragma omp parallel for schedule(static) num_threads(np)
        for (iReg j = 0; j < nn; ++j) {
            iExt cnt = 0;
            for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
                if (static_cast<iReg>(ir[k]) > j && pr[k] != 0.0) cnt++;
            }
            low_cnt[j] = cnt;
        }
        for (iReg j = 0; j < nn; ++j) low_ptr[j + 1] = low_ptr[j] + low_cnt[j];
        const iExt E_all = low_ptr[nn];

        raw_row.resize(static_cast<std::size_t>(E_all));
        raw_ss.resize(static_cast<std::size_t>(E_all));

        #pragma omp parallel for schedule(static) num_threads(np) reduction(+:E_nz, n_gt1)
        for (iReg j = 0; j < nn; ++j) {
            const double *RESTRICT tv_j = &TV_norm[static_cast<std::size_t>(j) * static_cast<std::size_t>(ntv)];
            iExt p = low_ptr[j];
            for (mwIndex k = jc[j]; k < jc[j + 1]; ++k) {
                const iReg i = static_cast<iReg>(ir[k]);
                if (i <= j || pr[k] == 0.0) continue;
                const double *RESTRICT tv_i = &TV_norm[static_cast<std::size_t>(i) * static_cast<std::size_t>(ntv)];
                double dot = 0.0;
                for (iReg d = 0; d < ntv; ++d) {
                    dot += tv_i[d] * tv_j[d];
                }
                const double val = std::fabs(dot);
                raw_row[p] = i;
                raw_ss[p] = val;
                if (val > 0.0) {
                    E_nz++;
                    if (val > 1.0) n_gt1++;
                }
                p++;
            }
        }
    }

    bool keep_all = false;
    bool strict_gt = true;
    double lim_val = tau;
    bool keep_diag = (1.0 > tau);

    if (tau < 0.0) {
        const iExt ncut = static_cast<iExt>(std::ceil(-static_cast<double>(nn) * tau));
        const iExt n_tot = static_cast<iExt>(nn) + 2 * E_nz;
        if (ncut <= 0) {
            keep_all = false;
            strict_gt = true;
            lim_val = std::numeric_limits<double>::infinity();
            keep_diag = false;
        } else if (ncut >= n_tot) {
            keep_all = true;
            keep_diag = true;
        } else {
            // Map cutoff index on symmetrized list back to strictly-lower entries.
            if (ncut <= 2 * n_gt1) {
                lim_val = parallelSelectKthLargest(raw_ss, (ncut + 1) / 2, true, np);
            } else if (ncut <= 2 * n_gt1 + static_cast<iExt>(nn)) {
                lim_val = 1.0;
            } else {
                lim_val = parallelSelectKthLargest(raw_ss, (ncut - static_cast<iExt>(nn) + 1) / 2, true, np);
            }
            keep_all = false;
            strict_gt = false;
            keep_diag = (1.0 >= lim_val);
        }
    }

    assembleSymPairFromLower(nn, low_ptr, raw_row, raw_ss, E_nz,
                             need_patt, keep_all, strict_gt, lim_val, keep_diag, np,
                             out_S, out_Sp);
}

} // namespace

// [S, S_patt] = MEX_cptSoC(socType, tau, A, TV, np)
// socType: 0=DOM, 1=CLA, 2=CLANSY, 3=AFF
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 5 || (nlhs != 1 && nlhs != 2)) {
        mexErrMsgIdAndTxt("MEX_cptSoC:badArgCount",
                          "Expected 5 inputs and 1 or 2 outputs.");
    }
    if (!mxIsSparse(prhs[2]) || mxIsComplex(prhs[2]) || !mxIsDouble(prhs[2])) {
        mexErrMsgIdAndTxt("MEX_cptSoC:badMatrix",
                          "A must be a sparse real double matrix.");
    }

    const int socType = static_cast<int>(mxGetScalar(prhs[0]));
    const double tau  = mxGetScalar(prhs[1]);
    const mxArray *A  = prhs[2];
    const mxArray *TV = prhs[3];
    const int np      = std::max(1, static_cast<int>(mxGetScalar(prhs[4])));
    const bool need_patt = (nlhs >= 2);

    const iReg nn = static_cast<iReg>(mxGetM(A));
    if (static_cast<iReg>(mxGetN(A)) != nn) {
        mexErrMsgIdAndTxt("MEX_cptSoC:notSquare", "A must be square.");
    }

    if (nn == 0) {
        plhs[0] = makeEmptySparse(0, 0);
        if (need_patt) plhs[1] = makeEmptySparse(0, 0);
        return;
    }

    mxArray *out_S  = nullptr;
    mxArray *out_Sp = nullptr;

    switch (socType) {
        case 0:
            computeDOM(tau, A, need_patt, np, out_S, out_Sp);
            break;
        case 1:
            computeCLA(tau, A, need_patt, np, out_S, out_Sp);
            break;
        case 2:
            computeCLANSY(tau, A, need_patt, np, out_S, out_Sp);
            break;
        case 3:
            computeAFF(tau, A, TV, need_patt, np, out_S, out_Sp);
            break;
        default:
            mexErrMsgIdAndTxt("MEX_cptSoC:badSoCType",
                              "socType must be 0 (DOM), 1 (CLA), 2 (CLANSY), or 3 (AFF).");
    }

    plhs[0] = out_S;
    if (need_patt) plhs[1] = out_Sp;
}
