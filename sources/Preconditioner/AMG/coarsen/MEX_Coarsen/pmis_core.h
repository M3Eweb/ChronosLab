#pragma once

#include "mex_csc_csr.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <omp.h>
#include <vector>

namespace chronos_pmis {

inline double splitmix64ToUnitDouble(uint64_t seed, uint64_t idx)
{
    uint64_t z = seed + (idx + 1ULL) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

inline void buildSymPattern(iReg nn,
                            const mxArray *S,
                            int np,
                            std::vector<iExt> &sym_ptr,
                            std::vector<iReg> &sym_idx)
{
    std::vector<iExt> tr_ptr;
    std::vector<iReg> tr_idx;
    chronos_mex::cscToCsrPattern(S, np, tr_ptr, tr_idx, true, true);

    const mwIndex *jc = mxGetJc(S);
    const mwIndex *ir = mxGetIr(S);
    const double  *pr = mxGetDoubles(S);

    std::vector<iExt> sym_cnt(static_cast<std::size_t>(nn), 0);
    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        mwIndex ka = jc[j];
        const mwIndex ke = jc[j + 1];
        iExt tb = tr_ptr[j];
        const iExt te = tr_ptr[j + 1];
        iExt cnt = 0;

        while (ka < ke || tb < te) {
            while (ka < ke && (static_cast<iReg>(ir[ka]) == j || pr[ka] == 0.0)) ka++;
            if (ka >= ke && tb >= te) break;
            if (ka >= ke) {
                tb++;
            } else if (tb >= te) {
                ka++;
            } else {
                const iReg a = static_cast<iReg>(ir[ka]);
                const iReg b = tr_idx[tb];
                if (a < b) {
                    ka++;
                } else if (b < a) {
                    tb++;
                } else {
                    ka++;
                    tb++;
                }
            }
            cnt++;
        }
        sym_cnt[j] = cnt;
    }

    sym_ptr.assign(static_cast<std::size_t>(nn) + 1, 0);
    for (iReg j = 0; j < nn; ++j) sym_ptr[j + 1] = sym_ptr[j] + sym_cnt[j];
    sym_idx.resize(static_cast<std::size_t>(sym_ptr[nn]));

    #pragma omp parallel for schedule(static) num_threads(np)
    for (iReg j = 0; j < nn; ++j) {
        mwIndex ka = jc[j];
        const mwIndex ke = jc[j + 1];
        iExt tb = tr_ptr[j];
        const iExt te = tr_ptr[j + 1];
        iExt dst = sym_ptr[j];

        while (ka < ke || tb < te) {
            while (ka < ke && (static_cast<iReg>(ir[ka]) == j || pr[ka] == 0.0)) ka++;
            if (ka >= ke && tb >= te) break;
            iReg out_val = 0;
            if (ka >= ke) {
                out_val = tr_idx[tb++];
            } else if (tb >= te) {
                out_val = static_cast<iReg>(ir[ka++]);
            } else {
                const iReg a = static_cast<iReg>(ir[ka]);
                const iReg b = tr_idx[tb];
                if (a < b) {
                    out_val = a;
                    ka++;
                } else if (b < a) {
                    out_val = b;
                    tb++;
                } else {
                    out_val = a;
                    ka++;
                    tb++;
                }
            }
            sym_idx[dst++] = out_val;
        }
    }
}

template <typename PtrT, typename IdxT>
inline void runLubyPMIS(iReg nn,
                        const PtrT *jc,
                        const IdxT *ir,
                        const double *pr,
                        bool isSymS,
                        const std::vector<iExt> &sym_ptr,
                        const std::vector<iReg> &sym_idx,
                        std::unique_ptr<std::atomic<int8_t>[]> &state,
                        const std::vector<double> &w,
                        int np)
{
    std::vector<iReg> active;
    active.reserve(static_cast<std::size_t>(nn));
    for (iReg i = 0; i < nn; ++i) {
        if (state[static_cast<std::size_t>(i)].load(std::memory_order_relaxed) == 0) {
            active.push_back(i);
        }
    }

    std::vector<unsigned char> is_max;
    std::vector<iReg> next_active;
    next_active.reserve(active.size());
    std::vector<std::vector<iReg>> thr_keep(static_cast<std::size_t>(np));
    std::vector<iReg> thr_off(static_cast<std::size_t>(np) + 1, 0);

    while (!active.empty()) {
        const iReg na = static_cast<iReg>(active.size());
        if (static_cast<iReg>(is_max.size()) < na) {
            is_max.resize(static_cast<std::size_t>(na));
        }

        #pragma omp parallel num_threads(np)
        {
            #pragma omp for schedule(dynamic, 256)
            for (iReg idx = 0; idx < na; ++idx) {
                const iReg i = active[static_cast<std::size_t>(idx)];
                const double wi = w[i];
                bool max_flag = true;

                if (isSymS) {
                    for (PtrT k = jc[i]; k < jc[i + 1]; ++k) {
                        if (pr && pr[k] == 0.0) continue;
                        const iReg j = static_cast<iReg>(ir[k]);
                        if (j == i) continue;
                        if (state[static_cast<std::size_t>(j)].load(std::memory_order_relaxed) == 0) {
                            const double wj = w[j];
                            if (wj > wi || (wj == wi && j > i)) {
                                max_flag = false;
                                break;
                            }
                        }
                    }
                } else {
                    for (iExt p = sym_ptr[i]; p < sym_ptr[i + 1]; ++p) {
                        const iReg j = sym_idx[p];
                        if (state[static_cast<std::size_t>(j)].load(std::memory_order_relaxed) == 0) {
                            const double wj = w[j];
                            if (wj > wi || (wj == wi && j > i)) {
                                max_flag = false;
                                break;
                            }
                        }
                    }
                }
                is_max[static_cast<std::size_t>(idx)] = max_flag ? 1 : 0;
            }

            #pragma omp for schedule(dynamic, 256)
            for (iReg idx = 0; idx < na; ++idx) {
                if (!is_max[static_cast<std::size_t>(idx)]) continue;
                const iReg i = active[static_cast<std::size_t>(idx)];
                state[static_cast<std::size_t>(i)].store(1, std::memory_order_relaxed);
                for (PtrT k = jc[i]; k < jc[i + 1]; ++k) {
                    if (pr && pr[k] == 0.0) continue;
                    const iReg j = static_cast<iReg>(ir[k]);
                    if (j != i) {
                        state[static_cast<std::size_t>(j)].store(-1, std::memory_order_relaxed);
                    }
                }
            }
        }

        if (np > 1 && na >= 8192) {
            iReg n_next = 0;
            int nth_used = np;
            #pragma omp parallel num_threads(np)
            {
                const int tid = omp_get_thread_num();
                const int nth = omp_get_num_threads();
                #pragma omp single
                nth_used = nth;

                std::vector<iReg> &local = thr_keep[static_cast<std::size_t>(tid)];
                local.clear();
                #pragma omp for schedule(static)
                for (iReg idx = 0; idx < na; ++idx) {
                    const iReg i = active[static_cast<std::size_t>(idx)];
                    if (state[static_cast<std::size_t>(i)].load(std::memory_order_relaxed) == 0) {
                        local.push_back(i);
                    }
                }
                #pragma omp single
                {
                    thr_off[0] = 0;
                    for (int t = 0; t < nth_used; ++t) {
                        thr_off[t + 1] = thr_off[t] + static_cast<iReg>(thr_keep[static_cast<std::size_t>(t)].size());
                    }
                    n_next = thr_off[nth_used];
                    next_active.resize(static_cast<std::size_t>(n_next));
                }
                const std::vector<iReg> &src = thr_keep[static_cast<std::size_t>(tid)];
                const iReg dst = thr_off[tid];
                for (iReg k = 0; k < static_cast<iReg>(src.size()); ++k) {
                    next_active[static_cast<std::size_t>(dst + k)] = src[static_cast<std::size_t>(k)];
                }
            }
        } else {
            next_active.clear();
            for (iReg idx = 0; idx < na; ++idx) {
                const iReg i = active[static_cast<std::size_t>(idx)];
                if (state[static_cast<std::size_t>(i)].load(std::memory_order_relaxed) == 0) {
                    next_active.push_back(i);
                }
            }
        }
        active.swap(next_active);
    }
}

} // namespace chronos_pmis
