#pragma once

#include <cmath>
#include "precision.h"
#include "swap.h"

// Sorts x1[0..n-1] in ascending order using 1-based heap indexing.
template <typename Tx, typename Tn>
inline void heapsort(Tx *x1, const Tn n) {
    if (n <= 1) return;

    for (Tn node = 2; node <= n; ++node) {
        Tn i = node;
        Tn j = i / 2;
        while (x1[j - 1] < x1[i - 1]) {
            SWAP(x1[j - 1], x1[i - 1]);
            i = j;
            j = i / 2;
            if (i == 1) break;
        }
    }

    for (Tn i = n; i > 1; --i) {
        SWAP(x1[i - 1], x1[0]);
        Tn k = i - 1;
        Tn ik = 1;
        Tn jk = 2;
        if (k >= 3 && x1[2] > x1[1]) jk = 3;
        while (jk <= k && x1[jk - 1] > x1[ik - 1]) {
            SWAP(x1[jk - 1], x1[ik - 1]);
            ik = jk;
            jk = ik * 2;
            if (jk + 1 <= k && x1[jk] > x1[jk - 1]) jk = jk + 1;
        }
    }
}

// Sorts x1[0..n-1] in ascending order and permutes x2[0..n-1] accordingly.
template <typename Ti, typename Tr, typename Tn>
inline void ir_heapsort(Ti *RESTRICT x1, Tr *RESTRICT x2, const Tn n) {
    if (n <= 1) return;

    for (Tn node = 2; node <= n; ++node) {
        Tn i = node;
        Tn j = i / 2;
        while (x1[j - 1] < x1[i - 1]) {
            SWAP(x1[j - 1], x1[i - 1]);
            SWAP(x2[j - 1], x2[i - 1]);
            i = j;
            j = i / 2;
            if (i == 1) break;
        }
    }

    for (Tn i = n; i > 1; --i) {
        SWAP(x1[i - 1], x1[0]);
        SWAP(x2[i - 1], x2[0]);
        Tn k = i - 1;
        Tn ik = 1;
        Tn jk = 2;
        if (k >= 3 && x1[2] > x1[1]) jk = 3;
        while (jk <= k && x1[jk - 1] > x1[ik - 1]) {
            SWAP(x1[jk - 1], x1[ik - 1]);
            SWAP(x2[jk - 1], x2[ik - 1]);
            ik = jk;
            jk = ik * 2;
            if (jk + 1 <= k && x1[jk] > x1[jk - 1]) jk = jk + 1;
        }
    }
}

// Sorts x1[0..n-1] in ascending order of std::fabs(x1) and permutes x2[0..n-1] accordingly.
template <typename Tr, typename Ti, typename Tn>
inline void abs_ri_heapsort(Tr *RESTRICT x1, Ti *RESTRICT x2, const Tn n) {
    if (n <= 1) return;

    for (Tn node = 2; node <= n; ++node) {
        Tn i = node;
        Tn j = i / 2;
        while (std::fabs(x1[j - 1]) < std::fabs(x1[i - 1])) {
            SWAP(x1[j - 1], x1[i - 1]);
            SWAP(x2[j - 1], x2[i - 1]);
            i = j;
            j = i / 2;
            if (i == 1) break;
        }
    }

    for (Tn i = n; i > 1; --i) {
        SWAP(x1[i - 1], x1[0]);
        SWAP(x2[i - 1], x2[0]);
        Tn k = i - 1;
        Tn ik = 1;
        Tn jk = 2;
        if (k >= 3 && std::fabs(x1[2]) > std::fabs(x1[1])) jk = 3;
        while (jk <= k && std::fabs(x1[jk - 1]) > std::fabs(x1[ik - 1])) {
            SWAP(x1[jk - 1], x1[ik - 1]);
            SWAP(x2[jk - 1], x2[ik - 1]);
            ik = jk;
            jk = ik * 2;
            if (jk + 1 <= k && std::fabs(x1[jk]) > std::fabs(x1[jk - 1])) jk = jk + 1;
        }
    }
}
