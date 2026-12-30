#pragma once

template <typename INT, typename TYPE>
inline INT bin_search(const TYPE ii, INT iend, const TYPE *const v) {
    INT istart = 0;
    INT pos = iend / 2;
    while (iend - istart > 1) {
        if (v[pos] > ii) {
            iend = pos;
        } else {
            istart = pos;
        }
        pos = (istart + iend) / 2;
    }
    return pos;
}
