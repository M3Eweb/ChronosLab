#pragma once

#include "precision.h"

template <typename T>
inline void SWAP(T &a, T &b) {
    T tmp = a;
    a = b;
    b = tmp;
}

inline void swapi(iReg &a, iReg &b) {
    SWAP(a, b);
}

inline void swapr(rExt &a, rExt &b) {
    SWAP(a, b);
}
