#pragma once

#include "precision.h"

rExt mult_K_col(const iReg nn, const iReg *indices, const iReg len, const iReg *jcol,
                const rExt *coef, const rExt *vec_x);
