#pragma once

#include "precision.h"

void gather_f(const iReg nn, const iReg *indices, const iReg len, const iReg *jcol,
              const rExt *coef, rExt *vec_f);
