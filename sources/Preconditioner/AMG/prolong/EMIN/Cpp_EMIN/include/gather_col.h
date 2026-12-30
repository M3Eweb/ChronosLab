#pragma once

#include "precision.h"

void gather_col(const iReg nn, const iExt offset, const iReg *indices, const iReg len,
                const iReg *jcol, const rExt *coef, iReg &n_added, iExt *ja_out,
                rExt *coef_out);
