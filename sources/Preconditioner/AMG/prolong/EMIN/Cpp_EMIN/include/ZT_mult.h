#pragma once

#include "precision.h"

void ZT_mult(const int np, const iReg nblk, const iReg ntv, const iExt *pt_blk,
             const iExt *pt_Z, const iReg *pt_col_Z, const rExt *mat_Z,
             const rExt *vec_in, rExt *vec_out);
