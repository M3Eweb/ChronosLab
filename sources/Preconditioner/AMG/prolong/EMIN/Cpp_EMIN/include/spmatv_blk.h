#pragma once

#include "precision.h"

void spmatv_blk(const int np, const iReg nblk, const iExt *RESTRICT pt_blk,
                const iExt *RESTRICT iat, const iReg *RESTRICT ja,
                const rExt *RESTRICT coef, const rExt *RESTRICT v_in,
                rExt *RESTRICT v_out);
