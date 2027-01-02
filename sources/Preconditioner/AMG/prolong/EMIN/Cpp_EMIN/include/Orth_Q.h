#pragma once

#include "precision.h"

void Orth_Q(const int np, const iReg nn, const iReg ntv, const iExt *RESTRICT iat_patt,
            const rExt *RESTRICT mat_Q, const rExt *RESTRICT v_in,
            rExt *RESTRICT v_ntv, rExt *RESTRICT v_out);
