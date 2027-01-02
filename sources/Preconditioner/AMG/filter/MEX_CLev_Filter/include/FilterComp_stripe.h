#pragma once

#include <algorithm>
#include "lapacke.h"
#include "precision.h"
#include "swap.h"
#include "heapsort.hpp"
#include "bin_search.h"

int FilterComp_stripe(const rExt tau, const iReg shift, const iReg nrows,
                      const iReg nrows_A, iExt *iat_A, iReg *ja_A, rExt *coef_A,
                      const iExt nt_patt, const iExt *iat_patt, const iReg *ja_patt,
                      const iReg ntv, const rExt *const *TV, iExt &nt_AC_loc,
                      iExt *&iat_out, iReg *&ja_out, rExt *&coef_out);
