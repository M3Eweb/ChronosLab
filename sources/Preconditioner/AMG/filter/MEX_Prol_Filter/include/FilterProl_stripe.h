#pragma once

#include <algorithm>
#include "lapacke.h"
#include "precision.h"
#include "abs_norm.h"
#include "heapsort.hpp"

int FilterProl_stripe(const rExt perc, const rExt tol, const iReg firstrow,
                      const iReg nrows, const iReg nn_P, iExt *iat_P, iReg *ja_P,
                      rExt *coef_P, const iReg ntv, const rExt *const *TV,
                      iExt &nt_PF_loc, iExt *&iat_PF, iReg *&ja_PF, rExt *&coef_PF);
