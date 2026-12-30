#pragma once

#include "precision.h"

void mvjcol(const iReg firstrow, const iReg nrows, const iExt *RESTRICT iat,
            const iReg *RESTRICT ja, iReg *RESTRICT ja_T, iExt *RESTRICT punt,
            iExt *RESTRICT perm);
