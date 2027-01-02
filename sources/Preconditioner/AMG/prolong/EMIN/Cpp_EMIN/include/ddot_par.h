#pragma once

#include "precision.h"

rExt ddot_par(const int np, const iExt nn, const rExt *RESTRICT x,
              const rExt *RESTRICT y, rExt *RESTRICT reduc);
