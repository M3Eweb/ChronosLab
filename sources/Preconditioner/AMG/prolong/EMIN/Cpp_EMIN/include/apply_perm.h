#pragma once

#include "precision.h"

void apply_perm(const int np, const iExt nn, const iExt *perm, const rExt *vec_in,
                rExt *vec_out);
