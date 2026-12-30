#pragma once

#include "precision.h"

void find_dist2CC(const iReg n_bad_FS, const iReg *const ind_bad_FS, const iReg *const ja_FS,
                  const iExt *const iat_A, const iReg *const ja_A, const rExt *const coef_A,
                  const iReg *const coef_S, const iReg *const fcnodes,
                  iReg &n_CC_2, iReg *const ja_CC_2, rExt *const coef_CC_2, iReg *const deg_CC_2);
