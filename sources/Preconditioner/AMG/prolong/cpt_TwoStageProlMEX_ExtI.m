function [P] = cpt_TwoStageProlMEX_ExtI(param,Clist,Fclist,Fflist,A,S_patt)

nC  = numel(Clist);
nFc = numel(Fclist);
nn  = size(A, 1);

fcn1 = -2 * ones(nn, 1);
fcn1(Clist) = 1;
fcn1(Fclist) = 1;
fcn1(Fflist) = -1;
c_mask1 = (fcn1 > 0);
fcn1(c_mask1) = (0:sum(c_mask1)-1)';
nn_I1 = nC + nFc + sum(fcn1 == -1);

fcn2 = -2 * ones(nn, 1);
fcn2(Clist) = 1;
fcn2(Fclist) = -1;
c_mask2 = (fcn2 > 0);
fcn2(c_mask2) = (0:sum(c_mask2)-1)';
nn_I2 = nC + sum(fcn2 == -1);

p = chronos_precision();
[P1, P2] = cpt_Prolongation_EXTI(0, param.np, A, S_patt, ...
    cast(fcn1, p.iReg), nn_I1, nC + nFc, ...
    cast(fcn2, p.iReg), nn_I2, nC);

P = P1 * P2;
end
