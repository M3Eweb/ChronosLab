function mat_I = cpt_ProlMEX_EXTI(params,nn_C,fcnodes,mat_S,mat_A)
%------------------------------------------------------------------------------------------
%
% Computes the prolongation using the Extended + I algorithm (see De Sterk et al.,
% "Distance-two interpolation for parallel algebraic multigrid", Numerical Linear Algebra
% with applications,15, pp. 115-139, 2008).
%
% MEX Wrapper function
%
% Input
%
% params:     structure for EXTI .np        --> number of omp threads
% nn_C:       number of COARSE nodes
% fcnodes:    FINE/COARSE partition
% mat_S:      SoC matrix
% mat_A:      system matrix
%
%------------------------------------------------------------------------------------------

c_mask = (fcnodes > 0);
fcnodes(c_mask) = (0:sum(c_mask)-1)';
nn_I = nn_C + sum(fcnodes == -1);

p = chronos_precision();
mat_I = cpt_Prolongation_EXTI(0, params.np, mat_A, mat_S, cast(fcnodes, p.iReg), nn_I, nn_C);
end
