function mat_I = cpt_ProlMEX_Classical(params,nn_C,fcnodes,mat_S,mat_A)
%------------------------------------------------------------------------------------------
%
% Computes the prolongation using the Classical algorithm
%
% MEX Wrapper function
%
% Input
%
% params:   structure for CLASSICAL .np        --> number of omp threads
% nn_C:     number of COARSE nodes
% fcnodes:  FINE/COARSE partition
% mat_S:    SoC matrix
% mat_A:    system matrix
%
%------------------------------------------------------------------------------------------

is_c = fcnodes > 0;
fcnodes(is_c) = (0:sum(is_c)-1)';
fcnodes(~is_c) = -1;

nn_I = size(mat_A, 1);
p = chronos_precision();
mat_I = cpt_Prolongation_Classical(0, params.np, mat_A, mat_S, cast(fcnodes, p.iReg), nn_I, nn_C);

return
