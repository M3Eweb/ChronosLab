function [mat_I,c_mark] = cpt_ProlMEX_BAMG(level,params,nn_C,fcnodes,mat_S,TV,verb)
%------------------------------------------------------------------------------------------
%
% Computes the prolongation using the BAMG algorithm
%
% MEX Wrapper function
%
% Input
%
% level:    level number (starting from 1)
% params:   structure for BAMG .np        --> number of omp threads
%                              .itmax_vol --> max iteration for maxVol
%                              .dist_min  --> min distance for interpolation
%                              .dist_max  --> max distance for interpolation
%                              .mmax      --> max number of interpolatory points for
%                                             each F node (NOT USED YET)
%                              .maxcond   --> maximum conditioning bound
%                              .maxrownrm --> max norm in each mat_I row
%                              .tol_vol   --> exit tolerance for max vol iteration
%                              .eps_prol  --> accuracy in the Least Square interpolation
% nn_C:     number of COARSE nodes
% mat_S:    SoC matrix
% fcnodes:  FINE/COARSE partition
% TV:       test vector space
%
% Output
%
% mat_I:    prolongation matrix
% c_mark:   marker for nodes to be promoted
%
%------------------------------------------------------------------------------------------

is_c = fcnodes > 0;
fcnodes(is_c) = 0:sum(is_c)-1;
fcnodes(~is_c) = -1;

nn_I = size(mat_S, 1);
ntv  = size(TV, 2);

p = chronos_precision();
[mat_I, c_mark] = cpt_Prolongation_BAMG(level, params.np, params.itmax_Vol, ...
    params.dist_min, params.dist_max, ntv, params.maxcond, params.maxrownrm, ...
    params.tol_Vol, params.eps_prol, mat_S, ntv, cast(fcnodes, p.iReg), ...
    TV, nn_I, nn_C, double(verb));

return
