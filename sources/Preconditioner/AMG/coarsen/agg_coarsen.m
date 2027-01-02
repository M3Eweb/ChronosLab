function [fcnode,Clist,Fclist,Fflist,S,S_patt] = agg_coarsen(param,A,smootherOp,TV,verb,isSymA,np)
%-----------------------------------------------------------------------------------------
%
% Function to create the coarse space as a Fine/Coarse indicator and the lists of fine and
% coarse nodes
%
% Input
%
% param:    parameters controlling coarsening  .SoC_type ---> type of SoC (affinity,
%                                                             classical, classical NSY,
%                                                             diagonal dominance,
%                                                             algebraic distance
%                                              .tau ---> drop tolerance for strong
%                                                        connections or avg nonzero per
%
% A:           original system matrix
% smootherOp:  smoother operator
% TV:          test space to match
%
% Output
%
% fcnode:   Fine/Coarse indicator (-1 == fine, 1 == coarse)
% Clist:    list of coarse nodes
% Fclist:   list of fine/coarse nodes (coarse in the first stage)
% Fflist:   list of fine nodes (fine from the first stage)
% S:        strong connections matrix
% S_patt:   pattern of the strong connections
%
%-----------------------------------------------------------------------------------------

% Extract parameters
SoC_type = param.SoC_type;
tau      = param.tau;

% Find Dirichlet nodes
[CFc_Ff_node,ndir] = mark_isolated_nodes(A,np);

need_patt = (nargout >= 6);
switch upper(SoC_type)
   case 'AFF'
      if need_patt
         [S,S_patt] = cpt_SoC_aff(tau,A,A,TV,verb,np);
      else
         S = cpt_SoC_aff(tau,A,A,TV,verb,np);
      end
      isSymS = true;
   case 'CLA'
      if need_patt
         [S,S_patt] = cpt_SoC_cla(tau,A,verb,np);
      else
         S = cpt_SoC_cla(tau,A,verb,np);
      end
      isSymS = isSymA;
   case 'CLANSY'
      if need_patt
         [S,S_patt] = cpt_SoC_nsyCla(tau,A,verb,np);
      else
         S = cpt_SoC_nsyCla(tau,A,verb,np);
      end
      isSymS = false;
   case 'DOM'
      if need_patt
         [S,S_patt] = cpt_SoC_dom(tau,A,verb,np);
      else
         S = cpt_SoC_dom(tau,A,verb,np);
      end
      isSymS = isSymA && (tau >= 0);
   case 'ALG'
      if need_patt
         [S,S_patt] = cpt_SoC_AlgDist(tau,smootherOp,A,verb);
      else
         S = cpt_SoC_AlgDist(tau,smootherOp,A,verb);
      end
      isSymS = isSymA && (tau >= 0);
   otherwise
      err_msg = [SoC_type ' is not a valid key for SoC'];
      error(err_msg);
end
if verb
   fprintf('NNZR of original matrix:     %10.2f\n',nnz(A)/size(A,1)-1);
   fprintf('NNZR of filtered SoC matrix: %10.2f\n',(nnz(S)-nnz(diag(S)))/size(S,1));
end

% Fused two-stage parallel Luby PMIS and distance-two graph
nn = size(S,1);
[fcnode, Clist, Fclist, Fflist] = MEX_aggPMIS(S, CFc_Ff_node, isSymS, np, rand(nn,1), randi(2^31 - 1));

if verb
   fprintf('# of Dirichlet nodes: %10d\n',ndir);
end

return
