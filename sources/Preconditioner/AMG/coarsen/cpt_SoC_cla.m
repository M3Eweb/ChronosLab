function [S,S_patt] = cpt_SoC_cla(tau,A,verb,np)
%-----------------------------------------------------------------------------------------
%
% Function to compute classical strength of connection.
%
% Input
%
% tau        drop tolerance to remove weak connections
% A          system matrix
% verb       verbosity flag
% np         number of OpenMP threads
%
% Output
%
% S          filtered SoC matrix
% S_patt     SoC matrix with 1 indicating strong connections and -1 elsewhere
%
%-----------------------------------------------------------------------------------------

if verb
   fprintf('Computing SoC\n')
end

if nargout >= 2
   [S,S_patt] = MEX_cptSoC(1,tau,A,[],np);
else
   S = MEX_cptSoC(1,tau,A,[],np);
end

if verb
   nn = size(S,1);
   fprintf('Average NNZR after filtering: %f\n',nnz(S)/nn)
   fprintf('# of S off-diagonal entries:    %10d\n',nnz(S)-nn);
   fprintf('S density over A:    %10.2f\n',(nnz(S)-nn)/(nnz(A)-nn));
end

return
