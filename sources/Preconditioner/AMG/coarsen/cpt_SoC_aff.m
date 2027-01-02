function [S,S_patt] = cpt_SoC_aff(tau,A,S_patt,TV,verb,np)
%-----------------------------------------------------------------------------------------
%
% Function to compute affinity-based strength of connection.
%
% Input
%
% tau        >= 0 --->  drop tolerance to remove weak connections
%            <  0 --->  avg number of connections per row to keep in filtered SoC
% A          system matrix
% S_patt     sparsity pattern containing every possible connection
% TV         test space used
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
   fprintf('Filtering SoC\n');
end

if nargout >= 2
   [S,S_patt] = MEX_cptSoC(3,tau,S_patt,TV,np);
else
   S = MEX_cptSoC(3,tau,S_patt,TV,np);
end

if verb
   nn = size(S,1);
   fprintf('End Filtering SoC\n')
   fprintf('NNZR(Sf) %10.2f\n',nnz(S)/nn);
   fprintf('S density over A:    %10.2f\n',(nnz(S)-nn)/(nnz(A)-nn));
end

return
