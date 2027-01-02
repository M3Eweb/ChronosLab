function [fcnode, clist, flist, S_sym] = cpt_PMIS(S, fcnode, verb, isSymS, np)

rand_vec = rand(size(S,1), 1);

tic;
if nargout >= 4
   [fcnode, clist, flist, S_sym] = MEX_cptPMIS(S, fcnode, isSymS, np, rand_vec);
else
   [fcnode, clist, flist] = MEX_cptPMIS(S, fcnode, isSymS, np, rand_vec);
end
time = toc;

if verb
   fprintf('Time for MIS: %f\n', time);
end

return
