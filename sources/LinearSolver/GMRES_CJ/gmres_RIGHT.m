function [x,flag,relres,iter,resvec] = gmres_RIGHT(A,b,restart,tol,maxit,M1,M2,x,verb,varargin)
%GMRES_RIGHT   Right-preconditioned Generalized Minimum Residual Method.
%   X = GMRES_RIGHT(A,B) attempts to solve the system of linear equations
%   A*X = B for X. The N-by-N coefficient matrix A must be square and the
%   right hand side column vector B must have length N. This uses the
%   unrestarted method with MIN(N,10) total iterations.
%
%   X = GMRES_RIGHT(AFUN,B) accepts a function handle AFUN instead of the
%   matrix A. AFUN(X) accepts a vector input X and returns the matrix-vector
%   product A*X. In all of the following syntaxes, you can replace A by
%   AFUN.
%
%   X = GMRES_RIGHT(A,B,RESTART) restarts the method every RESTART
%   iterations. If RESTART is N or [] then GMRES_RIGHT uses the unrestarted
%   method as above.
%
%   X = GMRES_RIGHT(A,B,RESTART,TOL) specifies the tolerance of the method.
%   If TOL is [] then GMRES_RIGHT uses the default, 1e-6.
%
%   X = GMRES_RIGHT(A,B,RESTART,TOL,MAXIT) specifies the maximum number of
%   outer iterations. Note: the total number of iterations is RESTART*MAXIT.
%   If MAXIT is [] then GMRES_RIGHT uses the default, MIN(CEIL(N/RESTART),10).
%   If RESTART is N or [] then the total number of iterations is MAXIT.
%
%   X = GMRES_RIGHT(A,B,RESTART,TOL,MAXIT,M) and
%   X = GMRES_RIGHT(A,B,RESTART,TOL,MAXIT,M1,M2) use right preconditioner M
%   or M=M1*M2 and effectively solve A*inv(M)*Y = B with X = inv(M)*Y. If M
%   is [] then a preconditioner is not applied. M may be a function handle
%   returning M\X.
%
%   X = GMRES_RIGHT(A,B,RESTART,TOL,MAXIT,M1,M2,X0) specifies the initial
%   guess. If X0 is [] then GMRES_RIGHT uses the default, an all zero vector.
%
%   X = GMRES_RIGHT(A,B,RESTART,TOL,MAXIT,M1,M2,X0,VERB) controls periodic
%   residual printing (default true).
%
%   [X,FLAG] = GMRES_RIGHT(A,B,...) also returns a convergence FLAG:
%    0 GMRES_RIGHT converged to the desired tolerance TOL within MAXIT iterations.
%    1 GMRES_RIGHT iterated MAXIT times but did not converge.
%    2 preconditioner M was ill-conditioned.
%    3 GMRES_RIGHT stagnated or broke down.
%
%   [X,FLAG,RELRES] = GMRES_RIGHT(A,B,...) also returns the unpreconditioned
%   relative residual NORM(B-A*X)/NORM(B). If FLAG is 0, then RELRES <= TOL.
%
%   [X,FLAG,RELRES,ITER] = GMRES_RIGHT(A,B,...) also returns both the outer
%   and inner iteration numbers at which X was computed: 0 <= ITER(1) <= MAXIT
%   and 0 <= ITER(2) <= RESTART.
%
%   [X,FLAG,RELRES,ITER,RESVEC] = GMRES_RIGHT(A,B,...) also returns a vector
%   of unpreconditioned residual norms at each inner iteration, including
%   NORM(B-A*X0), updated with the true residual norm NORM(B-A*X) whenever X
%   is explicitly formed (early convergence checks and restarts).
%
%   References
%   H.F. Walker, "Implementation of the GMRES Method Using Householder
%   Transformations", SIAM J. Sci. Comp. Vol 9. No 1. January 1988.
%
%   Adapted from MATLAB's native GMRES (Copyright 1984-2022 The MathWorks, Inc.).

if nargin < 2
    error(message('MATLAB:gmres:NumInputs'));
end

% Determine whether A is a matrix or a function
[atype,afun] = iterchk(A);
if strcmp(atype,'matrix')
    [m,n] = size(A);
    if (m ~= n)
        error(message('MATLAB:gmres:SquareMatrix'));
    end
    if ~isequal(size(b),[m,1])
        error(message('MATLAB:gmres:VectorSize', m));
    end
else
    m = size(b,1);
    n = m;
    if ~iscolumn(b)
        error(message('MATLAB:gmres:Vector'));
    end
end

% Assign default values to unspecified parameters
if (nargin < 3) || isempty(restart) || (restart == n)
    restarted = false;
else
    restarted = true;
    restart = max(restart, 0);
end
if (nargin < 4) || isempty(tol)
    tol = 1e-6;
end
warned = 0;
if tol < eps
    warning(message('MATLAB:gmres:tooSmallTolerance'));
    warned = 1;
    tol = eps;
elseif tol >= 1
    warning(message('MATLAB:gmres:tooBigTolerance'));
    warned = 1;
    tol = 1-eps;
end
if (nargin < 5) || isempty(maxit)
    if restarted
        maxit = min(ceil(n/restart),10);
    else
        maxit = min(n,10);
    end
end
maxit = max(maxit, 0);

if nargin < 9
    verb = true;
end

if restarted
    outer = maxit;
    if restart > n
        warning(message('MATLAB:gmres:tooManyInnerItsRestart',restart, n));
        restart = n;
    end
    inner = restart;
else
    outer = 1;
    if maxit > n
        warning(message('MATLAB:gmres:tooManyInnerItsMaxit',maxit, n));
        maxit = n;
    end
    inner = maxit;
end

% Check for all zero right hand side vector
n2b = norm(b);
if (n2b == 0)
    x = zeros(n,1);
    flag = 0;
    relres = 0;
    iter = [0 0];
    resvec = 0;
    if (nargout < 2)
        itermsg('gmres',tol,maxit,0,flag,iter,NaN);
    end
    return
end

if ((nargin >= 6) && ~isempty(M1))
    existM1 = 1;
    [m1type,m1fun] = iterchk(M1);
    if strcmp(m1type,'matrix')
        if ~isequal(size(M1),[m,m])
            error(message('MATLAB:gmres:PreConditioner1Size', m));
        end
    end
else
    existM1 = 0;
    m1type = 'matrix';
end

if ((nargin >= 7) && ~isempty(M2))
    existM2 = 1;
    [m2type,m2fun] = iterchk(M2);
    if strcmp(m2type,'matrix')
        if ~isequal(size(M2),[m,m])
            error(message('MATLAB:gmres:PreConditioner2Size', m));
        end
    end
else
    existM2 = 0;
    m2type = 'matrix';
end

if ((nargin >= 8) && ~isempty(x))
    if ~isequal(size(x),[n,1])
        error(message('MATLAB:gmres:XoSize', n));
    end
else
    x = zeros(n,1);
end

if ((nargin > 9) && strcmp(atype,'matrix') && ...
        strcmp(m1type,'matrix') && strcmp(m2type,'matrix'))
    error(message('MATLAB:gmres:TooManyInputs'));
end

% Set up solver state and stopping thresholds
flag = 1;
xmin = x;
imin = 0;
jmin = 0;
tolb = tol * n2b;
evalxm = 0;
stag = 0;
moresteps = 0;
maxmsteps = max(1, min([floor(n/50), 5, max(1, n - inner)]));
maxstagsteps = 3;

r = b - iterapp('mtimes',afun,atype,x,varargin{:});
normr = norm(r);
if (normr <= tolb)
    flag = 0;
    relres = normr / n2b;
    iter = [0 0];
    resvec = normr;
    if (nargout < 2)
        itermsg('gmres',tol,maxit,[0 0],flag,iter,relres);
    end
    return
end

resvec = zeros(inner*outer+1,1);
residx = 1;
resvec(residx) = normr;
% Track best iterate strictly from explicitly evaluated true residuals ||b - A*x||
normrmin = normr;
normr_act = normr;

% Preallocate Givens rotations and Householder Arnoldi workspace
J = zeros(2,inner);
U = zeros(n,min(inner+1,n));
R = zeros(inner,inner);
w = zeros(inner+1,1);

for outiter = 1 : outer
    % Construct first Householder reflector u = r + sign(r(1))*||r||*e1
    u = r;
    normr = norm(r);
    beta = scalarsign(r(1))*normr;
    u(1) = u(1) + beta;
    u = u / norm(u);

    U(:,1) = u;
    w(1) = -beta;

    for initer = 1 : inner
        % Form Krylov basis vector v = P1*P2*...*Pj*ej
        v = -2*(u(initer)')*u;
        v(initer) = v(initer) + 1;
        for k = (initer-1):-1:1
            Utemp = U(:,k);
            v = v - Utemp*(2*(Utemp'*v));
        end
        v = v/norm(v);

        % Apply right preconditioner M^{-1} = M2^{-1} M1^{-1}, then A
        if existM1
            v = iterapp('mldivide',m1fun,m1type,v,varargin{:});
            if ~allfinite(v)
                flag = 2;
                break
            end
        end

        if existM2
            v = iterapp('mldivide',m2fun,m2type,v,varargin{:});
            if ~allfinite(v)
                flag = 2;
                break
            end
        end

        v = iterapp('mtimes',afun,atype,v,varargin{:});

        % Apply Householder reflections Pj*...*P1 to A*M^{-1}*v
        for k = 1:initer
            Utemp = U(:,k);
            v = v - Utemp*(2*(Utemp'*v));
        end

        % Determine next Householder reflector P_{j+1}
        happy = false;
        if (initer ~= length(v))
            u = v;
            u(1:initer) = 0;
            alpha = norm(u);
            if (alpha ~= 0)
                alpha = scalarsign(v(initer+1))*alpha;
                u(initer+1) = u(initer+1) + alpha;
                u = u / norm(u);
                U(:,initer+1) = u;
                v(initer+2:end) = 0;
                v(initer+1) = -alpha;
            else
                happy = true;
            end
        end

        % Apply previous Givens rotations to the new Hessenberg column
        for colJ = 1:initer-1
            tmpv = v(colJ);
            v(colJ)   = conj(J(1,colJ))*v(colJ) + conj(J(2,colJ))*v(colJ+1);
            v(colJ+1) = -J(2,colJ)*tmpv + J(1,colJ)*v(colJ+1);
        end

        % Compute current Givens rotation and guard against singular Hessenberg
        if ~(initer == length(v))
            rho = norm(v(initer:initer+1));
            if rho == 0
                initer = initer - 1;
                flag = 3;
                break
            end
            J(:,initer) = v(initer:initer+1)./rho;
            w(initer+1) = -J(2,initer).*w(initer);
            w(initer) = conj(J(1,initer)).*w(initer);
            v(initer) = rho;
            v(initer+1) = 0;
        else
            if v(initer) == 0
                initer = initer - 1;
                flag = 3;
                break
            end
            w(initer+1) = 0;
        end

        R(:,initer) = v(1:inner);

        normr = abs(w(initer+1));
        residx = residx + 1;
        resvec(residx) = normr;
        itnum = (outiter-1)*inner + initer;
        if verb && mod(itnum,10) == 0
            fprintf('%5d %15.6e\n',itnum,normr);
        end

        % Exit inner loop on happy breakdown so the outer loop solves R(1:initer,1:initer)\w
        if happy
            break
        end

        if (normr <= tolb || stag >= maxstagsteps || moresteps)
            if evalxm == 0
                ytmp = R(1:initer,1:initer) \ w(1:initer);
                additive = U(:,initer)*(-2*ytmp(initer)*conj(U(initer,initer)));
                additive(initer) = additive(initer) + ytmp(initer);
                for k = initer-1 : -1 : 1
                    additive(k) = additive(k) + ytmp(k);
                    additive = additive - U(:,k)*(2*(U(:,k)'*additive));
                end
                if existM1
                    additive = iterapp('mldivide',m1fun,m1type,additive,varargin{:});
                    if ~allfinite(additive)
                        flag = 2;
                        residx = residx - 1;
                        break
                    end
                end
                if existM2
                    additive = iterapp('mldivide',m2fun,m2type,additive,varargin{:});
                    if ~allfinite(additive)
                        flag = 2;
                        residx = residx - 1;
                        break
                    end
                end
                % Evaluate stagnation in x-space after applying M^{-1}
                if norm(additive) < eps*norm(x)
                    stag = stag + 1;
                else
                    stag = 0;
                end
                xm = x + additive;
                evalxm = 1;
            elseif evalxm == 1
                if R(initer,initer) == 0
                    initer = initer - 1;
                    residx = residx - 1;
                    flag = 3;
                    break
                end
                addvc = [-(R(1:initer-1,1:initer-1)\R(1:initer-1,initer))*...
                    (w(initer)/R(initer,initer)); w(initer)/R(initer,initer)];
                additive = U(:,initer)*(-2*addvc(initer)*conj(U(initer,initer)));
                additive(initer) = additive(initer) + addvc(initer);
                for k = initer-1 : -1 : 1
                    additive(k) = additive(k) + addvc(k);
                    additive = additive - U(:,k)*(2*(U(:,k)'*additive));
                end
                if existM1
                    additive = iterapp('mldivide',m1fun,m1type,additive,varargin{:});
                    if ~allfinite(additive)
                        flag = 2;
                        residx = residx - 1;
                        break
                    end
                end
                if existM2
                    additive = iterapp('mldivide',m2fun,m2type,additive,varargin{:});
                    if ~allfinite(additive)
                        flag = 2;
                        residx = residx - 1;
                        break
                    end
                end
                % Evaluate stagnation in x-space after applying M^{-1}
                if norm(additive) < eps*norm(xm)
                    stag = stag + 1;
                else
                    stag = 0;
                end
                xm = xm + additive;
            end

            r = b - iterapp('mtimes',afun,atype,xm,varargin{:});
            normr_act = norm(r);
            resvec(residx) = normr_act;

            if normr_act <= normrmin
                normrmin = normr_act;
                imin = outiter;
                jmin = initer;
                xmin = xm;
            end

            if normr_act <= tolb
                x = xm;
                flag = 0;
                iter = [outiter, initer];
                break
            else
                if stag >= maxstagsteps && moresteps == 0
                    stag = 0;
                end
                moresteps = moresteps + 1;
                if moresteps >= maxmsteps
                    if ~warned
                        warning(message('MATLAB:gmres:tooSmallTolerance'));
                    end
                    flag = 3;
                    iter = [outiter, initer];
                    break
                end
            end
        end

        if stag >= maxstagsteps
            flag = 3;
            break
        end
    end

    if isempty(initer)
        initer = 0;
    end

    if flag == 0 || flag == 2
        break
    end

    % Update solution over full inner cycle unless xm was just evaluated on stagnation exit
    if ~(flag == 3 && evalxm == 1)
        idx = initer;
        if idx > 0
            y = R(1:idx,1:idx) \ w(1:idx);
            additive = U(:,idx)*(-2*y(idx)*conj(U(idx,idx)));
            additive(idx) = additive(idx) + y(idx);
            for k = idx-1 : -1 : 1
                additive(k) = additive(k) + y(k);
                additive = additive - U(:,k)*(2*(U(:,k)'*additive));
            end
            if existM1
                additive = iterapp('mldivide',m1fun,m1type,additive,varargin{:});
                if ~allfinite(additive)
                    flag = 2;
                    residx = residx - 1;
                    break
                end
            end
            if existM2
                additive = iterapp('mldivide',m2fun,m2type,additive,varargin{:});
                if ~allfinite(additive)
                    flag = 2;
                    residx = residx - 1;
                    break
                end
            end
            x = x + additive;
        end
        r = b - iterapp('mtimes',afun,atype,x,varargin{:});
        normr_act = norm(r);
        resvec(residx) = normr_act;

        if normr_act <= normrmin
            xmin = x;
            normrmin = normr_act;
            imin = outiter;
            jmin = initer;
        end
    end

    % Reset per-cycle state before next restart
    evalxm = 0;
    moresteps = 0;
    stag = 0;

    if normr_act <= tolb
        flag = 0;
        iter = [outiter, initer];
        break
    end
    if flag == 3
        break
    end
end

if isempty(outiter)
    outiter = 0;
    initer = 0;
    normr_act = normrmin;
end

% Return converged iterate or best true-residual iterate seen
if flag == 0
    relres = normr_act / n2b;
else
    x = xmin;
    iter = [imin jmin];
    relres = normrmin / n2b;
end

resvec = resvec(1:residx);

% Display convergence summary only when flag is not requested
if nargout < 2
    if restarted
        itermsg(sprintf('gmres(%d)',restart),tol,maxit,[outiter initer],flag,iter,relres);
    else
        itermsg(sprintf('gmres'),tol,maxit,initer,flag,iter(2),relres);
    end
end

function sgn = scalarsign(d)
sgn = sign(d);
if (sgn == 0)
    sgn = 1;
end
