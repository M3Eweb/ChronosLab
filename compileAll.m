function compileAll(varargin)
% COMPILEALL Compiles all ChronosLab MEX modules for the host platform.
%
%   compileAll()
%   compileAll('iReg', 64, 'iExt', 64)
%   compileAll('iReg', 32, 'iExt', 64, 'iGlo', 64, 'silent', false)

    p = inputParser();
    addParameter(p, 'iReg', []);
    addParameter(p, 'iExt', []);
    addParameter(p, 'iGlo', []);
    addParameter(p, 'defines', {});
    addParameter(p, 'silent', true);
    parse(p, varargin{:});

    opts = struct( ...
        'iRegBits', p.Results.iReg, ...
        'iExtBits', p.Results.iExt, ...
        'iGloBits', p.Results.iGlo, ...
        'defines', {p.Results.defines}, ...
        'silent', p.Results.silent, ...
        'arch', computer('arch'));

    root = fileparts(mfilename('fullpath'));
    addpath(fullfile(root, 'sources', 'utils'));
    addpath(fullfile(root, 'sources', 'common', 'mex'));

    switch opts.arch
        case 'maca64'
            [opts.omp_inc, opts.omp_lib] = findOpenMPMacOs();
            [status, ver_str] = system('sw_vers -productVersion');
            if status == 0
                opts.mac_ver = strtrim(ver_str);
            else
                opts.mac_ver = '15.0';
            end
        case 'win64'
            opts.win_cfg = findCompilerWindows();
        case 'glnxa64'
            % Uses MATLAB's default GCC/Clang toolchain with OpenMP
        otherwise
            error('Architecture [%s] is unsupported. Allowed: win64, maca64, glnxa64.', opts.arch);
    end

    targets = chronosMexTargets();
    [~, baseFolder] = fileparts(root);

    for idx = 1:numel(targets)
        fprintf('Compiling MEX files in %s\n', fullfile(baseFolder, targets(idx).dir));
        compileMexModule(targets(idx), opts);
    end

    clear chronos_precision;
    prec = chronos_precision();
    fprintf('\nAll MEX files compiled successfully (iReg=%s, iExt=%s, iGlo=%s).\n', ...
        prec.iReg, prec.iExt, prec.iGlo);
end
