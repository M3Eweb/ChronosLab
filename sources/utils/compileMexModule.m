function compileMexModule(targetOrDir, opts)
% COMPILEMEXMODULE Compiles one ChronosLab MEX target across macOS/Linux/Windows.
%
%   compileMexModule(targetStruct, opts)
%   compileMexModule(folderPath, opts)
%
% Optional fields in opts:
%   iRegBits  : [] (use precision.h default), 32, or 64
%   iExtBits  : [] (use precision.h default), 32, or 64
%   iGloBits  : [] (use precision.h default), 32, or 64
%   defines   : cell array of extra macro names/assignments (e.g. {'PRINT'})
%   silent    : logical (default true)
%   arch      : computer('arch') override (optional)
%   omp_inc   : cached macOS OpenMP include flag
%   omp_lib   : cached macOS OpenMP library path
%   mac_ver   : cached macOS product version string
%   win_cfg   : cached Windows compiler config struct from findCompilerWindows

    if nargin < 2 || isempty(opts)
        opts = struct();
    end

    root = findChronosRoot();
    targets = chronosMexTargets();

    if isstruct(targetOrDir)
        target = targetOrDir;
    else
        target = resolveTargetByDir(targets, root, targetOrDir);
    end

    arch = getOpt(opts, 'arch', computer('arch'));
    silent = getOpt(opts, 'silent', true);
    commonInc = fullfile(root, 'sources', 'common', 'include');

    defines = {};
    iRegBits = getOpt(opts, 'iRegBits', []);
    iExtBits = getOpt(opts, 'iExtBits', []);
    iGloBits = getOpt(opts, 'iGloBits', []);
    if ~isempty(iRegBits)
        defines{end+1} = formatLongDefine('IREG_LONG', iRegBits);
    end
    if ~isempty(iExtBits)
        defines{end+1} = formatLongDefine('IEXT_LONG', iExtBits);
    end
    if ~isempty(iGloBits)
        defines{end+1} = formatLongDefine('IGLO_LONG', iGloBits);
    end
    extraDefines = getOpt(opts, 'defines', {});
    for k = 1:numel(extraDefines)
        defines{end+1} = ['-D' extraDefines{k}];
    end

    switch arch
        case 'maca64'
            omp_inc = getOpt(opts, 'omp_inc', '');
            omp_lib = getOpt(opts, 'omp_lib', '');
            if isempty(omp_inc) || isempty(omp_lib)
                [omp_inc, omp_lib] = findOpenMPMacOs(silent);
            end
            mac_ver = getOpt(opts, 'mac_ver', '');
            if isempty(mac_ver)
                [status, ver_str] = system('sw_vers -productVersion');
                if status == 0
                    mac_ver = strtrim(ver_str);
                else
                    mac_ver = '15.0';
                end
            end
            win_cfg = [];
        case 'win64'
            win_cfg = getOpt(opts, 'win_cfg', []);
            if isempty(win_cfg)
                win_cfg = findCompilerWindows(silent);
            end
            omp_inc = '';
            omp_lib = '';
            mac_ver = '';
        case 'glnxa64'
            omp_inc = '';
            omp_lib = '';
            mac_ver = '';
            win_cfg = [];
        otherwise
            error('Architecture [%s] is unsupported. Allowed: win64, maca64, glnxa64.', arch);
    end

    targetDir = fullfile(root, target.dir);
    origDir = pwd;
    cleanup = onCleanup(@() cd(origDir));
    cd(targetDir);

    for ib = 1:numel(target.builds)
        b = target.builds{ib};
        args = {};
        if silent
            args{end+1} = '-silent';
        end
        args = [args, {'-O', '-R2018a', ['-I' commonInc]}];
        for ii = 1:numel(b.localIncludes)
            args{end+1} = ['-I' b.localIncludes{ii}];
        end
        args = [args, defines];

        switch arch
            case 'glnxa64'
                ompC = '';
                ompL = '';
                if b.needsOpenMP
                    ompC = ' -fopenmp';
                    ompL = ' -fopenmp';
                end
                extra = '';
                if ~isempty(b.extraCxxFlags)
                    extra = [' ' b.extraCxxFlags];
                end
                args{end+1} = sprintf('CXXFLAGS="$CXXFLAGS -std=c++14 -O3 -fPIC%s%s"', ompC, extra);
                args{end+1} = sprintf('LDFLAGS="$LDFLAGS%s -z noexecstack"', ompL);
                if b.needsBlasLapack
                    args = [args, {'-lmwblas', '-lmwlapack'}];
                end
                args = [args, b.sources];

            case 'maca64'
                verFlag = ['-mmacosx-version-min=' mac_ver];
                ompC = '';
                if b.needsOpenMP
                    ompC = ' -Xpreprocessor -fopenmp';
                    args{end+1} = omp_inc;
                end
                extra = '';
                if ~isempty(b.extraCxxFlags)
                    extra = [' ' b.extraCxxFlags];
                end
                args{end+1} = sprintf('CXXFLAGS="$CXXFLAGS -std=c++14 -O3 -fPIC%s %s%s"', ompC, verFlag, extra);
                args{end+1} = sprintf('LDFLAGS="$LDFLAGS %s -O3"', verFlag);
                if b.needsBlasLapack
                    args = [args, {'-lmwblas', '-lmwlapack'}];
                end
                args = [args, b.sources];
                if b.needsOpenMP
                    args{end+1} = omp_lib;
                end

            case 'win64'
                if strcmp(win_cfg.compiler, 'mingw')
                    ompC = '';
                    if b.needsOpenMP
                        ompC = [' ' win_cfg.omp_cflags];
                    end
                    extra = '';
                    if ~isempty(b.extraCxxFlags)
                        extra = [' ' b.extraCxxFlags];
                    end
                    args{end+1} = sprintf('CXXFLAGS="$CXXFLAGS %s -O3%s%s"', win_cfg.cxx14_flags, ompC, extra);
                    args{end+1} = sprintf('LDFLAGS="$LDFLAGS %s"', win_cfg.omp_lflags);
                    if b.needsBlasLapack
                        args = [args, {win_cfg.blas_lib, win_cfg.lapack_lib}];
                    end
                    args = [args, b.sources, win_cfg.extra_libs];
                else
                    args{end+1} = '-D_CRT_SECURE_NO_WARNINGS';
                    ompC = '';
                    if b.needsOpenMP
                        ompC = [' ' win_cfg.omp_cflags];
                    end
                    args{end+1} = sprintf('COMPFLAGS="$COMPFLAGS %s /O2%s"', win_cfg.cxx14_flags, ompC);
                    args{end+1} = sprintf('LINKFLAGS="$LINKFLAGS %s"', win_cfg.omp_lflags);
                    if b.needsBlasLapack
                        args = [args, {win_cfg.blas_lib, win_cfg.lapack_lib}];
                    end
                    args = [args, b.sources];
                    if b.needsOpenMP
                        args = [args, win_cfg.extra_libs];
                    end
                end
        end

        if ~isempty(b.output)
            args = [args, {'-output', b.output}];
        end

        mex(args{:});
    end

    clear cleanup;
end

function def = formatLongDefine(macroName, bits)
    if bits == 32
        def = sprintf('-D%s=0', macroName);
    elseif bits == 64
        def = sprintf('-D%s=1', macroName);
    else
        error('Unsupported integer bit width %d for %s. Allowed: 32, 64.', bits, macroName);
    end
end

function val = getOpt(opts, field, defaultVal)
    if isfield(opts, field)
        val = opts.(field);
    else
        val = defaultVal;
    end
end

function root = findChronosRoot()
    curr = fileparts(mfilename('fullpath'));
    while ~isempty(curr) && ~isfile(fullfile(curr, 'compileAll.m'))
        parent = fileparts(curr);
        if strcmp(parent, curr)
            error('Could not locate ChronosLab root (compileAll.m not found).');
        end
        curr = parent;
    end
    root = curr;
end

function target = resolveTargetByDir(targets, root, folderPath)
    normInput = normalizePath(folderPath);
    for k = 1:numel(targets)
        normTarget = normalizePath(fullfile(root, targets(k).dir));
        if strcmp(normInput, normTarget)
            target = targets(k);
            return;
        end
    end
    error('No ChronosLab MEX target registered for directory: %s', folderPath);
end

function p = normalizePath(inPath)
    if ispc
        p = lower(strrep(inPath, '/', filesep));
    else
        p = inPath;
    end
    if endsWith(p, filesep)
        p = p(1:end-1);
    end
end
