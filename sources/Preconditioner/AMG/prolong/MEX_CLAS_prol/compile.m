function compile(opts)
    thisDir = fileparts(mfilename('fullpath'));
    root = thisDir;
    while ~isempty(root) && ~isfile(fullfile(root, 'compileAll.m'))
        parent = fileparts(root);
        if strcmp(parent, root)
            error('Could not locate ChronosLab root (compileAll.m not found).');
        end
        root = parent;
    end
    addpath(fullfile(root, 'sources', 'utils'));
    if nargin < 1
        opts = struct();
    end
    compileMexModule(thisDir, opts);
end
