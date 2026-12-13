function hw_csv_to_dataset(csvDir, outFile)
%HW_CSV_TO_DATASET  Convert oscilloscope CSV captures into raw_runs.mat
%
% Produces exactly the file the Python CNN pipeline expects, so hardware
% data and simulation data are interchangeable.
%
% Expected CSV filenames:  <class>_<NNN>.csv
% Expected CSV columns  :  time, Vinv_a, Vinv_b, Vinv_c, Vpv, Vdc
%
% Usage:
%   hw_csv_to_dataset('hardware_captures', ...
%                     'cnn_fault_classification/data/raw_runs.mat')

if nargin < 2
    outFile = fullfile('cnn_fault_classification','data','raw_runs.mat');
end

classes = { 'healthy','single_switch_open','three_switch_open', ...
            'pv_rs_increase','pv_line_to_line_fault','dclink_esr_degradation' };
fsTarget = 10000;              % must match cfg.fs in python/evcnn/config.py

% ---- per-channel calibration (from commissioning step 8) ----
gain   = [1 1 1 1 1];          % transducer volts -> real volts
offset = [0 0 0 0 0];

files = dir(fullfile(csvDir,'*.csv'));
files = files(~startsWith({files.name},'run_log'));
if isempty(files)
    error('no CSV files found in %s', csvDir);
end

X = {}; y = []; meta = [];

for i = 1:numel(files)
    name = files(i).name;
    ci = find(cellfun(@(c) startsWith(name,[c '_']), classes), 1);
    if isempty(ci)
        warning('skipping unrecognised file: %s', name);
        continue
    end

    T = readmatrix(fullfile(csvDir,name));
    if size(T,2) < 6
        warning('%s has %d columns, expected 6 - skipping', name, size(T,2));
        continue
    end
    t   = T(:,1);
    raw = T(:,2:6) .* gain + offset;

    fsIn = 1/median(diff(t));
    ti   = (t(1):1/fsTarget:t(end))';

    if fsIn > 2*fsTarget                       % anti-alias before downsampling
        [b,a] = butter(4, (fsTarget/2.5)/(fsIn/2));
        Xi = interp1(t, filtfilt(b,a,raw), ti, 'linear');
    else
        Xi = interp1(t, raw, ti, 'linear');
    end

    X{end+1}      = single(Xi);   %#ok<AGROW>
    y(end+1,1)    = ci;           %#ok<AGROW>
    meta(end+1,:) = [0 0 0];      %#ok<AGROW>   fill from run_log.csv if kept

    fprintf('%-34s -> class %d (%s), %d samples @ %.0f Hz\n', ...
            name, ci, classes{ci}, size(Xi,1), fsIn);
end

if isempty(X), error('no usable captures found'); end

L    = min(cellfun(@(a) size(a,1), X));        % trim to common length
Xall = zeros(numel(X), L, 5, 'single');
for i = 1:numel(X)
    Xall(i,:,:) = X{i}(1:L,:);
end
yall = y;
fs   = fsTarget;

outDir = fileparts(outFile);
if ~isempty(outDir) && ~exist(outDir,'dir'), mkdir(outDir); end
save(outFile,'Xall','yall','meta','fs','classes','-v7.3');

fprintf('\nSaved %d runs x %d samples x 5 channels -> %s\n', numel(X), L, outFile);
for ci = 1:numel(classes)
    fprintf('   %-24s %d runs\n', classes{ci}, sum(yall==ci));
end
end
