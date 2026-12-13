function cfg = gen_config()
% GEN_CONFIG  Configuration for CNN fault-classification dataset generation.
%
% Methodology follows Haque, Shaheed & Choi (IEEE 2018), "Deep Learning based
% Micro-Grid Fault Detection and Classification in Future Smart Vehicle":
%   Section V : 3 s of data per run, 0.3 s window, 50% overlap
%   Section III: CNN inputs are voltages from the inverter, the DC-link
%                capacitor and the converter (PV) stage

cfg.model        = 'Simulink';
cfg.projectDir   = fileparts(fileparts(fileparts(mfilename('fullpath'))));   % repository root
cfg.outDir       = fullfile(cfg.projectDir,'cnn_fault_classification','data');

% ---- simulation ----
cfg.stopTime     = 3.0;      % s per run  (paper: "data are collected for three seconds")
cfg.fsTarget     = 10000;    % Hz, decimate logged signals to this before saving
cfg.simMode      = 'accelerator';

% ---- sweep size ----
cfg.runsPerClass = 25;       % 25 x 6 = 150 runs  (~55 min on this machine)
cfg.seed         = 42;

% ---- operating-condition ranges, re-drawn every run ----
cfg.irrRange     = [150 1000];        % PV irradiance  W/m^2
cfg.tempRange    = [15 45];           % PV temperature degC
cfg.loadLevels   = [1000 1500 2000];  % AC load active power W
cfg.onsetRange   = [0.5 1.5];         % fault onset time s (randomised so the
                                      % CNN cannot key on a fixed instant)

cfg.classes = { 'healthy', 'single_switch_open', 'three_switch_open', ...
                'pv_rs_increase', 'pv_line_to_line_fault', 'dclink_esr_degradation' };

% ---- healthy baseline for every injection variable ----
cfg.healthy = struct( ...
    'InvFaultMask',    [1 1 1 1 1 1], ...
    'faultSwitch1',1,'faultSwitch2',1,'faultSwitch3',1,'faultSwitch4',1, ...
    'Rs_extra_val',    0,   'RsRampSlope', 0, 'RsRampStart', 100, ...
    'RcapESR',         0.01,'RcapFaultEnable',0, ...
    'RcapRampSlope',   0,   'RcapRampStart', 100, ...
    'PvLLSwitchTimes', [100 200], 'PvLLFaultR', 0.01, ...
    'Irr', 600, 'Temp', 25, 'Pload', 1500);
end
