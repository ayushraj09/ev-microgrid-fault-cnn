%% generate_fault_dataset.m
% Loops sim() over the Simulink.slx model across every fault scenario
% described in the CNN fault-classification paper (healthy, inverter
% switch faults, PV Rs degradation, PV line-to-line fault, DC-link ESR
% degradation), logging the three CNN input signals for each run:
%   Vinv_log  - inverter output voltage   (Fig. 5-7)
%   Vpv_log   - PV / converter output voltage (Fig. 8-10)
%   Vdc_log   - DC-link capacitor voltage (Fig. 11-12)
%
% Requires: Simulink.slx open or on the MATLAB path.

mdlPath = fullfile(fileparts(fileparts(mfilename('fullpath'))),'Simulink.slx');
mdl = 'Simulink';
if ~bdIsLoaded(mdl)
    open_system(mdlPath);
end

stopTime = get_param(mdl, 'StopTime');   % '1' second, as configured

%% ---- Healthy baseline values for every fault-injection variable ----
healthyDefaults = struct( ...
    'faultSwitch1',     1, ...   % Mosfet 1 gate: 1 = healthy, 0 = open (stuck-off)
    'faultSwitch2',     1, ...   % Mosfet 2 gate
    'faultSwitch3',     1, ...   % Mosfet 3 gate
    'faultSwitch4',     1, ...   % Mosfet 4 gate
    'InvFaultMask',     [1 1 1 1 1 1], ... % whole-bridge PWM gating mask (2-level inverter, 6 pulses)
    'Rs_extra_val',     0, ...   % extra PV series resistance injected via external VR (Ohm)
    'RcapESR',          0.01, ...% baseline DC-link cap ESR (Ohm)
    'RcapFaultEnable',  0, ...   % 0 = ESR held constant, 1 = ESR ramps mid-run
    'RcapRampSlope',    2, ...   % Ohm/s ramp rate when RcapFaultEnable = 1
    'RcapRampStart',    0.5, ... % ramp starts after DC-link charge-up (s)
    'PvLLSwitchTimes',  10 ...   % breaker switch time(s); > StopTime => never trips (healthy)
    );

%% ---- Fault scenario definitions ----
% Each scenario is a struct with a 'label' and an 'overrides' struct that
% is applied on top of healthyDefaults before each sim() call.
scenarios = struct('label', {}, 'overrides', {});

scenarios(end+1) = struct('label','healthy', 'overrides', struct());

scenarios(end+1) = struct('label','single_switch_open', ...
    'overrides', struct('faultSwitch1', 0));

scenarios(end+1) = struct('label','three_switch_open', ...
    'overrides', struct('faultSwitch1', 0, 'faultSwitch2', 0, 'faultSwitch3', 0));

scenarios(end+1) = struct('label','pv_rs_increase', ...
    'overrides', struct('Rs_extra_val', 5)); % +5 Ohm series resistance -> Fig. 10 style droop

scenarios(end+1) = struct('label','pv_line_to_line_fault', ...
    'overrides', struct('PvLLSwitchTimes', 0.4)); % breaker closes (L-L short) at t=0.4s

scenarios(end+1) = struct('label','dclink_esr_degradation', ...
    'overrides', struct('RcapFaultEnable', 1)); % ESR ramps up from t=RcapRampStart

%% ---- Run every scenario and collect logged signals ----
dataset = struct('label', {}, 'Vinv', {}, 'Vpv', {}, 'Vdc', {});

for k = 1:numel(scenarios)
    sc = scenarios(k);

    % Reset to healthy, then apply this scenario's overrides
    cfg = healthyDefaults;
    ov = fieldnames(sc.overrides);
    for i = 1:numel(ov)
        cfg.(ov{i}) = sc.overrides.(ov{i});
    end

    % Push every variable to the base workspace (blocks read them from there)
    fn = fieldnames(cfg);
    for i = 1:numel(fn)
        assignin('base', fn{i}, cfg.(fn{i}));
    end

    fprintf('Running scenario %d/%d: %s ... ', k, numel(scenarios), sc.label);
    simOut = sim(mdl, 'StopTime', stopTime, 'SrcWorkspace', 'base', ...
                 'ReturnWorkspaceOutputs', 'on', 'SaveOutput', 'on');
    fprintf('done.\n');

    dataset(end+1) = struct( ...            %#ok<SAGROW>
        'label', sc.label, ...
        'Vinv',  simOut.Vinv_log, ...
        'Vpv',   simOut.Vpv_log, ...
        'Vdc',   simOut.Vdc_log);
end

% Restore healthy defaults in the base workspace when done
fn = fieldnames(healthyDefaults);
for i = 1:numel(fn)
    assignin('base', fn{i}, healthyDefaults.(fn{i}));
end

save('fault_dataset.mat', 'dataset');
fprintf('\nSaved %d scenario runs to fault_dataset.mat\n', numel(dataset));
