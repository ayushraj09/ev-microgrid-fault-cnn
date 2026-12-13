function plan = make_run_plan(cfg)
% MAKE_RUN_PLAN  Build the randomised list of simulation runs.
% Runs are sorted by Pload so the accelerator target rebuilds only when the
% (structural) AC-load parameter changes, instead of once per run.

rng(cfg.seed);
plan = struct('class',{},'classIdx',{},'vars',{});

for ci = 1:numel(cfg.classes)
    cname = cfg.classes{ci};
    for r = 1:cfg.runsPerClass
        v = cfg.healthy;

        % ---- operating point (varied every run) ----
        % PV-fault classes need irradiance headroom: with a large series
        % resistance (or a line-to-line short) at very low irradiance the
        % array cannot support the load, the MPPT duty saturates and the
        % solver diverges. Keep those classes in the upper irradiance band.
        if any(strcmp(cname, {'pv_rs_increase','pv_line_to_line_fault'}))
            irrLo = max(cfg.irrRange(1), 400);
        else
            irrLo = cfg.irrRange(1);
        end
        v.Irr   = irrLo + rand*(cfg.irrRange(2) - irrLo);
        v.Temp  = cfg.tempRange(1) + rand*diff(cfg.tempRange);
        v.Pload = cfg.loadLevels(randi(numel(cfg.loadLevels)));
        onset   = cfg.onsetRange(1) + rand*diff(cfg.onsetRange);

        % ---- fault injection with randomised severity ----
        switch cname
            case 'healthy'
                % nothing

            case 'single_switch_open'
                m = [1 1 1 1 1 1];
                m(randi(6)) = 0;               % any one of the six IGBT gates
                v.InvFaultMask = m;

            case 'three_switch_open'
                % Both switches of ONE leg (that phase goes dead) plus one
                % switch from a DIFFERENT leg. This reproduces the paper's
                % Fig. 7 signature - one flat phase, the other two reduced
                % and single-polarity - and avoids the degenerate case where
                % all three opened switches share the same polarity, which
                % ties every phase to one rail and zeroes the output.
                m = [1 1 1 1 1 1];
                deadLeg = randi(3);
                m(2*deadLeg-1 : 2*deadLeg) = 0;          % whole leg open
                others = setdiff(1:6, 2*deadLeg-1 : 2*deadLeg);
                m(others(randi(numel(others)))) = 0;     % one more elsewhere
                v.InvFaultMask = m;

            case 'pv_rs_increase'
                % Above ~3.5 ohm the boost/MPPT loop cannot hold the bus and
                % the solve diverges, so keep the severity inside the stable
                % range. This still produces a clear, well-separated signature.
                v.Rs_extra_val = 1.5 + rand*2.0;   % 1.5-3.5 ohm
                v.RsRampSlope  = 8 + rand*12;      % progressive, 8-20 ohm/s
                v.RsRampStart  = onset;

            case 'pv_line_to_line_fault'
                % Fault impedance must be low enough to matter: at 600 W/m^2
                % a 3 ohm shunt leaves Vpv within 2 V of healthy, i.e. the
                % class would be unlearnable. 0.3-2 ohm gives a clear partial
                % collapse without being a (degenerate) bolted short.
                v.PvLLFaultR      = 0.3 + rand*1.7;  % partial short, 0.3-2 ohm
                v.PvLLSwitchTimes = [onset 200];

            case 'dclink_esr_degradation'
                v.RcapFaultEnable = 1;
                v.RcapRampSlope   = 3 + rand*12;     % 3-15 ohm/s
                v.RcapRampStart   = onset;
        end

        plan(end+1) = struct('class',cname,'classIdx',ci,'vars',v); %#ok<AGROW>
    end
end

% sort by Pload to minimise accelerator rebuilds
[~,ord] = sort(arrayfun(@(p) p.vars.Pload, plan));
plan = plan(ord);
end
