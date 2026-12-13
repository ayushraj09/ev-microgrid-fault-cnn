%% MAKE_EXPLANATION_FIGURES
% Publication-quality waveform figures for the system explanation document.
% Six conditions x (Vinv filtered + Vinv raw zoom + Vpv + Vdc), plus a
% one-page comparison figure. ~3 minutes total.

outdir = fullfile(fileparts(fileparts(mfilename('fullpath'))),'docs','figures');
if ~exist(outdir,'dir'), mkdir(outdir); end
mdl = 'Simulink';
if ~bdIsLoaded(mdl), load_system(fullfile(pwd,'Simulink.slx')); end
set_param(mdl,'StopTime','1.0');

% Use whichever solver this session accepts. On a fresh load the SPS battery
% blocks can resolve to their continuous variant, which the discrete solvers
% reject; fall back to the variable-step auto solver in that case.
SIMMODE = 'accelerator';
try
    set_param(mdl,'SolverType','Fixed-step','Solver','FixedStepDiscrete','FixedStep','5e-6');
    evalc("sim(mdl,'StopTime','0.01','SimulationMode','normal')");
catch
    set_param(mdl,'SolverType','Variable-step','Solver','VariableStepAuto');
    SIMMODE = 'normal';
    disp('note: falling back to VariableStepAuto (model has continuous states)');
end

ONSET = 0.4;   % fault onset used for every injected fault, for clarity

base = struct('InvFaultMask',[1 1 1 1 1 1], ...
  'faultSwitch1',1,'faultSwitch2',1,'faultSwitch3',1,'faultSwitch4',1, ...
  'Rs_extra_val',0,'RsRampSlope',0,'RsRampStart',100, ...
  'RcapESR',0.01,'RcapFaultEnable',0,'RcapRampSlope',0,'RcapRampStart',100, ...
  'PvLLSwitchTimes',[100 200],'PvLLFaultR',0.01, ...
  'Irr',600,'Temp',25,'Pload',1500);

scen = { ...
  'healthy',                struct(), ...
      'Healthy operation'; ...
  'single_switch_open',     struct('InvFaultMask',[0 1 1 1 1 1]), ...
      'Single switch open (S1, phase-A upper)'; ...
  'three_switch_open',      struct('InvFaultMask',[0 0 0 1 1 1]), ...
      'Three switch open (leg A dead + one more switch)'; ...
  'pv_rs_increase',         struct('Rs_extra_val',3,'RsRampSlope',10,'RsRampStart',ONSET), ...
      'PV series-resistance degradation'; ...
  'pv_line_to_line_fault',  struct('PvLLSwitchTimes',[ONSET 200],'PvLLFaultR',0.8), ...
      'PV line-to-line fault (0.8 \Omega partial short)'; ...
  'dclink_esr_degradation', struct('RcapFaultEnable',1,'RcapRampSlope',8,'RcapRampStart',ONSET), ...
      'DC-link capacitor ESR degradation' };

fsSim = 1/str2double(get_param(mdl,'FixedStep'));
[bf,af] = butter(2, 200/(fsSim/2));   % emulates the paper's 3-phase output filter

S = struct();
for k = 1:size(scen,1)
    c = base; ov = scen{k,2}; f = fieldnames(ov);
    for i = 1:numel(f), c.(f{i}) = ov.(f{i}); end
    f = fieldnames(c); for i = 1:numel(f), assignin('base',f{i},c.(f{i})); end

    o  = sim(mdl,'SimulationMode',SIMMODE);
    vi = o.get('Vinv_log'); vp = o.get('Vpv_log'); vd = o.get('Vdc_log');
    if ~all(isfinite(vi.signals.values(:))) || ~all(isfinite(vp.signals.values(:)))
        error('scenario %s diverged (non-finite) - soften its severity', scen{k,1});
    end

    S(k).name  = scen{k,1};
    S(k).title = scen{k,3};
    S(k).t     = vi.time;
    S(k).vi    = vi.signals.values;
    S(k).vif   = filtfilt(bf,af,vi.signals.values);
    S(k).vp    = vp.signals.values;  S(k).tp = vp.time;
    S(k).vd    = vd.signals.values;  S(k).td = vd.time;
    fprintf('%-26s done\n', scen{k,1});
end
save(fullfile(outdir,'explanation_waveforms.mat'),'S','-v7.3');

isFaulty = @(k) k > 1;
mark = @(ax) 0;   % placeholder

%% ---- one detailed figure per condition ----
for k = 1:numel(S)
    f = figure('Visible','off','Position',[80 80 1500 1050],'Color','w');

    % (a) filtered inverter output, full second
    ax1 = subplot(4,1,1);
    plot(S(k).t, S(k).vif, 'LineWidth', 1.3); grid on; box on;
    ylabel('V'); xlim([0 1]);
    title(sprintf('(a)  Inverter output voltage - filtered (fundamental)'), ...
          'FontWeight','bold','FontSize',11);
    legend({'Phase A','Phase B','Phase C'},'Location','eastoutside','FontSize',9);

    % (b) raw PWM, 40 ms zoom after the fault
    ax2 = subplot(4,1,2);
    idx = S(k).t >= 0.60 & S(k).t <= 0.64;
    plot(S(k).t(idx), S(k).vi(idx,:), 'LineWidth', 0.6); grid on; box on;
    ylabel('V'); xlim([0.60 0.64]);
    title('(b)  Inverter output voltage - raw PWM at the switching level (40 ms zoom)', ...
          'FontWeight','bold','FontSize',11);

    % (c) PV / converter output
    ax3 = subplot(4,1,3);
    plot(S(k).tp, S(k).vp, 'r', 'LineWidth', 0.8); grid on; box on;
    ylabel('V'); xlim([0 1]);
    title('(c)  PV / converter output voltage','FontWeight','bold','FontSize',11);

    % (d) DC-link voltage
    ax4 = subplot(4,1,4);
    plot(S(k).td, S(k).vd, 'Color',[0 0.6 0], 'LineWidth', 0.8); grid on; box on;
    ylabel('V'); xlabel('Time (s)'); xlim([0 1]);
    title('(d)  DC-link capacitor voltage','FontWeight','bold','FontSize',11);

    % fault onset marker on the panels that can show it
    if isFaulty(k)
        for ax = [ax1 ax3 ax4]
            yl = ylim(ax); hold(ax,'on');
            plot(ax,[ONSET ONSET], yl, 'k--', 'LineWidth', 1.1);
            text(ax, ONSET+0.012, yl(1)+0.86*diff(yl), ' fault', ...
                 'FontSize',9,'Color','k','FontWeight','bold');
            ylim(ax, yl); hold(ax,'off');
        end
    end

    sgtitle(sprintf('%s', S(k).title), 'FontWeight','bold','FontSize',15);
    exportgraphics(f, fullfile(outdir,[S(k).name '_detail.png']), 'Resolution',130);
    close(f);
end

%% ---- comparison figure: all six conditions, three signals ----
f = figure('Visible','off','Position',[60 60 1600 1500],'Color','w');
for k = 1:numel(S)
    subplot(6,3,(k-1)*3+1);
    plot(S(k).t, S(k).vif, 'LineWidth',0.9); grid on; xlim([0 1]);
    ylabel(strrep(S(k).name,'_','\_'),'FontWeight','bold','FontSize',8);
    if k==1, title('Inverter output (filtered)','FontWeight','bold'); end
    if k==numel(S), xlabel('Time (s)'); end

    subplot(6,3,(k-1)*3+2);
    plot(S(k).tp, S(k).vp, 'r','LineWidth',0.7); grid on; xlim([0 1]);
    if k==1, title('PV / converter output','FontWeight','bold'); end
    if k==numel(S), xlabel('Time (s)'); end

    subplot(6,3,(k-1)*3+3);
    plot(S(k).td, S(k).vd, 'Color',[0 0.6 0],'LineWidth',0.7); grid on; xlim([0 1]);
    if k==1, title('DC-link voltage','FontWeight','bold'); end
    if k==numel(S), xlabel('Time (s)'); end
end
sgtitle('All six health states - the three CNN input signals','FontWeight','bold','FontSize',15);
exportgraphics(f, fullfile(outdir,'all_conditions_comparison.png'), 'Resolution',120);
close(f);

%% ---- numeric summary for the document tables ----
fid = fopen(fullfile(outdir,'waveform_stats.txt'),'w');
fprintf(fid,'%-26s %10s %10s %10s %10s %10s %10s\n', ...
        'condition','VinvA_rms','VinvB_rms','VinvC_rms','Vpv_end','Vdc_end','Vdc_ripple');
for k = 1:numel(S)
    d = S(k).vi;
    fprintf(fid,'%-26s %10.2f %10.2f %10.2f %10.2f %10.2f %10.2f\n', S(k).name, ...
        rms(d(:,1)), rms(d(:,2)), rms(d(:,3)), ...
        mean(S(k).vp(end-2000:end)), mean(S(k).vd(end-2000:end)), ...
        peak2peak(S(k).vd(end-20000:end)));
end
fclose(fid);
disp(fileread(fullfile(outdir,'waveform_stats.txt')));
disp('FIGURES DONE');
