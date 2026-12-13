% Compare model waveforms against paper Figs 5-12
outdir = fullfile(fileparts(fileparts(mfilename('fullpath'))),'verification','paper_comparison');
if ~exist(outdir,'dir'), mkdir(outdir); end
mdl='Simulink';
set_param(mdl,'StopTime','1.0');
base = struct('InvFaultMask',[1 1 1 1 1 1],'faultSwitch1',1,'faultSwitch2',1, ...
    'faultSwitch3',1,'faultSwitch4',1,'Rs_extra_val',0,'RcapESR',0.01, ...
    'RcapFaultEnable',0,'RcapRampSlope',0,'RcapRampStart',10, ...
    'PvLLSwitchTimes',[100 200],'Irr',200,'Temp',25,'Pload',1500);
scen = {'healthy','single_switch_open','three_switch_open','pv_rs_increase','pv_line_to_line_fault','dclink_esr_degradation'};
ov = {struct(), struct('InvFaultMask',[0 1 1 1 1 1]), struct('InvFaultMask',[0 0 0 1 1 1]), ...
      struct('Rs_extra_val',5), struct('PvLLSwitchTimes',[0.4 200]), ...
      struct('RcapFaultEnable',1,'RcapRampSlope',0.5,'RcapRampStart',0.5)};

fs = 1/5e-6;
[b,a] = butter(2, 200/(fs/2));   % emulate the paper's 3-phase output filter

S = struct();
for k=1:numel(scen)
    c = base; f=fieldnames(ov{k});
    for i=1:numel(f), c.(f{i}) = ov{k}.(f{i}); end
    f=fieldnames(c); for i=1:numel(f), assignin('base',f{i},c.(f{i})); end
    o = sim(mdl,'SimulationMode','accelerator');
    vi=o.get('Vinv_log'); vp=o.get('Vpv_log'); vd=o.get('Vdc_log');
    S(k).name=scen{k}; S(k).t=vi.time; S(k).vi=vi.signals.values;
    S(k).vif=filtfilt(b,a,vi.signals.values);
    S(k).vp=vp.signals.values; S(k).vd=vd.signals.values; S(k).tp=vp.time; S(k).td=vd.time;
    fprintf('%s done\n',scen{k});
end
save(fullfile(outdir,'compare_raw.mat'),'S','-v7.3');

% ---- Figure A: filtered inverter output, 0-0.3 s (paper Figs 5,6,7) ----
fA=figure('Visible','off','Position',[100 100 1500 1100]);
ttl={'Healthy  (cf. paper Fig. 5)','One switch failure  (cf. paper Fig. 6)','Three switch failure  (cf. paper Fig. 7)'};
for k=1:3
    subplot(3,1,k);
    idx = S(k).t<=0.3;
    plot(S(k).t(idx), S(k).vif(idx,:),'LineWidth',1.1); grid on;
    title(ttl{k},'FontWeight','bold'); xlabel('Time (Sec)'); ylabel('Inverter Output Voltage (Volts)');
    legend('Phase-a','Phase-b','Phase-c','Location','eastoutside'); xlim([0 0.3]);
end
saveas(fA,fullfile(outdir,'A_inverter_filtered_vs_paper.png')); close(fA);

% ---- Figure B: raw PWM inverter output, same window ----
fB=figure('Visible','off','Position',[100 100 1500 1100]);
for k=1:3
    subplot(3,1,k);
    idx = S(k).t<=0.3;
    plot(S(k).t(idx), S(k).vi(idx,:)); grid on;
    title([ttl{k} '  -- RAW (unfiltered PWM)'],'FontWeight','bold');
    xlabel('Time (Sec)'); ylabel('Volts'); xlim([0 0.3]);
end
saveas(fB,fullfile(outdir,'B_inverter_raw.png')); close(fB);

% ---- Figure C: PV output (paper Figs 8,9,10) ----
fC=figure('Visible','off','Position',[100 100 1200 1100]);
pvidx=[1 5 4]; pvttl={'PV healthy (cf. Fig. 8)','PV line-to-line (cf. Fig. 9)','PV Rs increase (cf. Fig. 10)'};
for j=1:3
    k=pvidx(j); subplot(3,1,j);
    plot(S(k).tp,S(k).vp,'r'); grid on; title(pvttl{j},'FontWeight','bold');
    xlabel('Time (sec.)'); ylabel('Voltage (V)');
end
saveas(fC,fullfile(outdir,'C_pv_vs_paper.png')); close(fC);

% ---- Figure D: DC link (paper Figs 11,12,14) ----
fD=figure('Visible','off','Position',[100 100 1200 1100]);
dcidx=[1 6 3]; dcttl={'DC link healthy (cf. Fig. 11)','DC link ESR degradation (cf. Fig. 12)','DC link, three switch failure (cf. Fig. 14)'};
for j=1:3
    k=dcidx(j); subplot(3,1,j);
    plot(S(k).td,S(k).vd,'g'); grid on; title(dcttl{j},'FontWeight','bold');
    xlabel('Time (sec.)'); ylabel('DC Link Voltage (V)');
end
saveas(fD,fullfile(outdir,'D_dclink_vs_paper.png')); close(fD);

% ---- numeric summary ----
fid=fopen(fullfile(outdir,'summary.txt'),'w');
for k=1:numel(S)
    fprintf(fid,'%-26s Vinv_filt_pk=%7.1f  Vinv_raw_pk=%7.1f  Vpv_end=%7.1f  Vdc_end=%7.1f  Vdc_ripple_pp=%6.2f\n', ...
        S(k).name, max(abs(S(k).vif(:))), max(abs(S(k).vi(:))), ...
        mean(S(k).vp(end-2000:end)), mean(S(k).vd(end-2000:end)), ...
        peak2peak(S(k).vd(end-20000:end)));
end
fclose(fid);
disp(fileread(fullfile(outdir,'summary.txt')));
disp('COMPARISON DONE');
