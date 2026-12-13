% Regenerate fault waveform checks after PWM fix
outdir = WFDIR; scen = SCEN;
for i = 1:numel(scen)
    s = scen{i};
    % defaults (healthy)
    InvFaultMask = [1 1 1 1 1 1];
    Rs_extra_val = 0;
    RcapESR = 0.01; RcapFaultEnable = 0; RcapRampSlope = 0; RcapRampStart = 10;
    PvLLSwitchTimes = [100 200];
    faultSwitch1 = 1; faultSwitch2 = 1; faultSwitch3 = 1; faultSwitch4 = 1;
    switch s
        case 'single_switch_open',      InvFaultMask = [0 1 1 1 1 1];
        case 'three_switch_open',       InvFaultMask = [0 0 0 1 1 1];
        case 'pv_rs_increase',          Rs_extra_val = 5;
        case 'pv_line_to_line_fault',   PvLLSwitchTimes = [0.4 200];
        case 'dclink_esr_degradation',  RcapFaultEnable = 1; RcapRampSlope = 0.5; RcapRampStart = 0.5;
    end
    assignin('base','InvFaultMask',InvFaultMask);
    assignin('base','Rs_extra_val',Rs_extra_val);
    assignin('base','RcapESR',RcapESR);
    assignin('base','RcapFaultEnable',RcapFaultEnable);
    assignin('base','RcapRampSlope',RcapRampSlope);
    assignin('base','RcapRampStart',RcapRampStart);
    assignin('base','PvLLSwitchTimes',PvLLSwitchTimes);
    assignin('base','faultSwitch1',faultSwitch1);
    assignin('base','faultSwitch2',faultSwitch2);
    assignin('base','faultSwitch3',faultSwitch3);
    assignin('base','faultSwitch4',faultSwitch4);

    o = sim('Simulink');
    vi = o.get('Vinv_log'); vp = o.get('Vpv_log'); vd = o.get('Vdc_log');

    f = figure('Visible','off','Position',[100 100 1400 1000]);
    subplot(3,1,1);
    plot(vi.time, vi.signals.values); grid on;
    title(['Inverter Output Voltage - ' strrep(s,'_',' ')],'FontWeight','bold');
    xlabel('Time (s)'); ylabel('Volts'); legend('A','B','C');
    subplot(3,1,2);
    plot(vp.time, vp.signals.values,'r'); grid on;
    title('PV / Converter Output Voltage','FontWeight','bold');
    xlabel('Time (s)'); ylabel('Volts');
    subplot(3,1,3);
    plot(vd.time, vd.signals.values,'g'); grid on;
    title('DC-Link Capacitor Voltage','FontWeight','bold');
    xlabel('Time (s)'); ylabel('Volts');
    saveas(f, fullfile(outdir,[s '.png']));
    close(f);

    % zoomed inverter view 0.5-0.55s
    f2 = figure('Visible','off','Position',[100 100 1400 500]);
    idx = vi.time >= 0.50 & vi.time <= 0.55;
    plot(vi.time(idx), vi.signals.values(idx,:)); grid on;
    title(['Inverter Output (zoom 0.50-0.55 s) - ' strrep(s,'_',' ')],'FontWeight','bold');
    xlabel('Time (s)'); ylabel('Volts'); legend('A','B','C');
    saveas(f2, fullfile(outdir,[s '_zoom.png']));
    close(f2);

    dd = vi.signals.values;
    fprintf('%s: rmsA=%.2f rmsB=%.2f rmsC=%.2f\n', s, rms(dd(:,1)), rms(dd(:,2)), rms(dd(:,3)));
end
fid = fopen(fullfile(outdir,'DONE.txt'),'w'); fprintf(fid,'done\n'); fclose(fid);
disp('ALL DONE');
