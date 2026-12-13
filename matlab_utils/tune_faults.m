outdir = fullfile(fileparts(fileparts(mfilename('fullpath'))),'verification','paper_comparison');
base = struct('InvFaultMask',[1 1 1 1 1 1],'faultSwitch1',1,'faultSwitch2',1,'faultSwitch3',1,'faultSwitch4',1, ...
 'Rs_extra_val',0,'RcapESR',0.01,'RcapFaultEnable',0,'RcapRampSlope',0,'RcapRampStart',10, ...
 'PvLLSwitchTimes',[100 200],'Irr',200,'Temp',25,'Pload',1500,'PvLLFaultR',0.01,'RsRampSlope',0,'RsRampStart',10);
set_param('Simulink','StopTime','1.0');
runcase = @(ov) local_run(base,ov);

% --- sweep PV L-L fault resistance (target: partial sag + recovery, Fig 9) ---
Rll=[0.5 2 5 10];
figure('Visible','off','Position',[100 100 1200 900]);
for i=1:numel(Rll)
    o=runcase(struct('PvLLSwitchTimes',[0.4 200],'PvLLFaultR',Rll(i)));
    vp=o.get('Vpv_log');
    subplot(numel(Rll),1,i); plot(vp.time,vp.signals.values,'r'); grid on;
    title(sprintf('PV L-L fault, R_{fault}=%.1f \\Omega   (Vpv_{end}=%.1f V)',Rll(i),mean(vp.signals.values(end-2000:end))));
    xlabel('Time (s)'); ylabel('V');
end
saveas(gcf,fullfile(outdir,'tune_pv_ll.png')); close(gcf);

% --- sweep DC-link ESR ramp slope (target: droop like Fig 12) ---
Sl=[5 20 50 100];
figure('Visible','off','Position',[100 100 1200 900]);
for i=1:numel(Sl)
    o=runcase(struct('RcapFaultEnable',1,'RcapRampSlope',Sl(i),'RcapRampStart',0.3));
    vd=o.get('Vdc_log');
    subplot(numel(Sl),1,i); plot(vd.time,vd.signals.values,'g'); grid on;
    title(sprintf('DC-link ESR ramp %g \\Omega/s   (Vdc_{end}=%.1f V, ripple_{pp}=%.1f V)',Sl(i), ...
        mean(vd.signals.values(end-2000:end)), peak2peak(vd.signals.values(end-20000:end))));
    xlabel('Time (s)'); ylabel('V');
end
saveas(gcf,fullfile(outdir,'tune_dclink.png')); close(gcf);

% --- PV Rs progressive ramp (target: gradual droop, Fig 10) ---
figure('Visible','off','Position',[100 100 1200 500]);
o=runcase(struct('Rs_extra_val',5,'RsRampSlope',20,'RsRampStart',0.3));
vp=o.get('Vpv_log');
plot(vp.time,vp.signals.values,'r'); grid on;
title('PV Rs increase, progressive ramp (slope 20 \Omega/s from t=0.3 s, cap 5 \Omega)');
xlabel('Time (s)'); ylabel('V');
saveas(gcf,fullfile(outdir,'tune_pv_rs.png')); close(gcf);
disp('TUNING DONE');

function o = local_run(base,ov)
  c=base; f=fieldnames(ov); for i=1:numel(f), c.(f{i})=ov.(f{i}); end
  f=fieldnames(c); for i=1:numel(f), assignin('base',f{i},c.(f{i})); end
  o=sim('Simulink','SimulationMode','accelerator');
end
