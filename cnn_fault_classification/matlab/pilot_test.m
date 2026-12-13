% Quick pilot: 1 run per class; writes its own log so progress is visible.
cfg = gen_config();
cfg.runsPerClass = 1;
logf = fullfile(cfg.projectDir,'pilot_log.txt');
fid = fopen(logf,'w');
plan = make_run_plan(cfg);
mdl = cfg.model;
set_param(mdl,'StopTime',num2str(cfg.stopTime));
fsSim = 1/str2double(get_param(mdl,'FixedStep'));
decFac = round(fsSim/cfg.fsTarget);
fprintf(fid,'decFac=%d  (%.0f Hz -> %d Hz)\n', decFac, fsSim, cfg.fsTarget); 
for k=1:numel(plan)
    p=plan(k); fn=fieldnames(p.vars);
    for i=1:numel(fn), assignin('base',fn{i},p.vars.(fn{i})); end
    t0=tic;
    try
        o=sim(mdl,'SimulationMode',cfg.simMode);
        vi=o.get('Vinv_log'); vp=o.get('Vpv_log'); vd=o.get('Vdc_log');
        raw=[vi.signals.values, vp.signals.values, vd.signals.values];
        n=ceil(size(raw,1)/decFac); Xd=zeros(n,5);
        for c=1:5
            tmp=decimate(double(raw(:,c)),5); tmp=decimate(tmp,decFac/5);
            Xd(1:numel(tmp),c)=tmp; n=min(n,numel(tmp));
        end
        Xd=single(Xd(1:n,:));
        fprintf(fid,'[%d] %-24s raw=%d dec=%d VinvRMS=%6.1f VpvEnd=%6.1f VdcRip=%6.1f %.1fs\n', ...
            k, p.class, size(raw,1), size(Xd,1), rms(Xd(:,1)), mean(Xd(end-500:end,4)), ...
            peak2peak(Xd(end-2000:end,5)), toc(t0));
    catch e
        fprintf(fid,'[%d] %s ERROR: %s\n', k, p.class, e.message);
    end
end
fprintf(fid,'PILOT OK\n'); fclose(fid);
