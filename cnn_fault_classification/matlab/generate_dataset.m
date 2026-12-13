%% GENERATE_DATASET  Run the full sweep and save raw runs for the CNN.
% Produces  data/raw_runs.mat  (-v7.3 / HDF5) containing, per run:
%   X : [nSamples x 5] single  -> [Vinv_a Vinv_b Vinv_c Vpv Vdc]
%   y : class index (1-6)
% Resumable: already-completed runs are skipped if the checkpoint exists.

cfg  = gen_config();
plan = make_run_plan(cfg);
if ~exist(cfg.outDir,'dir'), mkdir(cfg.outDir); end

mdl = cfg.model;
if ~bdIsLoaded(mdl), load_system(fullfile(cfg.projectDir,'Simulink.slx')); end
set_param(mdl,'StopTime',num2str(cfg.stopTime));

ckpt = fullfile(cfg.outDir,'checkpoint.mat');
if exist(ckpt,'file')
    S = load(ckpt); runs = S.runs; startIdx = S.startIdx;
    fprintf('Resuming from run %d/%d\n', startIdx, numel(plan));
else
    runs = cell(numel(plan),1); startIdx = 1;
end

fsSim  = 1/str2double(get_param(mdl,'FixedStep'));
decFac = round(fsSim/cfg.fsTarget);          % 200 kHz -> 10 kHz  = 20

logf = fullfile(cfg.projectDir,'generation_log.txt');
lfid = fopen(logf,'w'); fprintf(lfid,'starting %d runs\n',numel(plan)); fclose(lfid);
tAll = tic;
for k = startIdx:numel(plan)
    p = plan(k);

    tRun = tic;
    ok = false;
    maxAttempts = 4;
    for attempt = 1:maxAttempts
    vars = p.vars;
    if attempt > 1
        % re-draw the operating point and soften the fault a little, then
        % retry, so a diverged run does not silently unbalance the classes
        vars.Irr  = 400 + rand*600;
        vars.Temp = 15  + rand*30;
        if isfield(vars,'Rs_extra_val') && vars.Rs_extra_val > 0
            vars.Rs_extra_val = 2 + rand*3;
        end
        if isfield(vars,'PvLLFaultR') && vars.PvLLFaultR < 50
            vars.PvLLFaultR = 3 + rand*5;
        end
        if isfield(vars,'RcapRampSlope') && vars.RcapRampSlope > 0
            vars.RcapRampSlope = 3 + rand*6;
        end
    end
    fn = fieldnames(vars);
    for i = 1:numel(fn), assignin('base', fn{i}, vars.(fn{i})); end

    try
        o = sim(mdl,'SimulationMode',cfg.simMode);

        vi = o.get('Vinv_log'); vp = o.get('Vpv_log'); vd = o.get('Vdc_log');
        raw = [vi.signals.values, vp.signals.values, vd.signals.values];   % [N x 5]

        if ~all(isfinite(raw(:)))
            error('generate:nonFinite', ...
                  'simulation produced %d non-finite samples', sum(~isfinite(raw(:))));
        end

        % anti-aliased decimation, channel by channel (two stages: 5 then 4)
        n  = ceil(size(raw,1)/decFac);
        Xd = zeros(n, size(raw,2));
        for c = 1:size(raw,2)
            tmp = decimate(double(raw(:,c)), 5);
            tmp = decimate(tmp, decFac/5);
            Xd(1:numel(tmp),c) = tmp;
            n = min(n, numel(tmp));
        end
        Xd = single(Xd(1:n,:));

        runs{k} = struct('X',Xd,'y',p.classIdx,'class',p.class, ...
                         'Irr',vars.Irr,'Temp',vars.Temp,'Pload',vars.Pload);
        ok = true;
    catch runErr
        lfid = fopen(logf,'a');
        if attempt < maxAttempts
            fprintf(lfid,'[%3d/%3d] %-24s attempt %d failed (%s) - retrying\n', ...
                    k, numel(plan), p.class, attempt, runErr.message);
        else
            fprintf(lfid,'[%3d/%3d] %-24s SKIPPED after %d attempts: %s\n', ...
                    k, numel(plan), p.class, maxAttempts, runErr.message);
            runs{k} = [];
        end
        fclose(lfid);
    end
    if ok, break; end
    end

    if ok
        lfid = fopen(logf,'a');
        fprintf(lfid,'[%3d/%3d] %-24s Pload=%4d Irr=%6.1f  %5.1f s\n', ...
                k, numel(plan), p.class, vars.Pload, vars.Irr, toc(tRun));
        fclose(lfid);
    end

    if mod(k,10)==0 || k==numel(plan)
        startIdx = k+1; save(ckpt,'runs','startIdx','-v7.3');
    end
end
lfid=fopen(logf,'a'); fprintf(lfid,'\nSweep finished in %.1f min\n', toc(tAll)/60); fclose(lfid);

%% ---- pack into a flat HDF5-friendly file for Python ----
valid = ~cellfun(@isempty,runs);
runs  = runs(valid);
nR    = numel(runs);
L     = min(cellfun(@(r) size(r.X,1), runs));

Xall = zeros(nR, L, 5, 'single');
yall = zeros(nR,1);
meta = zeros(nR,3);
for i = 1:nR
    Xall(i,:,:) = runs{i}.X(1:L,:);
    yall(i)     = runs{i}.y;
    meta(i,:)   = [runs{i}.Irr runs{i}.Temp runs{i}.Pload];
end

fs      = cfg.fsTarget;
classes = cfg.classes;
outFile = fullfile(cfg.outDir,'raw_runs.mat');
save(outFile,'Xall','yall','meta','fs','classes','-v7.3');

lfid=fopen(logf,'a');
fprintf(lfid,'Saved %d runs x %d samples x 5 channels -> %s\n', nR, L, outFile);
for ci = 1:numel(classes)
    fprintf(lfid,'   %-24s %d runs\n', classes{ci}, sum(yall==ci));
end
fprintf(lfid,'ALL DONE\n'); fclose(lfid);
