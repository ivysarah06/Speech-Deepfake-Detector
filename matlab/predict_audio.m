function result = predict_audio(audioFile, modelFile)
    % Predict one audio file using the trained dual-GMM model.
    % Positive score => Genuine; negative score => Spoof.
    % Score is a log-likelihood difference, not a probability.

    projectRoot = fileparts(fileparts(mfilename('fullpath')));
    matlabFolder = fullfile(projectRoot, 'matlab');

    baseDir = 'D:\ASV_2017\baseline_CM\baseline_CM';
    cqccFolder = fullfile(baseDir, 'CQCC_v1.0');
    utilityFolder = fullfile(baseDir, 'utility');
    vlfeatFolder = fullfile(utilityFolder, 'vlfeat', 'mexw64');

    if ~isfile(audioFile)
        error('Input audio file does not exist: %s', audioFile);
    end
    if ~isfile(modelFile)
        error('Trained model file does not exist: %s', modelFile);
    end

    addpath(genpath(cqccFolder));
    addpath(utilityFolder);
    addpath(vlfeatFolder);
    addpath(matlabFolder, '-begin');

    if isempty(which('cqcc')) || isempty(which('tkeo')) || ...
            isempty(which('compute_llk'))
        error('CQCC, TKEO, or compute_llk could not be found on the MATLAB path.');
    end

    model = load(modelFile, 'genuineGMM', 'spoofGMM');
    if ~isfield(model,'genuineGMM') || ~isfield(model,'spoofGMM')
        error('Model file does not contain genuineGMM and spoofGMM.');
    end

    [x, fs] = audioread(audioFile);

    [cqccFeatures, ~, TimeVec] = cqcc( ...
        x, fs, 96, fs/2, fs/2^10, 16, 29, 'ZsdD');

    tkeoFeatures = tkeo(x, fs, TimeVec);
    combinedFeatures = [cqccFeatures; tkeoFeatures(:,1)'];

    if size(combinedFeatures,1) ~= 91
        error('Expected 91 feature rows; received %d.', size(combinedFeatures,1));
    end

    llkGenuine = mean(compute_llk( ...
        combinedFeatures, model.genuineGMM.m, model.genuineGMM.s, model.genuineGMM.w));

    llkSpoof = mean(compute_llk( ...
        combinedFeatures, model.spoofGMM.m, model.spoofGMM.s, model.spoofGMM.w));

    score = llkGenuine - llkSpoof;

    if score >= 0
        label = 'GENUINE';
    else
        label = 'SPOOF';
    end

    result = struct();
    result.label = label;
    result.score = score;
    result.llk_genuine = llkGenuine;
    result.llk_spoof = llkSpoof;
    result.frames = size(combinedFeatures,2);
    result.sample_rate = fs;
end
