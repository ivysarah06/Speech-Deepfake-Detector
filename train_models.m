clear;
clc;

projectRoot = fileparts(mfilename('fullpath'));
matlabFolder = fullfile(projectRoot, 'matlab');

baseDir = 'D:\ASV_2017\baseline_CM\baseline_CM';
trainFolder = fullfile(baseDir, 'ASVspoof2017_V2_train');
protocolFile = fullfile(baseDir, 'protocol_V2', 'ASVspoof2017_V2_train.trn.txt');
cqccFolder = fullfile(baseDir, 'CQCC_v1.0');
utilityFolder = fullfile(baseDir, 'utility');
vlfeatFolder = fullfile(utilityFolder, 'vlfeat', 'mexw64');

batchFolder = fullfile(projectRoot, 'features_batches');
modelFolder = fullfile(projectRoot, 'models');
modelFile = fullfile(modelFolder, 'trained_gmm_models.mat');

batchSize = 50;
numComponents = 512;
maxIterations = 100;

fprintf('\n=== ASVSPOOF GMM TRAINING ===\n');
fprintf('Project: %s\n', projectRoot);

if ~isfolder(trainFolder), error('Training audio folder missing: %s', trainFolder); end
if ~isfile(protocolFile), error('Training protocol missing: %s', protocolFile); end
if ~isfolder(cqccFolder), error('CQCC folder missing: %s', cqccFolder); end
if ~isfolder(utilityFolder), error('Utility folder missing: %s', utilityFolder); end
if ~isfolder(vlfeatFolder), error('VLFeat MEX folder missing: %s', vlfeatFolder); end

if ~isfolder(batchFolder), mkdir(batchFolder); end
if ~isfolder(modelFolder), mkdir(modelFolder); end

addpath(genpath(cqccFolder));
addpath(utilityFolder);
addpath(vlfeatFolder);
addpath(matlabFolder, '-begin');

if isempty(which('cqcc')) || isempty(which('tkeo')) || ...
        isempty(which('compute_llk')) || isempty(which('vl_gmm'))
    error('One or more required MATLAB functions could not be found. Run check_setup.m first.');
end

fid = fopen(protocolFile, 'r');
if fid == -1, error('Could not open training protocol.'); end
protocol = textscan(fid, '%s %s %s %s %s %s %s', ...
    'Delimiter', ' ', 'MultipleDelimsAsOne', true);
fclose(fid);

filenames = protocol{1};
labels = protocol{2};

if numel(filenames) ~= numel(labels)
    error('Protocol filename and label counts differ.');
end
if any(~ismember(labels, {'genuine','spoof'}))
    error('Unexpected labels in training protocol.');
end

fprintf('Training recordings: %d\n', numel(filenames));
fprintf('Genuine: %d | Spoof: %d\n', sum(strcmp(labels,'genuine')), sum(strcmp(labels,'spoof')));

% ------------------------------------------------------------
% 1. Extract features in resumable batches.
% ------------------------------------------------------------
totalFiles = numel(filenames);
totalBatches = ceil(totalFiles / batchSize);

fprintf('\nFEATURE EXTRACTION: batch size %d, total batches %d\n', batchSize, totalBatches);

for b = 1:totalBatches
    firstIndex = (b-1)*batchSize + 1;
    lastIndex = min(b*batchSize, totalFiles);
    expectedCount = lastIndex-firstIndex+1;

    batchFile = fullfile(batchFolder, sprintf('feature_batch_%04d.mat', b));

    % Resume only if the existing batch has the expected number of entries.
    if isfile(batchFile)
        try
            existing = load(batchFile, 'batchFeatures', 'batchLabels', 'batchFilenames');
            validExisting = isfield(existing,'batchFeatures') && ...
                isfield(existing,'batchLabels') && ...
                isfield(existing,'batchFilenames') && ...
                numel(existing.batchFeatures) == expectedCount && ...
                numel(existing.batchLabels) == expectedCount && ...
                numel(existing.batchFilenames) == expectedCount;
            if validExisting
                fprintf('Skipping verified existing batch %d/%d\n', b, totalBatches);
                continue;
            end
        catch
            fprintf('Existing batch %d is unreadable; regenerating it.\n', b);
        end
    end

    batchFeatures = cell(expectedCount, 1);
    batchLabels = labels(firstIndex:lastIndex);
    batchFilenames = filenames(firstIndex:lastIndex);

    fprintf('\nBatch %d/%d: recordings %d-%d\n', b, totalBatches, firstIndex, lastIndex);

    for k = 1:expectedCount
        globalIndex = firstIndex + k - 1;
        audioFile = fullfile(trainFolder, batchFilenames{k});

        if ~isfile(audioFile)
            error('Missing audio file: %s', audioFile);
        end

        [x, fs] = audioread(audioFile);

        [cqccFeatures, ~, TimeVec] = cqcc( ...
            x, fs, 96, fs/2, fs/2^10, 16, 29, 'ZsdD');

        tkeoFeatures = tkeo(x, fs, TimeVec);
        combinedFeatures = [cqccFeatures; tkeoFeatures(:,1)'];

        if size(combinedFeatures,1) ~= 91 || ...
                size(combinedFeatures,2) ~= size(cqccFeatures,2)
            error('Unexpected feature dimensions for %s.', batchFilenames{k});
        end

        batchFeatures{k} = combinedFeatures;

        if mod(k,10) == 0 || k == expectedCount
            fprintf('Processed %d/%d in this batch (overall %d/%d)\n', ...
                k, expectedCount, globalIndex, totalFiles);
        end

        clear x cqccFeatures TimeVec tkeoFeatures combinedFeatures;
    end

    save(batchFile, 'batchFeatures', 'batchLabels', 'batchFilenames', '-v7');
    fprintf('Saved %s\n', batchFile);
    clear batchFeatures batchLabels batchFilenames;
end

fprintf('\nAll feature batches are ready.\n');

% ------------------------------------------------------------
% 2. Assemble the genuine and spoof feature matrices.
% ------------------------------------------------------------
genuineFeatureCells = cell(0,1);
spoofFeatureCells = cell(0,1);

fprintf('\nLoading batches for GMM training...\n');

for b = 1:totalBatches
    batchFile = fullfile(batchFolder, sprintf('feature_batch_%04d.mat', b));
    if ~isfile(batchFile)
        error('Required batch is missing: %s', batchFile);
    end

    data = load(batchFile, 'batchFeatures', 'batchLabels');
    if numel(data.batchFeatures) ~= numel(data.batchLabels)
        error('Batch feature/label count mismatch: %s', batchFile);
    end

    for k = 1:numel(data.batchFeatures)
        f = data.batchFeatures{k};
        label = data.batchLabels{k};

        if isempty(f) || size(f,1) ~= 91
            error('Invalid feature matrix in %s, entry %d.', batchFile, k);
        end

        if strcmp(label, 'genuine')
            genuineFeatureCells{end+1,1} = f; %#ok<SAGROW>
        elseif strcmp(label, 'spoof')
            spoofFeatureCells{end+1,1} = f; %#ok<SAGROW>
        else
            error('Unexpected label "%s" in %s.', label, batchFile);
        end
    end

    fprintf('Loaded batch %d/%d\n', b, totalBatches);
    clear data;
end

fprintf('\nGenuine recordings loaded: %d\n', numel(genuineFeatureCells));
fprintf('Spoof recordings loaded: %d\n', numel(spoofFeatureCells));

fprintf('Combining genuine features...\n');
genuineData = [genuineFeatureCells{:}];
clear genuineFeatureCells;

fprintf('Combining spoof features...\n');
spoofData = [spoofFeatureCells{:}];
clear spoofFeatureCells;

fprintf('Genuine matrix: %d x %d\n', size(genuineData,1), size(genuineData,2));
fprintf('Spoof matrix: %d x %d\n', size(spoofData,1), size(spoofData,2));

if size(genuineData,1) ~= 91 || size(spoofData,1) ~= 91
    error('GMM input matrices must each have 91 feature rows.');
end

% ------------------------------------------------------------
% 3. Train the two original 512-component, 100-iteration GMMs.
% ------------------------------------------------------------
fprintf('\nTraining genuine GMM (%d components, max %d iterations)...\n', ...
    numComponents, maxIterations);
[genuineGMM.m, genuineGMM.s, genuineGMM.w] = ...
    vl_gmm(genuineData, numComponents, 'verbose', 'MaxNumIterations', maxIterations);
clear genuineData;

fprintf('\nTraining spoof GMM (%d components, max %d iterations)...\n', ...
    numComponents, maxIterations);
[spoofGMM.m, spoofGMM.s, spoofGMM.w] = ...
    vl_gmm(spoofData, numComponents, 'verbose', 'MaxNumIterations', maxIterations);
clear spoofData;

featureInfo = struct();
featureInfo.description = '90 CQCC + mean-absolute TKEO';
featureInfo.feature_dimensions = 91;
featureInfo.cqcc_parameters = '96, fs/2, fs/2^10, 16, 29, ZsdD';
featureInfo.gmm_components = numComponents;
featureInfo.max_iterations = maxIterations;
featureInfo.training_recordings = totalFiles;
featureInfo.score_definition = 'mean LLK genuine minus mean LLK spoof';

save(modelFile, 'genuineGMM', 'spoofGMM', 'featureInfo', '-v7.3');

fprintf('\n============================================\n');
fprintf('GMM TRAINING COMPLETED\n');
fprintf('Saved model: %s\n', modelFile);
fprintf('============================================\n');
