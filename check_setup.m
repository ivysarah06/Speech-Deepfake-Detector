clear;
clc;

projectRoot = fileparts(mfilename('fullpath'));
matlabFolder = fullfile(projectRoot, 'matlab');

baseDir = 'D:\ASV_2017\baseline_CM\baseline_CM';
trainFolder = fullfile(baseDir, 'ASVspoof2017_V2_train');
cqccFolder = fullfile(baseDir, 'CQCC_v1.0');
utilityFolder = fullfile(baseDir, 'utility');
vlfeatFolder = fullfile(utilityFolder, 'vlfeat', 'mexw64');

fprintf('\n=== SPEECH FORENSICS SETUP CHECK ===\n');
fprintf('MATLAB version: %s\n', version);
fprintf('Project folder: %s\n', projectRoot);

requiredFolders = {trainFolder, cqccFolder, utilityFolder, vlfeatFolder, matlabFolder};
for k = 1:numel(requiredFolders)
    if ~isfolder(requiredFolders{k})
        error('Required folder not found: %s', requiredFolders{k});
    end
end

addpath(genpath(cqccFolder));
addpath(utilityFolder);
addpath(vlfeatFolder);
addpath(matlabFolder, '-begin');

requiredFiles = {'cqcc', 'tkeo', 'compute_llk', 'vl_gmm'};
for k = 1:numel(requiredFiles)
    fprintf('%-14s : %s\n', requiredFiles{k}, which(requiredFiles{k}));
    if isempty(which(requiredFiles{k}))
        error('Required MATLAB function is unavailable: %s', requiredFiles{k});
    end
end

% Check the VLFeat MEX binary before any long extraction.
fprintf('\nTesting VLFeat GMM MEX function...\n');
testData = rand(3, 100);
[~, ~, ~] = vl_gmm(testData, 2, 'MaxNumIterations', 2);
fprintf('VLFeat test: PASSED\n');

% Test the exact selected feature pipeline on one training recording.
sampleFile = fullfile(trainFolder, 'T_1000001.wav');
if ~isfile(sampleFile)
    error('Sample training recording not found: %s', sampleFile);
end

[x, fs] = audioread(sampleFile);
[cqccFeatures, ~, TimeVec] = cqcc(x, fs, 96, fs/2, fs/2^10, 16, 29, 'ZsdD');
tkeoFeatures = tkeo(x, fs, TimeVec);
combinedFeatures = [cqccFeatures; tkeoFeatures(:,1)'];

fprintf('\n=== FEATURE PIPELINE TEST ===\n');
fprintf('Sample rate: %d Hz\n', fs);
fprintf('CQCC matrix: %d x %d\n', size(cqccFeatures,1), size(cqccFeatures,2));
fprintf('TKEO matrix: %d x %d\n', size(tkeoFeatures,1), size(tkeoFeatures,2));
fprintf('Combined matrix: %d x %d\n', size(combinedFeatures,1), size(combinedFeatures,2));

if size(cqccFeatures,1) ~= 90 || size(tkeoFeatures,2) ~= 2 || ...
        size(combinedFeatures,1) ~= 91 || ...
        size(cqccFeatures,2) ~= size(tkeoFeatures,1)
    error('Feature dimensions do not match the expected 90 + 1 = 91 feature pipeline.');
end

fprintf('\nSETUP CHECK PASSED. No training was started.\n');
