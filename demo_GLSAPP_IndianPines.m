function results = demo_GLSAPP_IndianPines(dataDirectory)
%DEMO_GLSAPP_INDIANPINES Reproduce the Indian Pines GLSAPP experiment.
%   Place Indian_pines_corrected.mat and Indian_pines_gt.mat in data/ or
%   pass the directory containing both files.

rootDirectory = fileparts(mfilename("fullpath"));
if nargin < 1
    dataDirectory = fullfile(rootDirectory, "data");
end
addpath(fullfile(rootDirectory, "src"));

cubeFile = fullfile(dataDirectory, "Indian_pines_corrected.mat");
labelFile = fullfile(dataDirectory, "Indian_pines_gt.mat");
if ~isfile(cubeFile) || ~isfile(labelFile)
    error("GLSAPP:MissingDataset", ...
        "Download the Indian Pines files and place them in %s.", dataDirectory);
end

cubeData = load(cubeFile);
labelData = load(labelFile);
cube = get_named_variable(cubeData, "indian_pines_corrected");
groundTruth = get_named_variable(labelData, "indian_pines_gt");

[rows, columns] = find(groundTruth > 0);
linearIndex = sub2ind(size(groundTruth), rows, columns);
allPixels = reshape(double(cube), [], size(cube, 3));
X = allPixels(linearIndex, :);
labels = double(groundTruth(linearIndex));
coordinates = [rows, columns];
[X, normalization] = minmax_normalize(X); %#ok<ASGLU>

numTrials = 10;
trainingRatio = 0.10;
numNeighbors = 9;
beta = 1;
numDimensions = 20;

trialMetrics = struct([]);
bestOverallAccuracy = -inf;
bestPrediction = [];
bestTrainIndex = [];
bestTestIndex = [];

fprintf("GLSAPP on Indian Pines: %d trials, %.0f%% training data\n", ...
    numTrials, 100 * trainingRatio);
for trial = 1:numTrials
    [trainIndex, testIndex] = stratified_split(labels, trainingRatio, trial, 10);
    options = struct( ...
        "NumNeighbors", numNeighbors, ...
        "Beta", beta, ...
        "NumDimensions", numDimensions, ...
        "Regularization", 1e-8, ...
        "DistanceScale", "paper");
    model = glsapp(X(trainIndex, :), labels(trainIndex), ...
        coordinates(trainIndex, :), options);

    trainEmbedding = transform_glsapp(model, X(trainIndex, :));
    testEmbedding = transform_glsapp(model, X(testIndex, :));
    prediction = one_nn_predict(trainEmbedding, labels(trainIndex), testEmbedding);
    metrics = classification_metrics(labels(testIndex), prediction);
    if trial == 1
        trialMetrics = repmat(metrics, numTrials, 1);
    else
        trialMetrics(trial) = metrics;
    end

    fprintf("  trial %2d: OA %.2f%%, AA %.2f%%, kappa %.2f%%\n", ...
        trial, ...
        100 * trialMetrics(trial).OverallAccuracy, ...
        100 * trialMetrics(trial).AverageAccuracy, ...
        100 * trialMetrics(trial).Kappa);

    if trialMetrics(trial).OverallAccuracy > bestOverallAccuracy
        bestOverallAccuracy = trialMetrics(trial).OverallAccuracy;
        bestPrediction = prediction;
        bestTrainIndex = trainIndex;
        bestTestIndex = testIndex;
    end
end

overall = [trialMetrics.OverallAccuracy]';
average = [trialMetrics.AverageAccuracy]';
kappa = [trialMetrics.Kappa]';
perClass = cat(2, trialMetrics.PerClassAccuracy);

results = struct();
results.Settings = struct( ...
    "TrainingRatio", trainingRatio, ...
    "NumTrials", numTrials, ...
    "NumNeighbors", numNeighbors, ...
    "Beta", beta, ...
    "NumDimensions", numDimensions);
results.OverallAccuracy = [mean(overall), std(overall)];
results.AverageAccuracy = [mean(average), std(average)];
results.Kappa = [mean(kappa), std(kappa)];
results.PerClassAccuracy = [mean(perClass, 2), std(perClass, 0, 2)];
results.Trials = trialMetrics;

fprintf("Mean +/- std: OA %.2f +/- %.2f%%, AA %.2f +/- %.2f%%, " + ...
    "kappa %.2f +/- %.2f%%\n", ...
    100 * results.OverallAccuracy(1), 100 * results.OverallAccuracy(2), ...
    100 * results.AverageAccuracy(1), 100 * results.AverageAccuracy(2), ...
    100 * results.Kappa(1), 100 * results.Kappa(2));

classification = zeros(size(labels));
classification(bestTrainIndex) = labels(bestTrainIndex);
classification(bestTestIndex) = bestPrediction;
classificationMap = zeros(size(groundTruth));
classificationMap(linearIndex) = classification;

figure("Name", "GLSAPP Indian Pines classification map");
imagesc(classificationMap);
axis image off;
colormap(indian_pines_colormap());
title(sprintf("GLSAPP classification map (best OA %.2f%%)", ...
    100 * bestOverallAccuracy));
end

function value = get_named_variable(data, expectedName)
if isfield(data, expectedName)
    value = data.(expectedName);
    return;
end
names = fieldnames(data);
if numel(names) ~= 1
    error("GLSAPP:UnexpectedDatasetVariable", ...
        "Expected variable %s in the MAT file.", expectedName);
end
value = data.(names{1});
end

function colors = indian_pines_colormap()
colors = [
    0.0000 0.0000 0.0000
    0.0000 0.4470 0.7410
    0.8500 0.3250 0.0980
    0.9290 0.6940 0.1250
    0.4940 0.1840 0.5560
    0.4660 0.6740 0.1880
    0.3010 0.7450 0.9330
    0.6350 0.0780 0.1840
    0.0000 0.5451 0.2706
    0.1843 0.3098 0.3098
    1.0000 0.4314 0.7059
    0.5647 0.9333 0.5647
    1.0000 0.6471 0.0000
    0.0980 0.0980 0.4392
    1.0000 1.0000 0.0000
    0.7333 1.0000 1.0000
    0.0000 1.0000 0.0000];
end
