function run_tests
%RUN_TESTS Run lightweight GLSAPP regression tests.

rootDirectory = fileparts(fileparts(mfilename("fullpath")));
addpath(fullfile(rootDirectory, "src"));

rng(7, "twister");
samplesPerClass = 24;
labels = repelem((1:3)', samplesPerClass);
centers = [0 0 0 0; 3 0 0 0; 0 3 0 0];
X = zeros(numel(labels), 4);
coordinates = zeros(numel(labels), 2);
for classId = 1:3
    index = labels == classId;
    X(index, :) = centers(classId, :) + 0.15 * randn(samplesPerClass, 4);
    coordinates(index, :) = classId * 10 + randn(samplesPerClass, 2);
end

[trainIndex, testIndex] = stratified_split(labels, 0.25, 11, 2);
[trainIndexAgain, testIndexAgain] = stratified_split(labels, 0.25, 11, 2);
assert(isequal(trainIndex, trainIndexAgain));
assert(isequal(testIndex, testIndexAgain));

options = struct( ...
    "NumNeighbors", 3, ...
    "Beta", 0.1, ...
    "NumDimensions", 2, ...
    "Regularization", 1e-6, ...
    "DistanceScale", "std");
model = glsapp(X(trainIndex, :), labels(trainIndex), ...
    coordinates(trainIndex, :), options);
assert(isequal(size(model.Projection), [4, 2]));
assert(all(isfinite(model.Projection), "all"));

trainEmbedding = transform_glsapp(model, X(trainIndex, :));
testEmbedding = transform_glsapp(model, X(testIndex, :));
prediction = one_nn_predict(trainEmbedding, labels(trainIndex), testEmbedding);
metrics = classification_metrics(labels(testIndex), prediction);
assert(metrics.OverallAccuracy > 0.90);

perfect = classification_metrics(labels, labels);
assert(abs(perfect.OverallAccuracy - 1) < eps);
assert(abs(perfect.AverageAccuracy - 1) < eps);
assert(abs(perfect.Kappa - 1) < eps);

fprintf("All GLSAPP tests passed.\n");
end
