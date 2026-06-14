function [trainIndex, testIndex] = stratified_split(labels, ratio, seed, minPerClass)
%STRATIFIED_SPLIT Create a reproducible class-stratified train/test split.

arguments
    labels double
    ratio (1,1) double {mustBePositive}
    seed (1,1) double {mustBeInteger,mustBeNonnegative} = 1
    minPerClass (1,1) double {mustBeInteger,mustBeNonnegative} = 1
end

labels = labels(:);
rng(seed, "twister");
classes = unique(labels, "stable");
trainIndex = zeros(0, 1);

for classId = classes'
    members = find(labels == classId);
    if ratio < 1
        count = max(floor(numel(members) * ratio), minPerClass);
    else
        count = round(ratio);
    end
    count = min(count, numel(members) - 1);
    if count < 1
        error("GLSAPP:InsufficientClassSamples", ...
            "Class %g must contain at least two samples.", classId);
    end
    order = randperm(numel(members), count);
    trainIndex = [trainIndex; members(order(:))]; %#ok<AGROW>
end

trainIndex = sort(trainIndex);
testIndex = setdiff((1:numel(labels))', trainIndex);
end
