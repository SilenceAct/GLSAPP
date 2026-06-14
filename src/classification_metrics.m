function metrics = classification_metrics(trueLabels, predictedLabels)
%CLASSIFICATION_METRICS Compute per-class accuracy, AA, OA, and kappa.

trueLabels = trueLabels(:);
predictedLabels = predictedLabels(:);
if numel(trueLabels) ~= numel(predictedLabels)
    error("GLSAPP:SizeMismatch", ...
        "trueLabels and predictedLabels must have the same length.");
end

classes = unique([trueLabels; predictedLabels]);
[~, trueIndex] = ismember(trueLabels, classes);
[~, predictedIndex] = ismember(predictedLabels, classes);
confusion = accumarray([trueIndex, predictedIndex], 1, ...
    [numel(classes), numel(classes)]);

support = sum(confusion, 2);
perClass = diag(confusion) ./ support;
overall = sum(diag(confusion)) / sum(confusion, "all");
average = mean(perClass, "omitnan");
expected = (sum(confusion, 2)' * sum(confusion, 1)') / sum(confusion, "all") ^ 2;
kappa = (overall - expected) / (1 - expected);

metrics = struct();
metrics.Classes = classes;
metrics.ConfusionMatrix = confusion;
metrics.PerClassAccuracy = perClass;
metrics.AverageAccuracy = average;
metrics.OverallAccuracy = overall;
metrics.Kappa = kappa;
end
