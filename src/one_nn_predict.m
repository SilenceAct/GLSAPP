function predictions = one_nn_predict(trainX, trainLabels, testX, blockSize)
%ONE_NN_PREDICT Classify samples using Euclidean one-nearest neighbor.

arguments
    trainX double
    trainLabels double
    testX double
    blockSize (1,1) double {mustBeInteger,mustBePositive} = 5000
end

trainLabels = trainLabels(:);
predictions = zeros(size(testX, 1), 1, "like", trainLabels);
trainNorm = sum(trainX .^ 2, 2)';

for first = 1:blockSize:size(testX, 1)
    last = min(first + blockSize - 1, size(testX, 1));
    block = testX(first:last, :);
    distance = sum(block .^ 2, 2) + trainNorm - 2 * (block * trainX');
    [~, nearest] = min(distance, [], 2);
    predictions(first:last) = trainLabels(nearest);
end
end
