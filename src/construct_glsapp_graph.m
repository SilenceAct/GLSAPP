function [M, info] = construct_glsapp_graph(X, labels, coordinates, options)
%CONSTRUCT_GLSAPP_GRAPH Construct the signed spatial-spectral GLSAPP graph.

if nargin < 4
    options = struct();
end
if ~isfield(options, "NumNeighbors")
    options.NumNeighbors = 9;
end
if ~isfield(options, "Beta")
    options.Beta = 1;
end
if ~isfield(options, "DistanceScale")
    options.DistanceScale = "std";
end

labels = labels(:);
numSamples = size(X, 1);
k = options.NumNeighbors;
if k >= numSamples
    error("GLSAPP:InvalidNumNeighbors", ...
        "NumNeighbors must be smaller than the number of samples.");
end

spectralDistance = pairwise_euclidean(X);
spatialDistance = pairwise_euclidean(coordinates);

switch lower(options.DistanceScale)
    case "std"
        spectralScale = std(spectralDistance(:), 0);
        spatialScale = std(spatialDistance(:), 0);
        spectralWeight = exp(-spectralDistance / max(spectralScale, eps));
        spatialWeight = exp(-spatialDistance / max(spatialScale, eps));
    case "mean"
        spectralScale = mean(spectralDistance(:));
        spatialScale = mean(spatialDistance(:));
        spectralWeight = exp(-spectralDistance / max(spectralScale, eps));
        spatialWeight = exp(-spatialDistance / max(spatialScale, eps));
    case "paper"
        spectralScale = mean(spectralDistance(:));
        spatialScale = spectralScale;
        spectralWeight = exp(-(spectralDistance .^ 2) / ...
            max(spectralScale ^ 2, eps));
        spatialWeight = exp(-(spatialDistance .^ 2) / ...
            max(spatialScale ^ 2, eps));
    otherwise
        error("GLSAPP:InvalidDistanceScale", ...
            "DistanceScale must be ""std"", ""mean"", or ""paper"".");
end
spectralScale = max(spectralScale, eps);
spatialScale = max(spatialScale, eps);
G = zeros(numSamples);
H = zeros(numSamples);

for sample = 1:numSamples
    [~, spectralOrder] = sort(spectralDistance(sample, :), "ascend");
    [~, spatialOrder] = sort(spatialDistance(sample, :), "ascend");

    nearSpectral = spectralOrder(2:k + 1);
    nearSpatial = spatialOrder(2:k + 1);
    nearNeighbors = union(nearSpectral, nearSpatial);
    sameClass = nearNeighbors(labels(nearNeighbors) == labels(sample));
    G(sample, sameClass) = spatialWeight(sample, sameClass) .* ...
        (1 + spectralWeight(sample, sameClass));

    farSpectral = spectralOrder(end - k + 1:end);
    farSpatial = spatialOrder(end - k + 1:end);
    farNeighbors = union(farSpectral, farSpatial);
    differentClass = farNeighbors(labels(farNeighbors) ~= labels(sample));
    repulsiveWeight = spatialWeight(sample, differentClass) .* ...
        (1 + spectralWeight(sample, differentClass));
    H(sample, differentClass) = repulsiveWeight;
    H(differentClass, sample) = repulsiveWeight';
end

% The original implementation solves GLSAPP through a symmetric LPP
% eigensystem. This max rule preserves every directed attractive edge.
M = G - options.Beta * H;
M = max(M, M');
M(1:numSamples + 1:end) = 0;

info = struct();
info.NumSamples = numSamples;
info.NumNeighbors = k;
info.Beta = options.Beta;
info.DistanceScale = options.DistanceScale;
info.SpectralScale = spectralScale;
info.SpatialScale = spatialScale;
info.NumNonzeroEdges = nnz(M);
end

function distance = pairwise_euclidean(X)
squaredNorm = sum(X .^ 2, 2);
squaredDistance = squaredNorm + squaredNorm' - 2 * (X * X');
distance = sqrt(max(squaredDistance, 0));
end
