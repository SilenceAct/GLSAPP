function model = glsapp(X, labels, coordinates, options)
%GLSAPP Learn a global-local spatially aware projection.
%   MODEL = GLSAPP(X, LABELS, COORDINATES, OPTIONS) learns a linear
%   projection from labeled hyperspectral samples.
%
%   X is an N-by-P matrix, LABELS is an N-by-1 vector, and COORDINATES is
%   an N-by-2 matrix containing row and column positions.

if nargin < 4
    options = struct();
end
options = apply_defaults(options, struct( ...
    "NumNeighbors", 9, ...
    "Beta", 1, ...
    "NumDimensions", 20, ...
    "Regularization", 1e-8, ...
    "DistanceScale", "std", ...
    "StoreGraph", false));

validateattributes(X, {'double'}, {'2d', 'nonempty', 'finite'}, mfilename, 'X');
validateattributes(labels, {'double'}, {'vector', 'nonempty', 'finite'}, ...
    mfilename, 'labels');
validateattributes(coordinates, {'double'}, {'2d', 'nonempty', 'finite'}, ...
    mfilename, 'coordinates');
validateattributes(options.NumNeighbors, {'double'}, ...
    {'scalar', 'integer', 'positive'});
validateattributes(options.Beta, {'double'}, {'scalar', 'nonnegative'});
validateattributes(options.NumDimensions, {'double'}, ...
    {'scalar', 'integer', 'positive'});
validateattributes(options.Regularization, {'double'}, ...
    {'scalar', 'nonnegative'});

labels = labels(:);
if size(X, 1) ~= numel(labels) || size(coordinates, 1) ~= size(X, 1)
    error("GLSAPP:SizeMismatch", ...
        "X, labels, and coordinates must contain the same number of samples.");
end
if size(coordinates, 2) ~= 2
    error("GLSAPP:InvalidCoordinates", ...
        "coordinates must be an N-by-2 matrix of row and column positions.");
end
if any(~isfinite(X), "all") || any(~isfinite(coordinates), "all")
    error("GLSAPP:NonfiniteInput", "X and coordinates must contain finite values.");
end
if any(labels <= 0) || any(labels ~= fix(labels))
    error("GLSAPP:InvalidLabels", "labels must contain positive integer class IDs.");
end
if options.NumNeighbors >= size(X, 1)
    error("GLSAPP:InvalidNumNeighbors", ...
        "NumNeighbors must be smaller than the number of training samples.");
end

meanVector = mean(X, 1);
centeredX = X - meanVector;

graphOptions = struct( ...
    "NumNeighbors", options.NumNeighbors, ...
    "Beta", options.Beta, ...
    "DistanceScale", options.DistanceScale);
[M, graphInfo] = construct_glsapp_graph(X, labels, coordinates, graphOptions);

degree = sum(M, 2);
degreeTolerance = max(1, max(abs(degree))) * 1e-12;
degree(abs(degree) < degreeTolerance) = 0;
if any(degree < -degreeTolerance)
    warning("GLSAPP:NonpositiveDegree", ...
        "The signed graph has nonpositive degree entries. " + ...
        "Consider reducing Beta if the eigensystem is unstable.");
end

L = diag(degree) - M;
A = centeredX' * L * centeredX;
B = centeredX' * (degree .* centeredX);

% Remove numerical asymmetry before solving the generalized eigenproblem.
A = (A + A') / 2;
B = (B + B') / 2;
ridgeScale = max(mean(abs(diag(B))), 1);
B = B + options.Regularization * ridgeScale * eye(size(B));

[vectors, values] = eig(A, B, "vector");
isUsable = isfinite(values) & ...
    abs(imag(values)) <= 1e-8 * max(1, abs(real(values)));
values = real(values(isUsable));
vectors = real(vectors(:, isUsable));

zeroTolerance = max(1, max(abs(values))) * 1e-10;
keep = abs(values) > zeroTolerance;
values = values(keep);
vectors = vectors(:, keep);
[values, order] = sort(values, "ascend");
vectors = vectors(:, order);

numDimensions = min([options.NumDimensions, size(vectors, 2), size(X, 2)]);
if numDimensions < 1
    error("GLSAPP:NoProjection", ...
        "No usable projection vectors were found. Check the graph parameters.");
end

projection = vectors(:, 1:numDimensions);
for column = 1:size(projection, 2)
    projection(:, column) = projection(:, column) / norm(projection(:, column));
end

model = struct();
model.Projection = projection;
model.Eigenvalues = values(1:numDimensions);
model.Mean = meanVector;
model.NumInputFeatures = size(X, 2);
model.Options = options;
model.GraphInfo = graphInfo;
if options.StoreGraph
    model.Graph = M;
end
end

function options = apply_defaults(options, defaults)
names = fieldnames(defaults);
for index = 1:numel(names)
    name = names{index};
    if ~isfield(options, name)
        options.(name) = defaults.(name);
    end
end
end
