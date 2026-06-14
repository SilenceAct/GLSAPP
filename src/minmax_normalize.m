function [normalized, parameters] = minmax_normalize(X, parameters)
%MINMAX_NORMALIZE Scale each feature to [0, 1] without toolbox functions.

if nargin < 2
    parameters.Minimum = min(X, [], 1);
    parameters.Range = max(X, [], 1) - parameters.Minimum;
    parameters.Range(parameters.Range == 0) = 1;
end
normalized = (X - parameters.Minimum) ./ parameters.Range;
end
