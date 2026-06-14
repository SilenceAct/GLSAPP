function embedding = transform_glsapp(model, X)
%TRANSFORM_GLSAPP Project samples with a fitted GLSAPP model.

if size(X, 2) ~= model.NumInputFeatures
    error("GLSAPP:FeatureMismatch", ...
        "X has %d features; the model expects %d.", ...
        size(X, 2), model.NumInputFeatures);
end
embedding = (X - model.Mean) * model.Projection;
end
