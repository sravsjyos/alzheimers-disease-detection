%% vgg16_metrics_no_enhancement.m
% VGG16 pipeline: feature extraction (fc7) -> linear ECOC-SVM ->
% Accuracy, per-class Precision/Recall/F1, macro averages (val & test).
clear; close all; clc;
rng(0);

% ------------- User settings -------------
dataFolder = 'C:\Users\DELL\OneDrive\Desktop\combined_images'; % <-- update path if needed
takePerClass = 200;   % max images per class
trainRatio = 0.8; valRatio = 0.1; testRatio = 0.1;

% ------------- Toolbox checks -------------
assert(~isempty(ver('nnet')),'Deep Learning Toolbox required.');
assert(~isempty(ver('images')),'Image Processing Toolbox required.');

% ------------- Load full dataset -------------
imdsFull = imageDatastore(dataFolder,'IncludeSubfolders',true,'LabelSource','foldernames');
allFiles = imdsFull.Files;
allLabels = imdsFull.Labels;
classes = categories(allLabels);
assert(numel(classes) >= 2, 'Need at least 2 classes.');

% ------------- Create balanced subset (up to takePerClass per class) -------------
subsetFiles = {};
subsetLabels = [];
for c = 1:numel(classes)
    cls = classes(c);
    idx = find(allLabels == cls);
    nAvail = numel(idx);
    if nAvail == 0
        warning('No images found for class %s', string(cls));
        continue;
    end
    k = min(takePerClass, nAvail);
    sel = idx(randperm(nAvail, k)); % random selection
    subsetFiles = [subsetFiles; allFiles(sel)]; %#ok<AGROW>
    subsetLabels = [subsetLabels; repmat(cls, k, 1)]; %#ok<AGROW>
end

imds = imageDatastore(subsetFiles, 'Labels', categorical(subsetLabels));
fprintf('Dataset: total images = %d (up to %d per class)\n', numel(imds.Files), takePerClass);
disp(countEachLabel(imds));

% ------------- Split 80/10/10 -------------
[imdsTrain, imdsRest] = splitEachLabel(imds, trainRatio, 'randomized');
valFraction = valRatio / (valRatio + testRatio);
[imdsVal, imdsTest] = splitEachLabel(imdsRest, valFraction, 'randomized');
fprintf('Split: Train=%d, Val=%d, Test=%d\n', numel(imdsTrain.Files), numel(imdsVal.Files), numel(imdsTest.Files));

% ------------- Load VGG16 and choose feature layer -------------
try
    net = vgg16;
catch
    error('Install "Deep Learning Toolbox Model for VGG-16 Network" from Add-On Explorer.');
end
inputSize = net.Layers(1).InputSize; % should be [224 224 3]
featLayer = 'fc7'; % 4096-dim fully connected layer
fprintf('VGG16 input size: [%d %d %d], using feature layer: %s\n', inputSize, featLayer);

% ------------- Extract features (no enhancement) -------------
[trainF, trainL] = extractFeaturesNoEnhVGG(imdsTrain, net, featLayer, inputSize);
[valF,   valL]   = extractFeaturesNoEnhVGG(imdsVal,   net, featLayer, inputSize);
[testF,  testL]  = extractFeaturesNoEnhVGG(imdsTest,  net, featLayer, inputSize);

% Ensure categorical labels
trainL = categorical(trainL);
valL   = categorical(valL);
testL  = categorical(testL);

% ------------- Z-score scaling (computed on train) -------------
mu = mean(trainF,1);
sigma = std(trainF,[],1);
sigma(sigma==0) = 1;
trainF_s = (trainF - mu) ./ sigma;
valF_s   = (valF   - mu) ./ sigma;
testF_s  = (testF  - mu) ./ sigma;

% ------------- Train classifier (linear SVM via ECOC) -------------
t = templateLinear('Learner','svm','Regularization','ridge');
mdl = fitcecoc(trainF_s, trainL, 'Learners', t, 'Coding','onevsall', 'ObservationsIn','rows');

% ------------- Predict -------------
valPred  = predict(mdl, valF_s);
testPred = predict(mdl, testF_s);

% ------------- Accuracy -------------
accVal  = mean(valPred == valL) * 100;
accTest = mean(testPred == testL) * 100;

% ------------- Compute per-class Precision, Recall, F1 for validation and test -------------
fprintf('\n================= VALIDATION METRICS (VGG16 fc7) =================\n');
compute_and_print_metrics(valL, valPred);

fprintf('\n=================== TEST METRICS (VGG16 fc7) =====================\n');
compute_and_print_metrics(testL, testPred);

% ------------- Print Accuracy summary -------------
fprintf("\n================= ACCURACY SUMMARY (VGG16 fc7) ==================\n");
fprintf("Validation Accuracy : %.2f %%\n", accVal);
fprintf("Test Accuracy       : %.2f %%\n", accTest);
fprintf("===============================================================\n");

%% ---------------- Helper functions ----------------
function [features, labels] = extractFeaturesNoEnhVGG(imdsSplit, net, featLayer, inputSize)
    files = imdsSplit.Files;
    labels = imdsSplit.Labels;
    n = numel(files);
    if n == 0
        features = zeros(0,0,'single');
        labels = categorical([]);
        return;
    end
    % sample to get feature dimension
    sample = imread(files{1});
    x0 = simplePreprocessVGG(sample, inputSize);
    x0 = im2single(x0);
    f0 = activations(net, x0, featLayer, 'OutputAs','rows');
    featDim = size(f0,2);
    features = zeros(n, featDim, 'single');
    for i = 1:n
        imgPath = files{i};
        img = imread(imgPath);
        x = simplePreprocessVGG(img, inputSize);
        x = im2single(x);
        f = activations(net, x, featLayer, 'OutputAs','rows');
        features(i,:) = single(f);

        if mod(i,200)==0
            fprintf('Extracted %d/%d features\n', i, n);
        end
    end
end

function out = simplePreprocessVGG(img, inputSize)
    % Minimal preprocessing: ensure RGB and resize to network input size.
    if ischar(img) || isstring(img)
        img = imread(char(img));
    end
    if size(img,3) == 1
        img = repmat(img,1,1,3);
    end
    out = imresize(img, inputSize(1:2));
end

function compute_and_print_metrics(trueLabels, predLabels)
    % Ensure categorical and consistent ordering
    trueLabels = categorical(trueLabels);
    predLabels = categorical(predLabels);

    % Use categories present in trueLabels to define rows order
    classes = categories(trueLabels);
    if isempty(classes)
        fprintf('No classes found.\n');
        return;
    end

    [C, order] = confusionmat(trueLabels, predLabels);
    numClasses = numel(order);
    precision = zeros(numClasses,1);
    recall = zeros(numClasses,1);
    f1 = zeros(numClasses,1);
    support = sum(C,2);

    for k = 1:numClasses
        tp = C(k,k);
        fp = sum(C(:,k)) - tp;
        fn = sum(C(k,:)) - tp;
        if (tp + fp) == 0
            precision(k) = 0;
        else
            precision(k) = tp / (tp + fp);
        end
        if (tp + fn) == 0
            recall(k) = 0;
        else
            recall(k) = tp / (tp + fn);
        end
        if (precision(k) + recall(k)) == 0
            f1(k) = 0;
        else
            f1(k) = 2 * (precision(k) * recall(k)) / (precision(k) + recall(k));
        end
    end

    macroPrecision = mean(precision);
    macroRecall = mean(recall);
    macroF1 = mean(f1);
    overallAccuracy = sum(diag(C)) / sum(C(:));

    % Print table header
    fprintf('%-25s %-8s %-12s %-12s %-10s\n', 'Class', 'Support', 'Precision(%)', 'Recall(%)', 'F1(%)');
    for k = 1:numClasses
        fprintf('%-25s %-8d %-12.2f %-12.2f %-10.2f\n', ...
            char(order(k)), support(k), precision(k)*100, recall(k)*100, f1(k)*100);
    end
    fprintf('\nOverall accuracy (from confusion matrix): %.2f%%\n', overallAccuracy*100);
    fprintf('Macro-avg Precision: %.2f%% | Macro-avg Recall: %.2f%% | Macro-avg F1: %.2f%%\n', ...
        macroPrecision*100, macroRecall*100, macroF1*100);
end