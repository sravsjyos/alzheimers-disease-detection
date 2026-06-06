%% mobilenetv2_metrics_no_enhancement.m
% MobileNetV2 pipeline: feature extraction -> linear ECOC-SVM ->
% Accuracy, per-class Precision/Recall/F1, macro averages.
clear; close all; clc;
rng(0);

% ------------- User settings -------------
dataFolder = 'C:\Users\DELL\OneDrive\Desktop\combined_images'; % update path if needed
takePerClass = 200;
trainRatio = 0.8; valRatio = 0.1; testRatio = 0.1;

% ------------- Toolbox checks -------------
assert(~isempty(ver('nnet')),'Deep Learning Toolbox required.');
assert(~isempty(ver('images')),'Image Processing Toolbox required.');

% ------------- Load full dataset -------------
imdsFull = imageDatastore(dataFolder,'IncludeSubfolders',true,'LabelSource','foldernames');
allFiles = imdsFull.Files;
allLabels = imdsFull.Labels;
classes = categories(allLabels);

% ------------- Create subset -------------
subsetFiles = {};
subsetLabels = [];
for c = 1:numel(classes)
    cls = classes(c);
    idx = find(allLabels == cls);
    k = min(takePerClass,numel(idx));
    if k == 0, continue; end
    sel = idx(randperm(numel(idx),k));
    subsetFiles = [subsetFiles; allFiles(sel)];
    subsetLabels = [subsetLabels; repmat(cls,k,1)];
end

imds = imageDatastore(subsetFiles, 'Labels', categorical(subsetLabels));
fprintf('Dataset: total images = %d (up to %d per class)\n', numel(imds.Files), takePerClass);
disp(countEachLabel(imds));

% ------------- Split train/val/test -------------
[imdsTrain, imdsRest] = splitEachLabel(imds, trainRatio, 'randomized');
valFraction = valRatio/(valRatio + testRatio);
[imdsVal, imdsTest] = splitEachLabel(imdsRest, valFraction, 'randomized');
fprintf('Split: Train=%d, Val=%d, Test=%d\n', numel(imdsTrain.Files), numel(imdsVal.Files), numel(imdsTest.Files));

% ------------- Load MobileNetV2 -------------
try
    net = mobilenetv2;
catch
    error('Install "Deep Learning Toolbox Model for MobileNet v2 Network" from Add-On Explorer.');
end
inputSize = net.Layers(1).InputSize;
fprintf('MobileNetV2 input size: [%d %d %d]\n', inputSize);

% choose feature layer (just before classification)
layerIdx = find(arrayfun(@(L)isa(L,'nnet.cnn.layer.ClassificationOutputLayer'), net.Layers), 1, 'first');
if isempty(layerIdx) || layerIdx == 1
    error('Could not find classification output layer to determine feature layer.');
end
featLayer = net.Layers(layerIdx-1).Name;
fprintf('Using feature layer: %s\n', featLayer);

% ------------- Extract Features (no enhancement) -------------
[trainF, trainL] = extractFeaturesNoEnh(imdsTrain, net, featLayer, inputSize);
[valF,   valL]   = extractFeaturesNoEnh(imdsVal,   net, featLayer, inputSize);
[testF,  testL]  = extractFeaturesNoEnh(imdsTest,  net, featLayer, inputSize);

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
fprintf('\n================= VALIDATION METRICS =================\n');
compute_and_print_metrics(valL, valPred);

fprintf('\n=================== TEST METRICS =====================\n');
compute_and_print_metrics(testL, testPred);

% ------------- Print Accuracy summary -------------
fprintf("\n================= ACCURACY SUMMARY ==================\n");
fprintf("Validation Accuracy : %.2f %%\n", accVal);
fprintf("Test Accuracy       : %.2f %%\n", accTest);
fprintf("====================================================\n");

%% ---------------- Helper functions ----------------
function [features, labels] = extractFeaturesNoEnh(imdsSplit, net, featLayer, inputSize)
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
    x0 = simplePreprocess(sample, inputSize);
    x0 = im2single(x0);
    f0 = activations(net, x0, featLayer, 'OutputAs','rows');
    featDim = size(f0,2);
    features = zeros(n, featDim, 'single');
    for i = 1:n
        imgPath = files{i};
        img = imread(imgPath);
        x = simplePreprocess(img, inputSize);
        x = im2single(x);
        f = activations(net, x, featLayer, 'OutputAs','rows');
        features(i,:) = single(f);
        if mod(i,200)==0
            fprintf('Extracted %d/%d features\n', i, n);
        end
    end
end

function out = simplePreprocess(img, inputSize)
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