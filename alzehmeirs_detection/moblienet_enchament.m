%% full_pipeline_moblienetv2_ecoc.m
% Full end-to-end script: subset selection, VGG16 feature extraction,
% train linear SVM (ECOC), evaluate on val/test, save model, and plots.
clear; close all; clc;
rng(0);

% ------------- User settings -------------
dataFolder = 'C:\Users\DELL\OneDrive\Desktop\combined_images'; % update if needed
imageSize = [224 224 3];% VGG16 input size
useESRGAN = false; % set true if you have ESRGAN model and adapt preprocess_image
esrganModelFile = fullfile(pwd,'models','esrganNet.mat');
takePerClass = 200;   % <= 200 images per class
trainRatio = 0.8; valRatio = 0.1; testRatio = 0.1;
enhancedRoot = fullfile(pwd,'enhanced_images_mobilenetv2_200');
if ~exist(enhancedRoot,'dir'), mkdir(enhancedRoot); end

% Toolbox checks
assert(~isempty(ver('nnet')),'Deep Learning Toolbox required.');
assert(~isempty(ver('images')),'Image Processing Toolbox required.');

% ------------- Load full dataset -------------
imdsFull = imageDatastore(dataFolder,'IncludeSubfolders',true,'LabelSource','foldernames');
allFiles = imdsFull.Files;
allLabels = imdsFull.Labels;
classes = categories(allLabels);
assert(numel(classes) >= 2, 'Need at least 2 classes.');

% Create subset: up to `takePerClass` images per class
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
    sel = idx(randperm(nAvail, k)); % random selection of k images
    subsetFiles = [subsetFiles; allFiles(sel)]; %#ok<AGROW>
    subsetLabels = [subsetLabels; repmat(cls, k, 1)]; %#ok<AGROW>
end

% Create imageDatastore from subset
imds = imageDatastore(subsetFiles, 'Labels', categorical(subsetLabels));
fprintf('Subset created: total images = %d (up to %d per class)\n', numel(imds.Files), takePerClass);
disp(countEachLabel(imds));

% Split 80/10/10
[imdsTrain, imdsRest] = splitEachLabel(imds, trainRatio, 'randomized');
valFraction = valRatio / (valRatio + testRatio);
[imdsVal, imdsTest] = splitEachLabel(imdsRest, valFraction, 'randomized');
fprintf('Images: Train=%d, Val=%d, Test=%d\n', numel(imdsTrain.Files), numel(imdsVal.Files), numel(imdsTest.Files));

% ------------- Load moblienetv2 and pick feature layer -------------
try
    net = mobilenetv2;
catch
    error('Install "Deep Learning Toolbox Model for MobileNet-v2 Network" from Add-On Explorer.');
end

% Automatic feature layer detection
layers = net.Layers;

layerIdx = find(arrayfun(@(L) ...
    isa(L,'nnet.cnn.layer.ClassificationOutputLayer'), ...
    layers),1);

featLayer = layers(layerIdx-1).Name;

fprintf('Using MobileNetV2 feature layer: %s\n', featLayer);

% Preprocess handle
preprocessFcn = @(x)preprocess_image(x, imageSize, useESRGAN, esrganModelFile);

% ------------- Enhance, save and extract features (train/val/test) -------------
[trainF, trainL] = simpleExtractSave(imdsTrain, net, featLayer, preprocessFcn, enhancedRoot, 'train');
[valF,   valL]   = simpleExtractSave(imdsVal,   net, featLayer, preprocessFcn, enhancedRoot, 'val');
[testF,  testL]  = simpleExtractSave(imdsTest,  net, featLayer, preprocessFcn, enhancedRoot, 'test');

% Ensure labels are categorical
trainL = categorical(trainL);
valL   = categorical(valL);
testL  = categorical(testL);

% ------------- Train classifier (linear SVM via ECOC) -------------
% Feature scaling (z-score) — compute params on train and apply to val/test
mu = mean(trainF,1);
sigma = std(trainF,[],1);
sigma(sigma==0) = 1; % avoid divide-by-zero

trainF_s = (trainF - mu) ./ sigma;
valF_s   = (valF   - mu) ./ sigma;
testF_s  = (testF  - mu) ./ sigma;

% Template and ECOC training
t = templateLinear('Learner','svm','Regularization','ridge');
mdl = fitcecoc(trainF_s, trainL, 'Learners', t, 'Coding','onevsall', 'ObservationsIn','rows');

% Save model and scaling params
save(fullfile(enhancedRoot,'svm_ecoc_model.mat'),'mdl','mu','sigma','featLayer');

% ------------- Predict on val and test sets -------------
valPred = predict(mdl, valF_s);
testPred = predict(mdl, testF_s);

% ------------- Compute metrics: per-class Precision, Recall, F1, Support -------------
% Using test set (you can repeat for val set if desired)
[C, order] = confusionmat(testL, testPred);
numClassesTest = numel(order);
precision = zeros(numClassesTest,1);
recall = zeros(numClassesTest,1);
f1 = zeros(numClassesTest,1);
support = sum(C,2);

for k = 1:numClassesTest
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

% Print results
fprintf('\n=== Classification metrics (Test set) ===\n');
fprintf('%-25s %-8s %-12s %-10s %-10s\n', 'Class', 'Support', 'Precision(%)', 'Recall(%)', 'F1(%)');
for k = 1:numClassesTest
    fprintf('%-25s %-8d %-12.2f %-10.2f %-10.2f\n', ...
        char(order(k)), support(k), precision(k)*100, recall(k)*100, f1(k)*100);
end
fprintf('\nOverall accuracy: %.2f%%\n', overallAccuracy*100);
fprintf('Macro-avg Precision: %.2f%% | Macro-avg Recall: %.2f%% | Macro-avg F1: %.2f%%\n', ...
    macroPrecision*100, macroRecall*100, macroF1*100);

% ------------- Plot confusion heatmap (normalized) -------------
figure('Name','Confusion Matrix (normalized)','NumberTitle','off');
confMatNorm = C ./ sum(C,2);
confMatNorm(isnan(confMatNorm)) = 0;
heatmap(cellstr(order), cellstr(order), confMatNorm, 'ColorbarVisible','on');
title('Normalized confusion matrix (rows = true class)');
xlabel('Predicted class'); ylabel('True class');

% Save confusion plot
saveas(gcf, fullfile(enhancedRoot, 'confusion_matrix_normalized.png'));

% ------------- Optional: validation metrics display -------------
[Cv, orderv] = confusionmat(valL, valPred);
accVal = sum(diag(Cv))/sum(Cv(:));
fprintf('Validation accuracy: %.2f%%\n', accVal*100);

%% ---------------- Helper functions ----------------
function [features, labels] = simpleExtractSave(imdsSplit, net, featLayer, preprocessFcn, enhancedRoot, splitName)
    files = imdsSplit.Files;
    labels = imdsSplit.Labels;
    n = numel(files);
    if n == 0
        features = zeros(0,0,'single');
        labels = categorical([]);
        return;
    end
    % determine feature dimension using first image
    sample = imread(files{1});
    x0 = preprocessFcn(sample);
    x0 = im2single(x0);
    f0 = activations(net, x0, featLayer, 'OutputAs','rows');
    featDim = size(f0,2);
    features = zeros(n, featDim, 'single');
    splitFolder = fullfile(enhancedRoot, splitName);
    if ~exist(splitFolder,'dir'), mkdir(splitFolder); end

    for i = 1:n
        imgPath = files{i};
        img = imread(imgPath);
        try
            x = preprocessFcn(img);
        catch
            x = imresize(img, [size(x0,1) size(x0,2)]);
        end
        x = im2single(x);

        % save enhanced image
        cls = char(labels(i));
        clsFolder = fullfile(splitFolder, cls);
        if ~exist(clsFolder,'dir'), mkdir(clsFolder); end
        [~, name, ~] = fileparts(imgPath);
        try
            imwrite(im2uint8(x), fullfile(clsFolder, [name, '_enh.png']));
        catch
            % if write fails, skip saving but continue extracting features
        end

        % extract features
        f = activations(net, x, featLayer, 'OutputAs','rows');
        features(i,:) = single(f);

        if mod(i,200)==0
            fprintf('%s: processed %d/%d\n', splitName, i, n);
        end
    end
end

function out = preprocess_image(img, imageSize, useESRGAN, esrganModelFile)
    if ischar(img) || isstring(img)
        img = imread(char(img));
    end
    if size(img,3) == 1
        img = repmat(img,1,1,3);
    end
    % CLAHE on L (LAB)
    try
        lab = rgb2lab(img);
        L = lab(:,:,1)/100;
        L = adapthisteq(L,'NumTiles',[8 8],'ClipLimit',0.01);
        lab(:,:,1) = L*100;
        imgCLAHE = lab2rgb(lab);
        imgCLAHE = im2uint8(max(0,min(1,imgCLAHE)));
    catch
        g = rgb2gray(img);
        g2 = adapthisteq(g);
        imgCLAHE = cat(3,g2,g2,g2);
    end
    % ESRGAN placeholder
    if useESRGAN && exist(esrganModelFile,'file')
        try
            tmp = load(esrganModelFile);
            if isfield(tmp,'esrganNet')
                imgEnhanced = imgCLAHE; % replace with actual ESRGAN inference if available
            else
                imgEnhanced = imgCLAHE;
            end
        catch
            imgEnhanced = imgCLAHE;
        end
    else
        imgEnhanced = imgCLAHE;
    end
    out = imresize(imgEnhanced, imageSize(1:2));
    if size(out,3) == 1, out = repmat(out,1,1,3); end