%% ensemble_vgg16_mobilenetv2_enhanced_safe.m
% Ensemble with enhanced images (safe saving):
% - Enhance images (CLAHE + optional ESRGAN placeholder)
% - Extract VGG16 (fc7) + MobileNetV2 features
% - Concatenate features (feature-level ensemble)
% - Train linear ECOC-SVM
% - Report Accuracy + per-class Precision / Recall / F1 (val & test)
% - Robust image-saving (filename sanitization, try/catch). Use saveEnhancedImages=false to skip writes.

clear; close all; clc;
rng(0);

%% ------------- User settings -------------
dataFolder   = 'C:\Users\DELL\OneDrive\Desktop\combined_images'; % <-- update
imageSize    = [224 224 3];   % VGG16 & MobileNetV2 input size
useESRGAN    = false;         % set true if you have ESRGAN model
esrganModelFile = fullfile(pwd,'models','esrganNet.mat');

takePerClass = 200;           % max images per class
trainRatio   = 0.8; 
valRatio     = 0.1; 
testRatio    = 0.1;

enhancedRoot = fullfile(pwd,'enhanced_images_ensemble_safe');
if ~exist(enhancedRoot,'dir'), mkdir(enhancedRoot); end

% Toggle: set false to avoid writing enhanced images to disk
saveEnhancedImages = true;

%% ------------- Toolbox checks -------------
assert(~isempty(ver('nnet')),'Deep Learning Toolbox required.');
assert(~isempty(ver('images')),'Image Processing Toolbox required.');

%% ------------- Load full dataset -------------
imdsFull = imageDatastore(dataFolder,'IncludeSubfolders',true,'LabelSource','foldernames');
allFiles  = imdsFull.Files;
allLabels = imdsFull.Labels;
classes   = categories(allLabels);
assert(numel(classes) >= 2, 'Need at least 2 classes.');

% Create balanced subset
subsetFiles  = {};
subsetLabels = [];
for c = 1:numel(classes)
    cls   = classes(c);
    idx   = find(allLabels == cls);
    nAvail = numel(idx);
    if nAvail == 0
        warning('No images found for class %s', string(cls));
        continue;
    end
    k   = min(takePerClass, nAvail);
    sel = idx(randperm(nAvail, k));
    subsetFiles  = [subsetFiles;  allFiles(sel)];   %#ok<AGROW>
    subsetLabels = [subsetLabels; repmat(cls,k,1)]; %#ok<AGROW>
end

imds = imageDatastore(subsetFiles,'Labels',categorical(subsetLabels));
fprintf('Dataset subset: %d images (up to %d per class)\n', numel(imds.Files), takePerClass);
disp(countEachLabel(imds));

%% ------------- Split 80/10/10 -------------
[imdsTrain, imdsRest] = splitEachLabel(imds, trainRatio, 'randomized');
valFraction = valRatio / (valRatio + testRatio);
[imdsVal, imdsTest] = splitEachLabel(imdsRest, valFraction, 'randomized');
fprintf('Split: Train=%d, Val=%d, Test=%d\n', ...
    numel(imdsTrain.Files), numel(imdsVal.Files), numel(imdsTest.Files));

%% ------------- Load VGG16 & MobileNetV2 -------------
% VGG16
try
    netVGG = vgg16;
catch
    error('Install "Deep Learning Toolbox Model for VGG-16 Network" from Add-On Explorer.');
end
featLayerVGG = 'fc7'; % 4096-dim
fprintf('VGG16 feature layer: %s\n', featLayerVGG);

% MobileNetV2
try
    netMob = mobilenetv2;
catch
    error('Install "Deep Learning Toolbox Model for MobileNet v2 Network" from Add-On Explorer.');
end
% feature layer just before classification
layerIdxMob = find(arrayfun(@(L) isa(L,'nnet.cnn.layer.ClassificationOutputLayer'), netMob.Layers), 1, 'first');
if isempty(layerIdxMob) || layerIdxMob == 1
    error('Could not find MobileNetV2 classification output layer.');
end
featLayerMob = netMob.Layers(layerIdxMob-1).Name;
fprintf('MobileNetV2 feature layer: %s\n', featLayerMob);

%% ------------- Preprocess function (enhancement) -------------
preprocessFcn = @(img) preprocess_image(img, imageSize, useESRGAN, esrganModelFile);

%% ------------- Extract enhanced features for both nets (train/val/test) -------------
[trainFVGG, trainFMob, trainL] = extractEnhancedDualSafe( ...
    imdsTrain, netVGG, netMob, featLayerVGG, featLayerMob, ...
    preprocessFcn, enhancedRoot, 'train', saveEnhancedImages);

[valFVGG, valFMob, valL] = extractEnhancedDualSafe( ...
    imdsVal, netVGG, netMob, featLayerVGG, featLayerMob, ...
    preprocessFcn, enhancedRoot, 'val', saveEnhancedImages);

[testFVGG, testFMob, testL] = extractEnhancedDualSafe( ...
    imdsTest, netVGG, netMob, featLayerVGG, featLayerMob, ...
    preprocessFcn, enhancedRoot, 'test', saveEnhancedImages);

trainL = categorical(trainL);
valL   = categorical(valL);
testL  = categorical(testL);

%% ------------- Feature scaling (per-network, then concatenate) -------------
% VGG16 scaling
muVGG = mean(trainFVGG,1);
sgVGG = std(trainFVGG,[],1); sgVGG(sgVGG==0) = 1;
trainFVGG_s = (trainFVGG - muVGG) ./ sgVGG;
valFVGG_s   = (valFVGG   - muVGG) ./ sgVGG;
testFVGG_s  = (testFVGG  - muVGG) ./ sgVGG;

% MobileNetV2 scaling
muMob = mean(trainFMob,1);
sgMob = std(trainFMob,[],1); sgMob(sgMob==0) = 1;
trainFMob_s = (trainFMob - muMob) ./ sgMob;
valFMob_s   = (valFMob   - muMob) ./ sgMob;
testFMob_s  = (testFMob  - muMob) ./ sgMob;

% Concatenate features (ensemble feature-level fusion)
trainF_ens = [trainFVGG_s, trainFMob_s];
valF_ens   = [valFVGG_s,   valFMob_s];
testF_ens  = [testFVGG_s,  testFMob_s];

fprintf('Feature dims: VGG16=%d, MobileNetV2=%d, Ensemble=%d\n', ...
    size(trainFVGG_s,2), size(trainFMob_s,2), size(trainF_ens,2));

%% ------------- Train classifier (linear SVM via ECOC) -------------
t = templateLinear('Learner','svm','Regularization','ridge');
mdl = fitcecoc(trainF_ens, trainL, ...
    'Learners', t, ...
    'Coding', 'onevsall', ...
    'ObservationsIn', 'rows');

%% ------------- Predict -------------
valPred  = predict(mdl, valF_ens);
testPred = predict(mdl, testF_ens);

%% ------------- Accuracy -------------
accVal  = mean(valPred == valL) * 100;
accTest = mean(testPred == testL) * 100;

%% ------------- Metrics: Precision, Recall, F1 (val + test) -------------
fprintf('\n=========== VALIDATION METRICS (Ensemble VGG16+MobileNetV2) ===========\n');
compute_and_print_metrics(valL, valPred);

fprintf('\n============= TEST METRICS (Ensemble VGG16+MobileNetV2) ===============\n');
compute_and_print_metrics(testL, testPred);

fprintf('\n=================== ACCURACY SUMMARY (ENSEMBLE) ===================\n');
fprintf('Validation Accuracy : %.2f %%\n', accVal);
fprintf('Test Accuracy       : %.2f %%\n', accTest);
fprintf('===================================================================\n');

%% ========================================================================
%                            HELPER FUNCTIONS
%% ========================================================================

function [featVGG, featMob, labels] = extractEnhancedDualSafe( ...
        imdsSplit, netVGG, netMob, layerVGG, layerMob, ...
        preprocessFcn, enhancedRoot, splitName, saveEnhanced)

    files  = imdsSplit.Files;
    labels = imdsSplit.Labels;
    n = numel(files);

    if n == 0
        featVGG = zeros(0,0,'single');
        featMob = zeros(0,0,'single');
        labels  = categorical([]);
        return;
    end

    % Use first image to determine feature dimensions
    sample = imread(files{1});
    x0_uint8 = preprocessFcn(sample);   % enhanced uint8
    x0 = im2single(x0_uint8);          % for activations

    f0V = activations(netVGG, x0, layerVGG, 'OutputAs','rows');
    f0M = activations(netMob, x0, layerMob, 'OutputAs','rows');
    dimV = size(f0V,2);
    dimM = size(f0M,2);

    featVGG = zeros(n, dimV, 'single');
    featMob = zeros(n, dimM, 'single');

    splitFolder = fullfile(enhancedRoot, splitName);
    if saveEnhanced && ~exist(splitFolder,'dir'), mkdir(splitFolder); end

    for i = 1:n
        imgPath = files{i};
        img = imread(imgPath);

        try
            x_uint8 = preprocessFcn(img);   % enhanced uint8 image
        catch
            % fallback: simple resize if preprocess fails
            x_uint8 = imresize(img, [size(x0_uint8,1) size(x0_uint8,2)]);
            if size(x_uint8,3)==1, x_uint8 = repmat(x_uint8,1,1,3); end
        end

        x = im2single(x_uint8);

        % ---- Save enhanced image (for report) if allowed ----
        if saveEnhanced
            cls = char(labels(i));
            clsFolder = fullfile(splitFolder, cls);
            if ~exist(clsFolder,'dir'), mkdir(clsFolder); end
            [~, name, ~] = fileparts(imgPath);

            % sanitize filename (replace invalid windows chars)
            safeName = regexprep(name, '[<>:"/\\|?*]', '_');
            safeName = strtrim(safeName);
            if isempty(safeName), safeName = sprintf('img_%04d', i); end

            outFile = fullfile(clsFolder, [safeName, '_enh.png']);
            try
                outImg = im2uint8(max(0,min(1,x)));
                if size(outImg,3) == 1, outImg = repmat(outImg,1,1,3); end
                imwrite(outImg, outFile, 'png');
            catch writeErr
                warning('Could not write image %s: %s\nSkipping save for this image.', outFile, writeErr.message);
                % continue without saving
            end
        end

        % ---- Extract VGG16 & MobileNetV2 features ----
        try
            fV = activations(netVGG, x, layerVGG, 'OutputAs','rows');
        catch actErrV
            warning('VGG activations failed for %s: %s. Using resized fallback.', imgPath, actErrV.message);
            xr = imresize(im2single(img), [size(x0,1) size(x0,2)]);
            if size(xr,3) == 1, xr = repmat(xr,1,1,3); end
            fV = activations(netVGG, xr, layerVGG, 'OutputAs','rows');
        end

        try
            fM = activations(netMob, x, layerMob, 'OutputAs','rows');
        catch actErrM
            warning('MobileNet activations failed for %s: %s. Using resized fallback.', imgPath, actErrM.message);
            xr = imresize(im2single(img), [size(x0,1) size(x0,2)]);
            if size(xr,3) == 1, xr = repmat(xr,1,1,3); end
            fM = activations(netMob, xr, layerMob, 'OutputAs','rows');
        end

        featVGG(i,:) = single(fV);
        featMob(i,:) = single(fM);

        if mod(i,200)==0
            fprintf('%s: processed %d/%d images\n', splitName, i, n);
        end
    end
end

function out = preprocess_image(img, imageSize, useESRGAN, esrganModelFile)
    % If img is path, read it
    if ischar(img) || isstring(img)
        img = imread(char(img));
    end
    % Ensure RGB
    if size(img,3) == 1
        img = repmat(img,1,1,3);
    end

    % ---- CLAHE in LAB color space ----
    try
        lab = rgb2lab(img);
        L = lab(:,:,1)/100;
        L = adapthisteq(L,'NumTiles',[8 8],'ClipLimit',0.01);
        lab(:,:,1) = L*100;
        imgCLAHE = lab2rgb(lab);
        imgCLAHE = im2uint8(max(0,min(1,imgCLAHE)));
    catch
        % fallback to grayscale CLAHE
        g  = rgb2gray(img);
        g2 = adapthisteq(g);
        imgCLAHE = cat(3,g2,g2,g2);
    end

    % ---- ESRGAN placeholder (optional) ----
    if useESRGAN && exist(esrganModelFile,'file')
        try
            tmp = load(esrganModelFile);
            if isfield(tmp,'esrganNet')
                % TODO: replace with actual ESRGAN inference
                imgEnhanced = imgCLAHE;
            else
                imgEnhanced = imgCLAHE;
            end
        catch
            imgEnhanced = imgCLAHE;
        end
    else
        imgEnhanced = imgCLAHE;
    end

    % ---- Resize to network input size, ensure 3 channels ----
    out = imresize(imgEnhanced, imageSize(1:2));
    if size(out,3) == 1
        out = repmat(out,1,1,3);
    end
end

function compute_and_print_metrics(trueLabels, predLabels)
    trueLabels = categorical(trueLabels);
    predLabels = categorical(predLabels);

    [C, order] = confusionmat(trueLabels, predLabels);
    numClasses = numel(order);
    precision = zeros(numClasses,1);
    recall    = zeros(numClasses,1);
    f1        = zeros(numClasses,1);
    support   = sum(C,2);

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
            f1(k) = 2 * (precision(k)*recall(k)) / (precision(k)+recall(k));
        end
    end

    macroPrecision   = mean(precision);
    macroRecall      = mean(recall);
    macroF1          = mean(f1);
    overallAccuracy  = sum(diag(C)) / sum(C(:));

    fprintf('%-25s %-8s %-12s %-12s %-10s\n', ...
        'Class', 'Support', 'Precision(%)', 'Recall(%)', 'F1(%)');
    for k = 1:numClasses
        fprintf('%-25s %-8d %-12.2f %-12.2f %-10.2f\n', ...
            char(order(k)), support(k), precision(k)*100, recall(k)*100, f1(k)*100);
    end
    fprintf('\nOverall accuracy (from confusion matrix): %.2f%%\n', overallAccuracy*100);
    fprintf('Macro-avg Precision: %.2f%% | Macro-avg Recall: %.2f%% | Macro-avg F1: %.2f%%\n', ...
        macroPrecision*100, macroRecall*100, macroF1*100);
end