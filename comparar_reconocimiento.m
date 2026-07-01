%% comparar_reconocimiento_v3_1.m
% Comparativa de RECONOCIMIENTO FACIAL (v3.1 con evalModel incluido)
% Modelos:
%   1) HOG + ECOC (SVM multiclase)
%   2) PCA (Eigenfaces) + 1-NN (cosine)
%   3) PCA (100D) + LDA (Fisherfaces)
%   4) LBP + ECOC (SVM)
%   5) PCA (Eigenfaces) + 1-NN (euclidean) [equiv. facerecog2]
%   6) PCA (Eigenfaces) + kNN (k=3, cosine)
%
% Salidas: tabla accuracies/tiempos, confusiones, gráfico barras.
% Compatibilidad: versiones antiguas de MATLAB (sin im2gray).

clear; clc; close all;

%% Rutas
windows = true;
if windows
    baseFolder  = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition';
    trainFolder = fullfile(baseFolder, 'Train');
    testFolder  = fullfile(baseFolder, 'Prueba');
    outDir      = fullfile(baseFolder, 'resultados_comparativa');
else
    baseFolder  = '.';
    trainFolder = './train';
    testFolder  = './test';
    outDir      = './resultados_comparativa';
end
if ~(exist(trainFolder,'dir')==7) || ~(exist(testFolder,'dir')==7)
    error('Revisa las carpetas Train y Prueba.');
end

%% Cargar conjuntos (imageSet por persona)
Train   = imageSet(trainFolder, 'recursive');
TestSet = imageSet(testFolder,  'recursive');
personIndex = {Train.Description};  % etiquetas (s1..s40)
imgSize = [150 150];

fprintf('Clases: %d | Train imgs: %d | Test imgs: %d\n', ...
    numel(Train), sum([Train.Count]), sum([TestSet.Count]));

%% ========= 1) HOG + ECOC =========
fprintf('\n[1/6] Entrenando HOG + ECOC...\n');
[tFeatures, tLabels] = buildHOG(Train, imgSize);
tic; mdl_HOG = fitcecoc(tFeatures, tLabels); tTrain_HOG = toc;
[acc_HOG, CM_HOG] = evalModel(@(I)extractHOGFeatures(I), mdl_HOG, TestSet, personIndex, imgSize);
fprintf('Accuracy HOG+ECOC = %.2f %%\n', 100*acc_HOG);

%% ========= 2) PCA (Eigenfaces) + 1-NN (cosine) =========
fprintf('\n[2/6] Entrenando PCA + 1-NN (cosine)...\n');
[Xtr, Ltr] = buildRawPixels(Train, imgSize);
[m, Wpca, projTr] = trainPCA(Xtr, 0.95);   % 95% energía (cap interno 100)
tic; tTrain_PCA = toc; % ya entrenado
[acc_PCA_cos, CM_PCA_cos] = evalPCA(Wpca, m, projTr, Ltr, TestSet, personIndex, imgSize, 'cosine');
fprintf('Accuracy PCA+1NN (cosine) = %.2f %%\n', 100*acc_PCA_cos);

%% ========= 3) PCA (100D) + LDA =========
fprintf('\n[3/6] Entrenando PCA->LDA (Fisherfaces)...\n');
[Xtr2, Ltr2] = buildRawPixels(Train, imgSize);
[m2, Wpca2, projTr2] = trainPCA(Xtr2, 0.0, 100);  % 100 componentes
classesNumeric = grp2idx(Ltr2);
tic; ldaMdl = fitcdiscr(projTr2', classesNumeric, 'DiscrimType','linear'); tTrain_LDA = toc;
[acc_LDA, CM_LDA] = evalLDA(Wpca2, m2, ldaMdl, TestSet, personIndex, imgSize);
fprintf('Accuracy PCA(100)+LDA = %.2f %%\n', 100*acc_LDA);

%% ========= 4) LBP + ECOC =========
fprintf('\n[4/6] Entrenando LBP + ECOC...\n');
[tLBP, tLabelsLBP] = buildLBP(Train, imgSize);
tic; mdl_LBP = fitcecoc(tLBP, tLabelsLBP); tTrain_LBP = toc;
[acc_LBP, CM_LBP] = evalModel(@(I)extractLBPFeatures(I,'CellSize',[16 16],'Normalization','L2'), mdl_LBP, TestSet, personIndex, imgSize);
fprintf('Accuracy LBP+ECOC = %.2f %%\n', 100*acc_LBP);

%% ========= 5) PCA + 1-NN (euclidean) =========
fprintf('\n[5/6] Entrenando PCA + 1-NN (euclidean)...\n');
tic; tTrain_PCA_euc = toc; % PCA ya hecho
[acc_PCA_euc, CM_PCA_euc] = evalPCA(Wpca, m, projTr, Ltr, TestSet, personIndex, imgSize, 'euclidean');
fprintf('Accuracy PCA+1NN (euclidean) = %.2f %%\n', 100*acc_PCA_euc);

%% ========= 6) PCA + kNN (k=3, cosine) =========
fprintf('\n[6/6] Entrenando PCA + kNN (k=3, cosine)...\n');
tic; knnMdl = fitcknn(projTr', Ltr, 'NumNeighbors', 3, 'Distance', 'cosine'); tTrain_kNN = toc;
[acc_kNN, CM_kNN] = evalKNN(Wpca, m, knnMdl, TestSet, personIndex, imgSize);
fprintf('Accuracy PCA+kNN(k=3, cosine) = %.2f %%\n', 100*acc_kNN);

%% ====== Resumen y gráficos ======
Accuracies = [acc_HOG, acc_PCA_cos, acc_LDA, acc_LBP, acc_PCA_euc, acc_kNN];
TrainTimes = [tTrain_HOG, tTrain_PCA, tTrain_LDA, tTrain_LBP, tTrain_PCA_euc, tTrain_kNN];
ModelNames = {'HOG+ECOC','PCA+1NN (cos)','PCA->LDA','LBP+ECOC','PCA+1NN (euc)','PCA+kNN-3 (cos)'};

T = table(ModelNames', round(100*Accuracies,2)', TrainTimes', ...
    'VariableNames', {'Modelo','Accuracy_pct','TrainTime_s'});
disp(T);

%outDir = fullfile(pwd, 'resultados_comparativa');
if ~isfolder(outDir), mkdir(outDir); end
writetable(T, fullfile(outDir,'resumen_modelos.csv'));

save(fullfile(outDir,'confusions.mat'), ...
    'CM_HOG','CM_PCA_cos','CM_LDA','CM_LBP','CM_PCA_euc','CM_kNN','personIndex');

figure; bar(100*Accuracies); grid on; ylim([0 100]);
set(gca,'XTickLabel',ModelNames,'XTick',1:numel(ModelNames),'XTickLabelRotation',20);
ylabel('Accuracy (%)'); title('Comparativa de algoritmos de reconocimiento');
drawnow; pause(1);
set(gcf, 'Renderer', 'painters');
print(gcf, fullfile(outDir,'accuracies_bar.png'), '-dpng', '-r150');
disp(['Resultados guardados en: ' outDir]);

%% ================== FUNCIONES AUXILIARES ==================

function [features, labels] = buildHOG(Train, imgSize)
totalTrain = sum([Train.Count]);
sample = read(Train(1),1);
if size(sample,3)==3, sample = rgb2gray(sample); end
sample = imresize(sample, imgSize);
featSample = extractHOGFeatures(sample);
D = numel(featSample);
features = zeros(totalTrain, D);
labels   = cell(totalTrain,1);
row = 1;
for i = 1:numel(Train)
    for j = 1:Train(i).Count
        I = read(Train(i), j);
        if size(I,3)==3, I = rgb2gray(I); end
        I = imresize(I, imgSize);
        features(row,:) = extractHOGFeatures(I);
        labels{row} = Train(i).Description;
        row = row + 1;
    end
end
end

function [X, labels] = buildRawPixels(Train, imgSize)
P = prod(imgSize);
N = sum([Train.Count]);
X = zeros(P, N, 'double');
labels = cell(N,1);
c = 1;
for i = 1:numel(Train)
    for j = 1:Train(i).Count
        I = read(Train(i), j);
        if size(I,3)==3, I = rgb2gray(I); end
        I = imresize(I, imgSize);
        X(:,c) = double(I(:));
        labels{c} = Train(i).Description;
        c = c + 1;
    end
end
end

function [m, Wpca, projTr] = trainPCA(X, energyTarget, maxComp)
if nargin < 3, maxComp = 100; end
m = mean(X,2);
A = X - m;
[U,S,~] = svd(A, 'econ');
sing = diag(S);
if energyTarget > 0
    e = cumsum(sing.^2) / sum(sing.^2);
    r = find(e >= energyTarget, 1, 'first');
    r = min(r, maxComp);
else
    r = min(maxComp, size(U,2));
end
Wpca = U(:,1:r);
projTr = Wpca' * A;  % r x N
end

function [acc, CM] = evalPCA(Wpca, m, proj, Ltr, TestSet, personIndex, imgSize, metric)
if nargin < 8, metric = 'cosine'; end
labelsTr = Ltr(:);
Ntest = sum([TestSet.Count]);
correct = 0;
yTrue = cell(Ntest,1);
yPred = cell(Ntest,1);
row = 1;
for s = 1:numel(TestSet)
    trueLab = TestSet(s).Description;
    for k = 1:TestSet(s).Count
        I = read(TestSet(s),k);
        if size(I,3)==3, I = rgb2gray(I); end
        I = imresize(I, imgSize);
        x = double(I(:));
        a = Wpca' * (x - m);
        switch lower(metric)
            case 'cosine'
                d = 1 - ( (proj' * a) ./ (sqrt(sum(proj'.^2,2))*norm(a)+eps) );
            otherwise % 'euclidean'
                d = vecnorm(proj - a, 2, 1);
        end
        [~, idx] = min(d);
        pred = labelsTr{idx};
        yTrue{row} = trueLab;
        yPred{row} = pred;
        if strcmp(pred, trueLab), correct = correct + 1; end
        row = row + 1;
    end
end
acc = correct / Ntest;
CM = confusionmat(yTrue, yPred, 'Order', personIndex);
end

function [acc, CM] = evalLDA(Wpca, m, ldaMdl, TestSet, personIndex, imgSize)
Ntest = sum([TestSet.Count]);
yTrue = cell(Ntest,1);
yPred = cell(Ntest,1);
correct = 0;
row = 1;
for s = 1:numel(TestSet)
    trueLab = TestSet(s).Description;
    for k = 1:TestSet(s).Count
        I = read(TestSet(s),k);
        if size(I,3)==3, I = rgb2gray(I); end
        I = imresize(I, imgSize);
        x = double(I(:));
        a = Wpca' * (x - m);  % r x 1
        yhat = predict(ldaMdl, a'); % fila
        pred = personIndex{yhat};
        yTrue{row} = trueLab;
        yPred{row} = pred;
        if strcmp(pred, trueLab), correct = correct + 1; end
        row = row + 1;
    end
end
acc = correct / Ntest;
CM = confusionmat(yTrue, yPred, 'Order', personIndex);
end

function [acc, CM] = evalKNN(Wpca, m, knnMdl, TestSet, personIndex, imgSize)
Ntest = sum([TestSet.Count]);
yTrue = cell(Ntest,1);
yPred = cell(Ntest,1);
correct = 0;
row = 1;
for s = 1:numel(TestSet)
    trueLab = TestSet(s).Description;
    for k = 1:TestSet(s).Count
        I = read(TestSet(s),k);
        if size(I,3)==3, I = rgb2gray(I); end
        I = imresize(I, imgSize);
        x = double(I(:));
        a = Wpca' * (x - m);
        pred = predict(knnMdl, a'); % fila
        yTrue{row} = trueLab;
        yPred{row} = char(pred);
        if strcmp(yPred{row}, trueLab), correct = correct + 1; end
        row = row + 1;
    end
end
acc = correct / Ntest;
CM = confusionmat(yTrue, yPred, 'Order', personIndex);
end

function [acc, CM] = evalModel(featFcn, mdl, TestSet, personIndex, imgSize)
% Evalúa modelos basados en extracción de características + clasificador
Ntest = sum([TestSet.Count]);
yTrue = cell(Ntest,1);
yPred = cell(Ntest,1);
correct = 0;
row = 1;
for s = 1:numel(TestSet)
    trueLab = TestSet(s).Description;
    for k = 1:TestSet(s).Count
        I = read(TestSet(s),k);
        if size(I,3)==3, I = rgb2gray(I); end
        I = imresize(I, imgSize);
        f = featFcn(I);
        pred = predict(mdl, f);
        yTrue{row} = trueLab;
        yPred{row} = char(pred);
        if strcmp(yPred{row}, trueLab), correct = correct + 1; end
        row = row + 1;
    end
end
acc = correct / Ntest;
CM = confusionmat(yTrue, yPred, 'Order', personIndex);
end


function [features, labels] = buildLBP(Train, imgSize)
% Extrae características LBP de cada imagen en Train
% Devuelve matriz de características y etiquetas
totalTrain = sum([Train.Count]);

% Longitud del vector LBP con una muestra
sample = read(Train(1),1);
if size(sample,3)==3, sample = rgb2gray(sample); end
sample = imresize(sample, imgSize);
featSample = extractLBPFeatures(sample,'CellSize',[16 16],'Normalization','L2');
D = numel(featSample);

features = zeros(totalTrain, D);
labels   = cell(totalTrain,1);
row = 1;

for i = 1:numel(Train)
    for j = 1:Train(i).Count
        I = read(Train(i), j);
        if size(I,3)==3, I = rgb2gray(I); end
        I = imresize(I, imgSize);
        features(row,:) = extractLBPFeatures(I,'CellSize',[16 16],'Normalization','L2');
        labels{row} = Train(i).Description;
        row = row + 1;
    end
end
end

