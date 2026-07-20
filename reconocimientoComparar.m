%% experimentos_tfg.m
% Script unificado para los dos experimentos del TFG
% Experimento 1: dataset original (10 imgs/persona), 10 semillas distintas
% Experimento 2: dataset aumentado (15 imgs/persona), 10 semillas distintas
%                separando precisión sobre imágenes originales vs aumentadas

clear; clc; close all;

%% Rutas
baseFolder  = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition';
dbFolder    = fullfile(baseFolder, 'Caras');
trainFolder = fullfile(baseFolder, 'Train');
testFolder  = fullfile(baseFolder, 'Prueba');
outDir      = fullfile(baseFolder, 'resultados_experimentos');
if ~isfolder(outDir), mkdir(outDir); end

imgSize    = [150 150];
nSemillas  = 10;
ModelNames = {'HOG+ECOC','PCA+1NN (cos)','PCA->LDA','LBP+ECOC','PCA+1NN (euc)','PCA+kNN-3'};
nModelos   = numel(ModelNames);

%% ============================================================
%% EXPERIMENTO 1 - Dataset original (10 imagenes por persona)
%% ============================================================
fprintf('\n===== EXPERIMENTO 1: Dataset original =====\n');
acc_exp1 = zeros(nSemillas, nModelos);

for s = 1:nSemillas
    fprintf('Semilla %d/%d...\n', s, nSemillas);
    
    % Generar Train/Prueba con dataset original
    generarTrainTest(dbFolder, trainFolder, testFolder, 10, s);
    
    % Ejecutar comparativa
    acc_exp1(s,:) = ejecutarComparativa(trainFolder, testFolder, imgSize);
end

% Estadisticas Experimento 1
media1 = mean(acc_exp1) * 100;
mini1  = min(acc_exp1)  * 100;
maxi1  = max(acc_exp1)  * 100;
desv1  = std(acc_exp1)  * 100;

T1 = table(ModelNames', media1', mini1', maxi1', desv1', ...
    'VariableNames', {'Modelo','Media','Min','Max','Desv'});
disp(T1);
writetable(T1, fullfile(outDir,'exp1_resultados.csv'));

% Grafico Experimento 1
f1 = figure('Visible','on');
bar(media1); grid on; ylim([0 100]);
set(gca,'XTickLabel',ModelNames,'XTick',1:nModelos,'XTickLabelRotation',20);
ylabel('Accuracy (%)'); title('Experimento 1 - Dataset original (media 10 ejecuciones)');
drawnow; pause(1); set(f1,'Renderer','painters');
print(f1, fullfile(outDir,'exp1_accuracies.png'), '-dpng', '-r150');

%% ============================================================
%% EXPERIMENTO 2 - Dataset aumentado (15 imagenes por persona)
%% ============================================================
fprintf('\n===== EXPERIMENTO 2: Dataset aumentado =====\n');
acc_exp2_total = zeros(nSemillas, nModelos);
acc_exp2_orig  = zeros(nSemillas, nModelos);
acc_exp2_aug   = zeros(nSemillas, nModelos);

for s = 1:nSemillas
    fprintf('Semilla %d/%d...\n', s, nSemillas);
    
    % Generar Train/Prueba con dataset aumentado, guardar que imagen fue a test
    idx_test = generarTrainTest(dbFolder, trainFolder, testFolder, 15, s);
    
    % Ejecutar comparativa separando original vs aumentada
    [acc_total, acc_orig, acc_aug] = ejecutarComparativaAumentada(...
        trainFolder, testFolder, imgSize, idx_test);
    
    acc_exp2_total(s,:) = acc_total;
    acc_exp2_orig(s,:)  = acc_orig;
    acc_exp2_aug(s,:)   = acc_aug;
end

% Estadisticas Experimento 2
media2      = mean(acc_exp2_total) * 100;
mini2       = min(acc_exp2_total)  * 100;
maxi2       = max(acc_exp2_total)  * 100;
desv2       = std(acc_exp2_total)  * 100;
media2_orig = mean(acc_exp2_orig)  * 100;
media2_aug  = mean(acc_exp2_aug)   * 100;

T2 = table(ModelNames', media2', mini2', maxi2', desv2', media2_orig', media2_aug', ...
    'VariableNames', {'Modelo','Media','Min','Max','Desv','Media_orig','Media_aug'});
disp(T2);
writetable(T2, fullfile(outDir,'exp2_resultados.csv'));

% Grafico Experimento 2 - total
f2 = figure('Visible','on');
bar(media2); grid on; ylim([0 100]);
set(gca,'XTickLabel',ModelNames,'XTick',1:nModelos,'XTickLabelRotation',20);
ylabel('Accuracy (%)'); title('Experimento 2 - Dataset aumentado (media 10 ejecuciones)');
drawnow; pause(1); set(f2,'Renderer','painters');
print(f2, fullfile(outDir,'exp2_accuracies.png'), '-dpng', '-r150');

% Grafico Experimento 2 - original vs aumentada
f3 = figure('Visible','on');
bar([media2_orig; media2_aug]'); grid on; ylim([0 100]);
set(gca,'XTickLabel',ModelNames,'XTick',1:nModelos,'XTickLabelRotation',20);
legend({'Imagenes originales','Imagenes aumentadas'},'Location','southwest');
ylabel('Accuracy (%)'); title('Experimento 2 - Precision original vs aumentada');
drawnow; pause(1); set(f3,'Renderer','painters');
print(f3, fullfile(outDir,'exp2_orig_vs_aug.png'), '-dpng', '-r150');

fprintf('\nTodo guardado en: %s\n', outDir);

%% ============================================================
%% FUNCIONES AUXILIARES
%% ============================================================

function idx_test = generarTrainTest(dbFolder, trainFolder, testFolder, nImgs, semilla)
    rng(semilla);
    if isfolder(trainFolder), rmdir(trainFolder,'s'); end
    if isfolder(testFolder),  rmdir(testFolder,'s');  end
    mkdir(trainFolder); mkdir(testFolder);
    
    r = randi([1, nImgs], [1, 40]);
    idx_test = r;
    
    for i = 1:40
        srcPerson = fullfile(dbFolder, ['s' num2str(i)]);
        dstTrain  = fullfile(trainFolder, ['s' num2str(i)]);
        dstTest   = fullfile(testFolder,  ['s' num2str(i)]);
        if ~isfolder(dstTrain), mkdir(dstTrain); end
        if ~isfolder(dstTest),  mkdir(dstTest);  end
        
        for j = 1:nImgs
            archivo  = [num2str(j) '.pgm'];
            archivo2 = ['s' num2str(i) '_' num2str(j) '.pgm'];
            fuente   = fullfile(srcPerson, archivo);
            if ~isfile(fuente), continue; end
            if j == r(i)
                copyfile(fuente, fullfile(dstTest, archivo2));
            else
                copyfile(fuente, fullfile(dstTrain, archivo2));
            end
        end
    end
end

function acc = ejecutarComparativa(trainFolder, testFolder, imgSize)
    Train   = imageSet(trainFolder, 'recursive');
    TestSet = imageSet(testFolder,  'recursive');
    personIndex = {Train.Description};
    
    % HOG + ECOC
    [tF, tL] = buildHOG(Train, imgSize);
    mdl_HOG = fitcecoc(tF, tL);
    acc_HOG = evalModel(@(I)extractHOGFeatures(I), mdl_HOG, TestSet, personIndex, imgSize);
    
    % PCA
    [Xtr, Ltr] = buildRawPixels(Train, imgSize);
    [m, Wpca, projTr] = trainPCA(Xtr, 0.95);
    acc_PCA_cos = evalPCA(Wpca, m, projTr, Ltr, TestSet, personIndex, imgSize, 'cosine');
    
    % PCA + LDA
    [Xtr2, Ltr2] = buildRawPixels(Train, imgSize);
    [m2, Wpca2, projTr2] = trainPCA(Xtr2, 0.0, 100);
    classesNum = grp2idx(Ltr2);
    ldaMdl = fitcdiscr(projTr2', classesNum, 'DiscrimType','linear');
    acc_LDA = evalLDA(Wpca2, m2, ldaMdl, TestSet, personIndex, imgSize);
    
    % LBP + ECOC
    [tLBP, tLBP_L] = buildLBP(Train, imgSize);
    mdl_LBP = fitcecoc(tLBP, tLBP_L);
    acc_LBP = evalModel(@(I)extractLBPFeatures(I,'CellSize',[16 16],'Normalization','L2'), ...
        mdl_LBP, TestSet, personIndex, imgSize);
    
    % PCA + 1NN euclidean
    acc_PCA_euc = evalPCA(Wpca, m, projTr, Ltr, TestSet, personIndex, imgSize, 'euclidean');
    
    % PCA + kNN
    knnMdl = fitcknn(projTr', Ltr, 'NumNeighbors', 3, 'Distance', 'cosine');
    acc_kNN = evalKNN(Wpca, m, knnMdl, TestSet, personIndex, imgSize);
    
    acc = [acc_HOG, acc_PCA_cos, acc_LDA, acc_LBP, acc_PCA_euc, acc_kNN];
end

function [acc_total, acc_orig, acc_aug] = ejecutarComparativaAumentada(...
        trainFolder, testFolder, imgSize, idx_test)
    Train   = imageSet(trainFolder, 'recursive');
    TestSet = imageSet(testFolder,  'recursive');
    personIndex = {Train.Description};
    
    % Determinar qué imagen de test es original (<=10) o aumentada (>10)
    isOrig = (idx_test <= 10);  % vector logico 1x40
    
    % HOG + ECOC
    [tF, tL] = buildHOG(Train, imgSize);
    mdl_HOG = fitcecoc(tF, tL);
    [at, ao, au] = evalModelSep(@(I)extractHOGFeatures(I), mdl_HOG, TestSet, personIndex, imgSize, isOrig);
    acc_total(1)=at; acc_orig(1)=ao; acc_aug(1)=au;
    
    % PCA
    [Xtr, Ltr] = buildRawPixels(Train, imgSize);
    [m, Wpca, projTr] = trainPCA(Xtr, 0.95);
    [at, ao, au] = evalPCAsep(Wpca, m, projTr, Ltr, TestSet, personIndex, imgSize, 'cosine', isOrig);
    acc_total(2)=at; acc_orig(2)=ao; acc_aug(2)=au;
    
    % PCA + LDA
    [Xtr2, Ltr2] = buildRawPixels(Train, imgSize);
    [m2, Wpca2, projTr2] = trainPCA(Xtr2, 0.0, 100);
    classesNum = grp2idx(Ltr2);
    ldaMdl = fitcdiscr(projTr2', classesNum, 'DiscrimType','linear');
    [at, ao, au] = evalLDAsep(Wpca2, m2, ldaMdl, TestSet, personIndex, imgSize, isOrig);
    acc_total(3)=at; acc_orig(3)=ao; acc_aug(3)=au;
    
    % LBP + ECOC
    [tLBP, tLBP_L] = buildLBP(Train, imgSize);
    mdl_LBP = fitcecoc(tLBP, tLBP_L);
    [at, ao, au] = evalModelSep(@(I)extractLBPFeatures(I,'CellSize',[16 16],'Normalization','L2'), ...
        mdl_LBP, TestSet, personIndex, imgSize, isOrig);
    acc_total(4)=at; acc_orig(4)=ao; acc_aug(4)=au;
    
    % PCA + 1NN euclidean
    [at, ao, au] = evalPCAsep(Wpca, m, projTr, Ltr, TestSet, personIndex, imgSize, 'euclidean', isOrig);
    acc_total(5)=at; acc_orig(5)=ao; acc_aug(5)=au;
    
    % PCA + kNN
    knnMdl = fitcknn(projTr', Ltr, 'NumNeighbors', 3, 'Distance', 'cosine');
    [at, ao, au] = evalKNNsep(Wpca, m, knnMdl, TestSet, personIndex, imgSize, isOrig);
    acc_total(6)=at; acc_orig(6)=ao; acc_aug(6)=au;
end

%% ---- Funciones de construcción ----

function [features, labels] = buildHOG(Train, imgSize)
    totalTrain = sum([Train.Count]);
    sample = read(Train(1),1);
    if size(sample,3)==3, sample = rgb2gray(sample); end
    sample = imresize(sample, imgSize);
    D = numel(extractHOGFeatures(sample));
    features = zeros(totalTrain, D);
    labels = cell(totalTrain,1);
    row = 1;
    for i = 1:numel(Train)
        for j = 1:Train(i).Count
            I = read(Train(i),j);
            if size(I,3)==3, I = rgb2gray(I); end
            I = imresize(I, imgSize);
            features(row,:) = extractHOGFeatures(I);
            labels{row} = Train(i).Description;
            row = row+1;
        end
    end
end

function [X, labels] = buildRawPixels(Train, imgSize)
    P = prod(imgSize); N = sum([Train.Count]);
    X = zeros(P, N, 'double'); labels = cell(N,1); c = 1;
    for i = 1:numel(Train)
        for j = 1:Train(i).Count
            I = read(Train(i),j);
            if size(I,3)==3, I = rgb2gray(I); end
            I = imresize(I, imgSize);
            X(:,c) = double(I(:)); labels{c} = Train(i).Description; c=c+1;
        end
    end
end

function [m, Wpca, projTr] = trainPCA(X, energyTarget, maxComp)
    if nargin < 3, maxComp = 100; end
    m = mean(X,2); A = X - m;
    [U,S,~] = svd(A,'econ'); sing = diag(S);
    if energyTarget > 0
        e = cumsum(sing.^2)/sum(sing.^2);
        r = find(e >= energyTarget,1,'first'); r = min(r,maxComp);
    else
        r = min(maxComp, size(U,2));
    end
    Wpca = U(:,1:r); projTr = Wpca'*A;
end

function [features, labels] = buildLBP(Train, imgSize)
    totalTrain = sum([Train.Count]);
    sample = read(Train(1),1);
    if size(sample,3)==3, sample = rgb2gray(sample); end
    sample = imresize(sample, imgSize);
    D = numel(extractLBPFeatures(sample,'CellSize',[16 16],'Normalization','L2'));
    features = zeros(totalTrain, D); labels = cell(totalTrain,1); row = 1;
    for i = 1:numel(Train)
        for j = 1:Train(i).Count
            I = read(Train(i),j);
            if size(I,3)==3, I = rgb2gray(I); end
            I = imresize(I, imgSize);
            features(row,:) = extractLBPFeatures(I,'CellSize',[16 16],'Normalization','L2');
            labels{row} = Train(i).Description; row=row+1;
        end
    end
end

%% ---- Funciones de evaluación (sin separación) ----

function acc = evalModel(featFcn, mdl, TestSet, personIndex, imgSize)
    Ntest = sum([TestSet.Count]); correct = 0;
    for s = 1:numel(TestSet)
        trueLab = TestSet(s).Description;
        for k = 1:TestSet(s).Count
            I = read(TestSet(s),k);
            if size(I,3)==3, I = rgb2gray(I); end
            I = imresize(I, imgSize);
            pred = char(predict(mdl, featFcn(I)));
            if strcmp(pred, trueLab), correct=correct+1; end
        end
    end
    acc = correct/Ntest;
end

function acc = evalPCA(Wpca, m, proj, Ltr, TestSet, personIndex, imgSize, metric)
    if nargin<8, metric='cosine'; end
    labelsTr = Ltr(:); Ntest = sum([TestSet.Count]); correct = 0;
    for s = 1:numel(TestSet)
        trueLab = TestSet(s).Description;
        for k = 1:TestSet(s).Count
            I = read(TestSet(s),k);
            if size(I,3)==3, I = rgb2gray(I); end
            I = imresize(I, imgSize);
            x = double(I(:)); a = Wpca'*(x-m);
            if strcmpi(metric,'cosine')
                d = 1-((proj'*a)./(sqrt(sum(proj'.^2,2))*norm(a)+eps));
            else
                d = vecnorm(proj-a,2,1)';
            end
            [~,idx] = min(d);
            if strcmp(labelsTr{idx}, trueLab), correct=correct+1; end
        end
    end
    acc = correct/Ntest;
end

function acc = evalLDA(Wpca, m, ldaMdl, TestSet, personIndex, imgSize)
    Ntest = sum([TestSet.Count]); correct = 0;
    for s = 1:numel(TestSet)
        trueLab = TestSet(s).Description;
        for k = 1:TestSet(s).Count
            I = read(TestSet(s),k);
            if size(I,3)==3, I = rgb2gray(I); end
            I = imresize(I, imgSize);
            a = Wpca'*(double(I(:))-m);
            yhat = predict(ldaMdl, a');
            if strcmp(personIndex{yhat}, trueLab), correct=correct+1; end
        end
    end
    acc = correct/Ntest;
end

function acc = evalKNN(Wpca, m, knnMdl, TestSet, personIndex, imgSize)
    Ntest = sum([TestSet.Count]); correct = 0;
    for s = 1:numel(TestSet)
        trueLab = TestSet(s).Description;
        for k = 1:TestSet(s).Count
            I = read(TestSet(s),k);
            if size(I,3)==3, I = rgb2gray(I); end
            I = imresize(I, imgSize);
            a = Wpca'*(double(I(:))-m);
            pred = char(predict(knnMdl, a'));
            if strcmp(pred, trueLab), correct=correct+1; end
        end
    end
    acc = correct/Ntest;
end

%% ---- Funciones de evaluación con separación orig/aug ----

function [acc_total, acc_orig, acc_aug] = evalModelSep(featFcn, mdl, TestSet, personIndex, imgSize, isOrig)
    Ntest = sum([TestSet.Count]);
    correct_t=0; correct_o=0; correct_a=0; n_o=0; n_a=0;
    idx = 1;
    for s = 1:numel(TestSet)
        trueLab = TestSet(s).Description;
        for k = 1:TestSet(s).Count
            I = read(TestSet(s),k);
            if size(I,3)==3, I = rgb2gray(I); end
            I = imresize(I, imgSize);
            pred = char(predict(mdl, featFcn(I)));
            ok = strcmp(pred, trueLab);
            correct_t = correct_t + ok;
            if isOrig(s)
                correct_o=correct_o+ok; n_o=n_o+1;
            else
                correct_a=correct_a+ok; n_a=n_a+1;
            end
            idx=idx+1;
        end
    end
    acc_total = correct_t/Ntest;
    acc_orig  = correct_o/max(n_o,1);
    acc_aug   = correct_a/max(n_a,1);
end

function [acc_total, acc_orig, acc_aug] = evalPCAsep(Wpca, m, proj, Ltr, TestSet, personIndex, imgSize, metric, isOrig)
    if nargin<9, metric='cosine'; end
    labelsTr = Ltr(:); Ntest = sum([TestSet.Count]);
    correct_t=0; correct_o=0; correct_a=0; n_o=0; n_a=0;
    for s = 1:numel(TestSet)
        trueLab = TestSet(s).Description;
        for k = 1:TestSet(s).Count
            I = read(TestSet(s),k);
            if size(I,3)==3, I = rgb2gray(I); end
            I = imresize(I, imgSize);
            x = double(I(:)); a = Wpca'*(x-m);
            if strcmpi(metric,'cosine')
                d = 1-((proj'*a)./(sqrt(sum(proj'.^2,2))*norm(a)+eps));
            else
                d = vecnorm(proj-a,2,1)';
            end
            [~,idx] = min(d);
            ok = strcmp(labelsTr{idx}, trueLab);
            correct_t=correct_t+ok;
            if isOrig(s), correct_o=correct_o+ok; n_o=n_o+1;
            else, correct_a=correct_a+ok; n_a=n_a+1; end
        end
    end
    acc_total = correct_t/Ntest;
    acc_orig  = correct_o/max(n_o,1);
    acc_aug   = correct_a/max(n_a,1);
end

function [acc_total, acc_orig, acc_aug] = evalLDAsep(Wpca, m, ldaMdl, TestSet, personIndex, imgSize, isOrig)
    Ntest = sum([TestSet.Count]);
    correct_t=0; correct_o=0; correct_a=0; n_o=0; n_a=0;
    for s = 1:numel(TestSet)
        trueLab = TestSet(s).Description;
        for k = 1:TestSet(s).Count
            I = read(TestSet(s),k);
            if size(I,3)==3, I = rgb2gray(I); end
            I = imresize(I, imgSize);
            a = Wpca'*(double(I(:))-m);
            yhat = predict(ldaMdl, a');
            ok = strcmp(personIndex{yhat}, trueLab);
            correct_t=correct_t+ok;
            if isOrig(s), correct_o=correct_o+ok; n_o=n_o+1;
            else, correct_a=correct_a+ok; n_a=n_a+1; end
        end
    end
    acc_total = correct_t/Ntest;
    acc_orig  = correct_o/max(n_o,1);
    acc_aug   = correct_a/max(n_a,1);
end

function [acc_total, acc_orig, acc_aug] = evalKNNsep(Wpca, m, knnMdl, TestSet, personIndex, imgSize, isOrig)
    Ntest = sum([TestSet.Count]);
    correct_t=0; correct_o=0; correct_a=0; n_o=0; n_a=0;
    for s = 1:numel(TestSet)
        trueLab = TestSet(s).Description;
        for k = 1:TestSet(s).Count
            I = read(TestSet(s),k);
            if size(I,3)==3, I = rgb2gray(I); end
            I = imresize(I, imgSize);
            a = Wpca'*(double(I(:))-m);
            pred = char(predict(knnMdl, a'));
            ok = strcmp(pred, trueLab);
            correct_t=correct_t+ok;
            if isOrig(s), correct_o=correct_o+ok; n_o=n_o+1;
            else, correct_a=correct_a+ok; n_a=n_a+1; end
        end
    end
    acc_total = correct_t/Ntest;
    acc_orig  = correct_o/max(n_o,1);
    acc_aug   = correct_a/max(n_a,1);
end