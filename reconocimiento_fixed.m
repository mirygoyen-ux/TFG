
%% reconocimiento_fixed.m
% Face Recognition with HOG + ECOC (versión corregida y robusta) + ACCURACY
% - Preasignación dinámica del tamaño HOG
% - Bucle de test compatible con array de imageSet
% - Conversión a escala de grises cuando procede
% - Cálculo de accuracy y matriz de confusión
% - Visualización estable (pausa fija + drawnow)
%
% Autor: Adaptado para Mireya

clear; clc; close all;

windows = true;

%% Rutas base
if windows
    dbFolder    = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\Caras';
    testFolder  = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\Prueba';
    trainFolder = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\Train';
else
    dbFolder    = '../SimpleFaceRecognition/imageDB';
    testFolder  = './test';
    trainFolder = './train';
end

%% (Opcional) Regenerar carpetas de Train/Prueba con 1 imagen aleatoria por persona en Prueba
% >>> Si ya tienes Train/Prueba preparados, comenta este bloque completo <<<
if isfolder(trainFolder), rmdir(trainFolder,'s'); end
if isfolder(testFolder),  rmdir(testFolder,'s');  end
mkdir(trainFolder);
mkdir(testFolder);

rng('shuffle');
%%r = randi([1,10], [1,40]);   % 1 imagen aleatoria por persona irá a Prueba
r = randi([1,15], [1,40]);

for i = 1:40
    srcPerson = fullfile(dbFolder, ['s' num2str(i)]);
    dstTrain  = fullfile(trainFolder, ['s' num2str(i)]);
    dstTest   = fullfile(testFolder,  ['s' num2str(i)]);
    if ~isfolder(dstTrain), mkdir(dstTrain); end
    if ~isfolder(dstTest),  mkdir(dstTest);  end

    %%for j = 1:10
    for j = 1:15
        archivo  = [num2str(j) '.pgm'];
        archivo2 = ['s' num2str(i) '_' num2str(j) '.pgm'];
        fuente   = fullfile(srcPerson, archivo);
        if j == r(i)
            destino = fullfile(dstTest, archivo2);
        else
            destino = fullfile(dstTrain, archivo2);
        end
        copyfile(fuente, destino);
    end
end

%% Cargar conjuntos de imágenes
Train   = imageSet(trainFolder, 'recursive');
Prueba  = imageSet(testFolder,  'recursive'); %#ok<NASGU>
TrainNames  = {Train.Description}; %#ok<NASGU>

fprintf('Train personas: %d | Total imágenes train: %d\n', numel(Train), sum([Train.Count]));
tmpTest = imageSet(testFolder,'recursive');
fprintf('Test  personas: %d | Total imágenes test : %d\n', numel(tmpTest), sum([tmpTest.Count]));

%% Crear características HOG (entrenamiento) de forma robusta
% Total de imágenes y longitud real del descriptor HOG
totalTrain = sum([Train.Count]);

% Obtener tamaño HOG dinámicamente con una muestra
sample = read(Train(1),1);
if size(sample,3)==3, sample = rgb2gray(sample); end
sample = imresize(sample, [150 150]);
featSample = extractHOGFeatures(sample);
featLen    = numel(featSample);

% Preasignación
trainingFeatures = zeros(totalTrain, featLen);
trainingLabel    = cell(totalTrain, 1);
personIndex      = cell(numel(Train), 1);

row = 1;
for i = 1:numel(Train)
    personIndex{i} = Train(i).Description;   % p.ej., 's1','s2',...
    for j = 1:Train(i).Count
        img = read(Train(i), j);
        if size(img,3)==3, img = rgb2gray(img); end
        img = imresize(img, [150 150]);
        trainingFeatures(row, :) = extractHOGFeatures(img);
        trainingLabel{row}       = Train(i).Description;
        row = row + 1;
    end
end

%% Entrenar clasificador multiclase (ECOC con SVMs por defecto)
faceClassifier = fitcecoc(trainingFeatures, trainingLabel);

%% Evaluación sobre el conjunto de prueba
testSet = imageSet(testFolder, 'recursive'); % array de imageSet por persona

% Preparación para métricas
totalTest  = sum([testSet.Count]);
queryFeatures = zeros(totalTest, featLen);
trueLabels = cell(totalTest,1);
predLabels = cell(totalTest,1);

% Preparar carpeta de salida
outDir = fullfile(pwd, 'resultados_reconocimiento');
if ~isfolder(outDir), mkdir(outDir); end
outPairs = fullfile(outDir, 'pares'); if ~isfolder(outPairs), mkdir(outPairs); end

figure(1); clf;
row = 1;
for s = 1:numel(testSet)                      % recorre cada subcarpeta (persona)
    thisTrue = testSet(s).Description;        % etiqueta verdadera (p.ej., 's17')
    for k = 1:testSet(s).Count                % recorre cada imagen dentro de la persona
        queryImage = read(testSet(s), k);
        if size(queryImage,3)==3, queryImage = rgb2gray(queryImage); end
        qImg = imresize(queryImage, [150 150]);

        % Extraer HOG y predecir
        queryFeatures(row, :) = extractHOGFeatures(qImg);
        personLabel  = predict(faceClassifier, queryFeatures(row, :));

        % Guardar etiquetas para métricas
        trueLabels{row} = thisTrue;
        predLabels{row} = char(personLabel);

        % Encontrar índice de la persona predicha en Train
        booleanIndex = strcmp(personLabel, personIndex);
        integerIndex = find(booleanIndex, 1, 'first');
        if isempty(integerIndex), integerIndex = 1; end % fallback defensivo

        % ----- Mostrar (modo pausa fija + drawnow) -----
        figure(1); clf;
        subplot(1,2,1); imshow(queryImage); title(sprintf('Test: %s', thisTrue), 'Interpreter','none');
        subplot(1,2,2); imshow(read(Train(integerIndex), 1)); title(sprintf('Pred: %s', char(personLabel)), 'Interpreter','none');
        drawnow;
        pause(0.8);   % <<< pausa fija (ajusta 0.5–1.0 si quieres)

        % Guardar par mostrado (opcional, útil para el TFG)
        frame = getframe(gcf);
        imwrite(frame.cdata, fullfile(outPairs, sprintf('pair_%03d.png', row)));

        % Log en consola: ruta de test y etiqueta predicha
        fprintf('%s\t=>\t%s\n', testSet(s).ImageLocation{k}, char(personLabel));

        row = row + 1;
    end
end

%% Métricas: Accuracy y matriz de confusión
% Accuracy
correct = sum(strcmp(trueLabels, predLabels));
accuracy = correct / numel(trueLabels);
fprintf('\nAccuracy global: %.2f %%  (%d/%d)\n', 100*accuracy, correct, numel(trueLabels));

% Matriz de confusión
[CM, classes] = confusionmat(trueLabels, predLabels, 'Order', personIndex);
disp('Matriz de confusión (filas = verdad, columnas = predicción):');
disp(array2table(CM, 'VariableNames', classes, 'RowNames', classes));

% Guardar resultados
T = table(trueLabels, predLabels, 'VariableNames', {'True','Pred'});
writetable(T, fullfile(outDir, 'predicciones.csv'));
fid = fopen(fullfile(outDir, 'accuracy.txt'),'w'); fprintf(fid, 'Accuracy: %.4f (%d/%d)\n', accuracy, correct, numel(trueLabels)); fclose(fid);
save(fullfile(outDir,'resultados.mat'), 'trueLabels','predLabels','accuracy','CM','classes');

disp('Evaluación completada. Resultados guardados en ./resultados_reconocimiento');
