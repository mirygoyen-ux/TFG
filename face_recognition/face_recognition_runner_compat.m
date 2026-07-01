
% FACE_RECOGNITION_RUNNER (retrocompatible)
% Ejecuta reconocimiento usando facerecog2 (Eigenfaces con imageDatastore)
% Compatible con versiones antiguas de MATLAB (sin im2gray).

clear; clc; close all;

% --- Configura rutas aquí (o usa uigetdir comentado)
% datapath = uigetdir(pwd, 'Selecciona carpeta de TRAIN (subcarpetas por persona)');
% testpath = uigetdir(pwd,  'Selecciona carpeta de TEST');

datapath = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\Train';
testpath = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\Prueba';

% Validación de carpetas (retrocompatible)
if ~(exist(datapath,'dir')==7) || ~(exist(testpath,'dir')==7)
    error('Debes seleccionar carpetas válidas.');
end

% Cargar datastores
trainSet = imageDatastore(datapath,'IncludeSubfolders',true);
testSet  = imageDatastore(testpath,'IncludeSubfolders',true);

fprintf('Train: %d imágenes | Test: %d imágenes\n', numel(trainSet.Files), numel(testSet.Files));

% Elegir índice de test
N = numel(testSet.Files);
defaultIdx = max(1, min(1, N));
answer = inputdlg({'Índice de test (1..N):'}, 'Face Recognition', 1, {num2str(defaultIdx)});
if isempty(answer), error('Cancelado.'); end
testIdx = str2double(answer{1});
if isnan(testIdx) || testIdx<1 || testIdx>N
    error('Índice fuera de rango (1..%d).', N);
end

% Ruta imagen test
testImagePath = testSet.Files{testIdx};

% Reconocer
recog_rel = facerecog2(datapath, testImagePath);

% Leer imágenes (retrocompatible a gris)
test_img  = imread(testImagePath);
if ndims(test_img)==3 && size(test_img,3)==3
    test_img = rgb2gray(test_img);
end

match_img = imread(fullfile(datapath, recog_rel));
if ndims(match_img)==3 && size(match_img,3)==3
    match_img = rgb2gray(match_img);
end

% Mostrar
figure;
subplot(1,2,1); imshow(test_img); title(sprintf('Test (%d)', testIdx));
subplot(1,2,2); imshow(match_img); title(sprintf('Reconocida: %s', recog_rel), 'Interpreter','none');
