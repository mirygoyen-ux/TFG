
function recognized_img = facerecog2(datapath, testImagePath)
% FACERECOG2  Reconocimiento por Eigenfaces (PCA) compatible con versiones antiguas de MATLAB.
%   recognized_img: ruta relativa (respecto a datapath) del match encontrado.

% Validaciones básicas
if ~(ischar(datapath) || isstring(datapath)), error('datapath debe ser texto'); end
if ~(ischar(testImagePath) || isstring(testImagePath)), error('testImagePath debe ser texto'); end
datapath = char(datapath);
testImagePath = char(testImagePath);

if ~isfolder(datapath)
    error('La carpeta de entrenamiento no existe: %s', datapath);
end
if ~isfile(testImagePath)
    error('La imagen de test no existe: %s', testImagePath);
end

% Cargar dataset de entrenamiento
imds = imageDatastore(datapath, 'IncludeSubfolders', true, ...
    'FileExtensions', {'.jpg','.jpeg','.png','.bmp','.pgm'}, ...
    'LabelSource', 'foldernames');

N = numel(imds.Files);  % Compatibilidad con versiones antiguas
if N < 2
    error('Se necesitan al menos 2 imágenes de entrenamiento en %s', datapath);
end

% Leer primera imagen para fijar tamaño
I0 = readimage(imds, 1);
if size(I0,3) == 3, I0 = rgb2gray(I0); end
targetSize = [size(I0,1), size(I0,2)];

% Construir matriz X (cada columna una imagen vectorizada)
X = zeros(prod(targetSize), N, 'double');
for k = 1:N
    Ik = readimage(imds, k);
    if size(Ik,3) == 3, Ik = rgb2gray(Ik); end
    if any(size(Ik,1:2) ~= targetSize)
        Ik = imresize(Ik, targetSize);
    end
    X(:,k) = double(Ik(:));
end

% Media y centrado
m = mean(X, 2);
A = X - m;

% PCA via SVD (económico)
[U, S, ~] = svd(A, 'econ');

% Selección de componentes (95% energía o cap de 100)
singVals = diag(S);
energy = cumsum(singVals.^2) / sum(singVals.^2);
numComp = find(energy >= 0.95, 1, 'first');
if isempty(numComp), numComp = min(100, size(U,2)); end
W = U(:, 1:numComp);

% Proyección
projTrain = W' * A;

% Proyección de la imagen test
Itest = imread(testImagePath);
if size(Itest,3) == 3, Itest = rgb2gray(Itest); end
if any(size(Itest,1:2) ~= targetSize)
    Itest = imresize(Itest, targetSize);
end
xTest = double(Itest(:));
aTest = W' * (xTest - m);

% Distancias y selección
d = vecnorm(projTrain - aTest, 2, 1);
[~, idx] = min(d);

matchFile = imds.Files{idx};

% Ruta relativa al datapath
rel = strrep(matchFile, [datapath filesep], '');
if startsWith(rel, filesep), rel = rel(2:end); end
recognized_img = rel;
end
