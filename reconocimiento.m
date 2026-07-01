%% Face Recognition with MathWorks Faces 
% Copyright 2014-2015 The MathWorks, Inc.
clear all;
close all;
clc;


windows = true;

%%

if (windows)
    dbFolder = 'C:\Users\Mireya\Documents\TELEMÁTICA\4_CUARTO\TFG\SimpleFaceRecognition\Caras';
    testFolder = 'C:\Users\Mireya\Documents\TELEMÁTICA\4_CUARTO\TFG\SimpleFaceRecognition\Prueba';
    trainFolder = 'C:\Users\Mireya\Documents\TELEMÁTICA\4_CUARTO\TFG\SimpleFaceRecognition\Train';
else
    dbFolder = '../SimpleFaceRecognition/imageDB';
    testFolder = './test';
    trainFolder = './train';
end

% % %% Folders
% % r = randi([1,10], [1,40]);
% % for i=1:40
% %     p1 = strcat('C:\Users\Mireya\Documents\TELEMÁTICA\4_CUARTO\TFG\SimpleFaceRecognition\Caras\s', num2str(i)); %Ruta de las carpetas de caras sin el numero(s1,s2,s3,s3)%
% %     for j=1:10
% %         archivo = strcat(num2str(j),'.pgm');
% %         archivo2 = strcat('s',num2str(i),'_',num2str(j),'.pgm'); 
% %         if j == r(i)
% %             pdest = 'C:\Users\Mireya\Documents\TELEMÁTICA\4_CUARTO\TFG\SimpleFaceRecognition\Prueba'; %Ruta de la carpeta donde iran las 40 fotos seleccionadas aleatoriamente%
% %             fuente = fullfile(p1,archivo);
% %             destino = fullfile(pdest,archivo2);
% %             copyfile(fuente,destino);
% %         else
% %             pdest = 'C:\Users\Mireya\Documents\TELEMÁTICA\4_CUARTO\TFG\SimpleFaceRecognition\Train'; %Ruta de la carpeta donde van el resto de fotos (360 fotos)%
% %             fuente = fullfile(p1,archivo);
% %             destino = fullfile(pdest,archivo2);
% %             copyfile(fuente,destino);
% %         end
% %     end
% % end


%% Folders
if isfolder(trainFolder)
    rmdir(trainFolder,'s');
end
mkdir(trainFolder);
if isfolder(testFolder)
    rmdir(testFolder,'s');
end
mkdir(testFolder);

% r = randi([1,10], [1,40]);
for i=1:40
    r(i) = randi([1 10]);
    
    if windows
        dstFolder = [trainFolder '\s' num2str(i)];
        prbFolder = [testFolder '\s' num2str(i)];
    else
        dstFolder = [trainFolder '/s' num2str(i)];
        prbFolder = [testFolder '/s' num2str(i)];
    end
    
    mkdir(dstFolder);
    mkdir(prbFolder);
    
    p1 = strcat('C:\Users\Mireya\Documents\TELEMÁTICA\4_CUARTO\TFG\SimpleFaceRecognition\Caras\s', num2str(i)); %Ruta de las carpetas de caras sin el numero(s1,s2,s3,s3)%
    if windows
        p1 = [dbFolder '\s' num2str(i)]; %Ruta de las carpetas de caras sin el numero(s1,s2,s3,s3)%
    else
        p1 = [dbFolder '/s' num2str(i)]; %Ruta de las carpetas de caras sin el numero(s1,s2,s3,s3)%
    end
    
    for j=1:10
        archivo = strcat(num2str(j),'.pgm');
        archivo2 = strcat('s',num2str(i),'_',num2str(j),'.pgm'); 
        if j == r(i)
%             pdest = 'C:\Users\Mireya\Documents\TELEMÁTICA\4_CUARTO\TFG\SimpleFaceRecognition\Prueba'; %Ruta de la carpeta donde iran las 40 fotos seleccionadas aleatoriamente%
            pdest = prbFolder;
            fuente = fullfile(p1,archivo);
            destino = fullfile(pdest,archivo2);
            copyfile(fuente,destino);
        else
%             pdest = 'C:\Users\Mireya\Documents\TELEMÁTICA\4_CUARTO\TFG\SimpleFaceRecognition\Train'; %Ruta de la carpeta donde van el resto de fotos (360 fotos)%
            pdest = dstFolder;
            fuente = fullfile(p1,archivo);
            destino = fullfile(pdest,archivo2);
            copyfile(fuente,destino);
        end
    end
end



%% Read Mathworks Face Gallery
% % Prueba = imageSet('C:\Users\Mireya\Documents\TELEMÁTICA\4_CUARTO\TFG\SimpleFaceRecognition\Prueba','recursive');
% % Train = imageSet('C:\Users\Mireya\Documents\TELEMÁTICA\4_CUARTO\TFG\SimpleFaceRecognition\Train','recursive');
Prueba = imageSet(testFolder, 'recursive');
Train = imageSet(trainFolder, 'recursive');
PruebaNames = {Prueba.Description};
TrainNames = {Train.Description};
% displayFaceGallery(faceGallery,galleryNames);

%% Create HoG training features from face gallery
trainingFeatures = zeros(19,10404);
featureCount = 1;

for i=1:size(Train,2)
    for j = 1:Train(i).Count
%         sizeNormalizedImage = imresize(rgb2gray(read(faceGallery(i),j)),[150 150]);
        face = read(Train(i),j);
        if (size(face, 3) == 3)
            face = rgb2gray(face);
        end
        sizeNormalizedImage = imresize(face,[150 150]);
        trainingFeatures(featureCount,:) = extractHOGFeatures(sizeNormalizedImage);
        trainingLabel{featureCount} = Train(i).Description;    
        featureCount = featureCount + 1;
    end
    personIndex{i} = Train(i).Description;
end
trainingFeatures1 = zeros(40,10404);
featureCount1 = 1;

% for i=1:size(Prueba,2)
%     for j = 1:Prueba(i).Count
% %         sizeNormalizedImage = imresize(rgb2gray(read(faceGallery(i),j)),[150 150]);
%         face1 = read(Prueba(i),j);
%         if (size(face1, 3) == 3)
%             face1 = rgb2gray(face1);
%         end
%         sizeNormalizedImage1 = imresize(face1,[150 150]);
%         trainingFeatures1(featureCount1,:) = extractHOGFeatures(sizeNormalizedImage1);
%         trainingLabel1{featureCount1} = Prueba(i).Description;    
%         featureCount1 = featureCount1 + 1;
%     end
%     personIndex1{i} = Prueba(i).Description;
% end

%% Create Classifier 
faceClassifier = fitcecoc(trainingFeatures,trainingLabel);

%% Read test data
%testSet = imageSet('C:\Users\Mireya\Documents\TELEMÁTICA\4_CUARTO\TFG\SimpleFaceRecognition\Prueba','recursive');
testSet = imageSet(testFolder, 'recursive'); %% Ya lo habías cargado antes en Prueba

figure(1);
figureNum = 1;
queryFeatures = zeros(40,10404);
%%for person=1:40
    for  i= 1:testSet.Count
        queryImage = read(testSet,i);
        sizeNormalizedImagequery = imresize(queryImage,[150 150]);
        queryFeatures(i,:) = extractHOGFeatures(sizeNormalizedImagequery);
        %%queryFeatures = extractHOGFeatures(rgb2gray(queryImage));
        personLabel = predict(faceClassifier,queryFeatures(i,:));
        booleanIndex = strcmp(personLabel, personIndex);
        integerIndex = find(booleanIndex);
        subplot(2,2,figureNum);imshow(queryImage);title('Query Face');
        subplot(2,2,figureNum+1);imshow(read(Train(integerIndex),1));title('Matched Class');
        figureNum = mod(figureNum+2, 4);
        disp([char(testSet.ImageLocation(i)) '    ' char(personLabel)])
        %pause(0.5);        
    end
%     figure;
%     figureNum = 1;
    
% % end