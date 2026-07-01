%%% face recognition by Kalyan Sourav Dash %%%
clear all
close all
clc

windows = true;

%%

if (windows)
    dbFolder = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\Caras';
    testFolder = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\Prueba';
    trainFolder = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\Train';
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
    
%     if windows
%         dstFolder = [trainFolder '\s' num2str(i)];
%         prbFolder = [testFolder '\s' num2str(i)];
%     else
%         dstFolder = [trainFolder '/s' num2str(i)];
%         prbFolder = [testFolder '/s' num2str(i)];
%     end
%     
%     mkdir(dstFolder);
%     mkdir(prbFolder);
    
    p1 = strcat('C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\Caras\s', num2str(i)); %Ruta de las carpetas de caras sin el numero(s1,s2,s3,s3)%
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
            pdest = testFolder;
            fuente = fullfile(p1,archivo);
            destino = fullfile(pdest,archivo2);
            copyfile(fuente,destino);
        else
%             pdest = 'C:\Users\Mireya\Documents\TELEMÁTICA\4_CUARTO\TFG\SimpleFaceRecognition\Train'; %Ruta de la carpeta donde van el resto de fotos (360 fotos)%
            pdest = trainFolder;
            fuente = fullfile(p1,archivo);
            destino = fullfile(pdest,archivo2);
            copyfile(fuente,destino);
        end
    end
end
%%
%%%%%%%  provide the data path where the training images are present  %%%%%%%
%%% if your matlab environment doesn't support 'uigetdir' function
%%% change those lines in code for datapath and testpath as :
% datapath = 'give here the path of your training images';
% testpath = 'similarly give the path for test images';
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
datapath = uigetdir('C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\Train');
testpath = uigetdir('C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\Prueba');
data = imageSet(datapath);
test = imageSet(testpath);
prompt = {'Enter test image name (a number between 1 to 10):'};
dlg_title = 'Input of PCA-Based Face Recognition System';
num_lines= 1;
def = {' '};
TestImage = inputdlg(prompt,dlg_title,num_lines,def);
TestImage = cell2mat(TestImage);
TestImage = str2num(TestImage);
% TestImage = strcat(testpath,'\',char(TestImage),'.pgm');
TestImage = char(test(TestImage).ImageLocation);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%  calling the functions  %%%%%%%%%%%%%%%%%%%%%%%%

recog_img = facerecog(datapath,TestImage);
selected_img = strcat(datapath,'\',recog_img);
select_img = imread(selected_img);
imshow(select_img);
title('Recognized Image');
test_img = imread(TestImage);
figure,imshow(test_img);
title('Test Image');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
result = strcat('the recognized image is : ',recog_img);
disp(result);