load('C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\resultados_comparativa\confusions.mat');
outDir = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\resultados_comparativa';

modelos = {CM_HOG, CM_PCA_cos, CM_LDA, CM_LBP, CM_PCA_euc, CM_kNN};
nombres = {'HOG+ECOC','PCA+1NN (cos)','PCA+LDA','LBP+ECOC','PCA+1NN (euc)','PCA+kNN-3'};

f = figure('Position', [100 100 1400 900]);
for i = 1:6
    subplot(2,3,i);
    imagesc(modelos{i});
    colorbar;
    title(nombres{i}, 'FontSize', 10);
    xlabel('Predicción'); 
    ylabel('Verdad');
end
sgtitle('Matrices de confusión — todos los modelos', 'FontSize', 12);
drawnow; pause(1);
print(f, fullfile(outDir, 'confusions_todas.png'), '-dpng', '-r150');
disp('Imagen conjunta guardada.');