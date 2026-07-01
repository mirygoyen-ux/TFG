baseFolder = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\Caras';
outFile = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\resultados_comparativa\muestra_dataset.png';

personas = {'s1','s5','s10'};
cols = 4; rows = 3;
grid = uint8(240 * ones(112*rows + 30*(rows+1), 92*cols + 10*(cols+1)));

for ri = 1:3
    pdir = fullfile(baseFolder, personas{ri});
    files = dir(fullfile(pdir, '*.pgm'));
    for ci = 1:4
        img = imread(fullfile(pdir, files(ci).name));
        img = imresize(img, [112 92]);
        x1 = 10 + (ci-1)*(92+10) + 1;
        y1 = 30 + (ri-1)*(112+30) + 1;
        grid(y1:y1+111, x1:x1+91) = img;
    end
end

imwrite(grid, outFile);
disp('Muestra dataset guardada.');