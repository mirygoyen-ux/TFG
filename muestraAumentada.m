baseFolder = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\Caras';
outFile = 'C:\Users\Mireya\OneDrive\TFG\SimpleFaceRecognition\resultados_comparativa\muestra_aumentada.png';

persona = 's1';
pdir = fullfile(baseFolder, persona);
files = dir(fullfile(pdir, '*.pgm'));
files = struct2cell(files);
names = files(1,:);

% Separar originales (1-10) y aumentadas (11-15)
originales = {};
aumentadas = {};
for i = 1:numel(names)
    n = names{i};
    num = str2double(strrep(n, '.pgm', ''));
    if num <= 10
        originales{end+1} = n;
    else
        aumentadas{end+1} = n;
    end
end
originales = sort(originales);
aumentadas = sort(aumentadas);

% Coger 4 originales y 5 aumentadas
sel_orig = originales(1:4);
sel_aug = aumentadas(1:5);

cols = 5; rows = 2;
W = cols*92 + (cols+1)*8;
H = rows*112 + (rows+1)*25 + 20;
grid = uint8(220 * ones(H, W));

all_files = [sel_orig, sel_aug];
titulos = {'orig','orig','orig','orig','oscura','clara','ruido','rot+','rot-'};

for i = 1:numel(all_files)
    row = floor((i-1)/cols) + 1;
    col = mod(i-1, cols) + 1;
    x1 = 8 + (col-1)*(92+8) + 1;
    y1 = 25 + (row-1)*(112+25) + 1;
    img = imread(fullfile(pdir, all_files{i}));
    img = imresize(img, [112 92]);
    grid(y1:y1+111, x1:x1+91) = img;
end

imwrite(grid, outFile);
disp('Muestra aumentada guardada.');