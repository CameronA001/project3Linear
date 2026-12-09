
%Loading the first 13 images into an array 
faceList = dir(fullfile("C:\Users\cams9\Downloads\Project 3\faces1_13", "*.pgm"));
numImages = numel(faceList);

%preallocate based on pixel count of first image
first = imread(fullfile(faceList(1).folder, faceList(1).name));
[h, w] = size(first, [1 2]);
X = zeros(h*w, numImages);

%create X
for k =1:numImages
    fullFileName = fullfile(faceList(k).folder, faceList(k).name);
    img = imread(fullFileName);
    X(:,k) = double(img(:));
end

%compute mean of training image vectors (average face)
mew = mean(X,2);

%Center X -> A
%Each column of A shows how one image differes from the average
A = X-mew;
[U, S, V] = svd(A, 'econ');

%plot singular values
s = diag(S);
semilogy(s(1:end-2), 'o-');
set(gcf, 'Color', 'w')
theme(gcf,"light")
xlabel('Index i'); ylabel('\sigma_i');
title('Singular values of A');

N = size(U,2);
errK = zeros(N,1);
for k = 1:N
    Xk = U(:,1:k) * S(1:k,1:k) * V(:,1:k)' + mew;
    
    errK(k) = norm(X-Xk, 'fro')^2 / norm(X, 'fro')^2;
end 

%find the exact k value for a given target
targets = [0.30 0.20 0.10 0.05];
for t = targets
    fprintf('%2.0f%% error: k = %d\n', 100*t, find(errK <= t, 1));
end


%recovering 90% of data in an image is equivalent to a 10% error (k=3)
[M,N] = size(X);
%original number of pixels in image, divided by (the mean face) +
%(eigenfaces vectors of M pixels each) + (feature values for each of the N
%images)
factor = (M*N) / (M+M*3+N*3);
fprintf('Factor: %d',factor);


dVals = [20 50 70 100];
errD  = zeros(size(dVals));
j = 1;                              % training image to display

figure;
subplot(1, 5, 1);
imshow(reshape(X(:,j), h, w), []); title('Original');

for i = 1:numel(dVals)
    d  = dVals(i);
    Ud = U(:, 1:d);
    C  = Ud' * A;
    Xd = Ud * C + mew;

    errD(i) = norm(X - Xd, 'fro')^2 / norm(X, 'fro')^2;

    subplot(1, 5, i+1);
    imshow(reshape(Xd(:,j), h, w), []);
    title(sprintf('d = %d', d));
end

disp(table(dVals', 100*errD', 'VariableNames', {'d', 'PercentError'}));


%----------------Step 5----------------%
secondFaceList = dir(fullfile("C:\Users\cams9\Downloads\Project 3\faces14-15", "*.pgm"));
numTest = numel(secondFaceList);
Xtest = zeros(h*w, numTest);


Ud = U(:, 1:50);
C = Ud' * A;
Xd = Ud * C + mew;

for k = 1:numTest
    img = imread(fullfile(secondFaceList(k).folder, secondFaceList(k).name));
    Xtest(:,k) = double(img(:));
end

%Center with the training mean
Atest = Xtest - mew;

U50 = U(:, 1:50);

%project each centered test image onto the 50 eigenfaces
Ctest = U50' * Atest;

%Reconstruct and add the training mean back
XtestHat = U50 * Ctest + mew;

%Approximation error over the whole test set
errTest = norm(Xtest - XtestHat, 'fro')^2 / norm(Xtest, 'fro')^2;
fprintf('Test set error (d = 50): %.2f%%\n', 100*errTest);
fprintf('Training error (d = 50): %.2f%%\n', 100*errK(50));

%Show one image from each test subject: original vs reconstruction
figure;
idx = [1 numTest];                    % first and last test image
for p = 1:2
    subplot(2, 2, 2*p-1); imshow(reshape(Xtest(:,idx(p)), h, w), []);    title('Original');
    subplot(2, 2, 2*p);   imshow(reshape(XtestHat(:,idx(p)), h, w), []); title('d = 50');
end

%----------------Step 6----------------%
%Load the rotated image
rot = imread("C:\Users\cams9\Downloads\Project 3\subject15rotated.jpeg");
if ~isequal(size(rot), [h w])
    rot = imresize(rot, [h w]);
end
xrot = double(rot(:));

%center, project, reconstruct
crot    = U50' * (xrot - mew);
xrotHat = U50 * crot + mew;

errRot = norm(xrot - xrotHat)^2 / norm(xrot)^2;
fprintf('Rotated image error (d = 50): %.2f%%\n', 100*errRot);

figure;
subplot(1, 2, 1); imshow(reshape(xrot, h, w), []);    title('Rotated original');
subplot(1, 2, 2); imshow(reshape(xrotHat, h, w), []); title('d = 50');
