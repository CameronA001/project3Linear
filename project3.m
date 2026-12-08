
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
semilogy(s(1:end-2), 'o-');
set(gcf, 'Color', 'w')
theme(gcf,"light")
xlabel('Index i'); ylabel('\sigma_i');
title('Singular values of A');

N = size(U,2);
errK = zeros(N,1);
for k = 1:N
    %Uk is built of the first k columns of U
    Uk = U(:,1:k);
    
    %For each image, dot product of its centered vector (from A) with each of the k
    %eigenfaces in U (how much of a given eigenface is present in image j)
    C = Uk' * A;
    
    %rebuild each centered image as a weighted sum of eignefaces, using feature
    %valeus as weights
    Ak = Uk * C;
    
    %Add the average back to every column, uncentering -> calc error using
    %provided formula
    Xk = Ak + mew;
    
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