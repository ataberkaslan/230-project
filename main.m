clc;close all;clear all;
rng(77316669) % fixing a random seed for selection
output_on = true; % controls the output of printf

heart_data = load("cleveland_heart_data.txt");
heart_data(:, 14) = heart_data(:, 14) > 0; % converts 1,2,3,4 -> 1 and 0 -> 0

N = size(heart_data, 1);
training_data_len = 200;
shuffled_idx = randperm(N);

training_data = heart_data(shuffled_idx(1:training_data_len), :);
test_data = heart_data(shuffled_idx(training_data_len+1:end), :);

% Helpers
counter = @(column,value)(sum(column == value,"all"));
printf = @(fmt,varargin) (output_on && fprintf(fmt + "\n",varargin{:}));
get_state = @(data) 16*data(:,1) + 4*(data(:,2)-1) + 2*data(:,3) + data(:,4) + 1; % generates a unique state (5-bit binary) for part 2.c

% PART 2 - A classifier based on a joint conditional PMF
reduced_training_data = training_data(:,[2,3,6,9,14]); % sex, cp, fbs, exang, disease

D_train = reduced_training_data(:, 5); % 5th column of reduced_training_data is target D

n0 = counter(D_train, 0);
n1 = counter(D_train, 1);

P_D0 = n0 / training_data_len;
P_D1 = n1 / training_data_len;

printf("\n--- Part 2.a: Class Prior Probablities ---");

printf("P(D=0) = %.3f (n0 = %3d)", P_D0, n0);
printf("P(D=1) = %.3f (n1 = %3d)", P_D1, n1);

% 2.c - Class conditional PMFs
train_states = get_state(reduced_training_data);
S = 32;
n_x0 = zeros(S, 1);
n_x1 = zeros(S, 1);

for x = 1:S
    n_x0(x) = sum(train_states == x & D_train == 0);
    n_x1(x) = sum(train_states == x & D_train == 1);
end
% Conditional PMFs P(X = x | D = d)
P_X_given_D0 = n_x0 / n0;
P_X_given_D1 = n_x1 / n1;

% Print the Conditional PMFs
printf("\n--- Part 2.c: Conditional PMFs ---");
printf("\n%-5s | %-3s %-2s %-3s %-5s | %-5s %-12s | %-5s %-12s", ...
    "State", "sex", "cp", "fbs", "exang", "n_x0", "P(X=x|D=0)", "n_x1", "P(X=x|D=1)");
printf("%s", repmat('-', 1, 68));

for x = 1:S
    sex_val   = floor((x - 1) / 16);
    cp_val    = floor(mod(x - 1, 16) / 4) + 1;
    fbs_val   = floor(mod(x - 1, 4) / 2);
    exang_val = mod(x - 1, 2);

    printf("%5d | %3d %2d %3d %5d | %5d %12.4f | %5d %12.4f", ...
        x, sex_val, cp_val, fbs_val, exang_val, ...
        n_x0(x), P_X_given_D0(x), n_x1(x), P_X_given_D1(x));
end

printf("%s", repmat('-', 1, 68));
printf("%-24s | %5d %12.4f | %5d %12.4f", ...
    "Total", sum(n_x0), sum(P_X_given_D0), sum(n_x1), sum(P_X_given_D1));

% 2.d - Laplace-smoothed conditional PMFs (alpha = 1)
alpha = 1;
P_X_given_D0_smooth = (n_x0 + alpha) / (n0 + alpha * S);
P_X_given_D1_smooth = (n_x1 + alpha) / (n1 + alpha * S);

printf("\n--- Part 2.d: Laplace-smoothed Conditional PMFs ---");
% Print smoothed PMFs table and verify normalization
printf("\n%-5s | %-3s %-2s %-3s %-5s | %-5s %-14s | %-5s %-14s", ...
    "State", "sex", "cp", "fbs", "exang", "n_x0", "P_hat(X=x|D=0)", "n_x1", "P_hat(X=x|D=1)");
printf("%s", repmat('-', 1, 72));
for x = 1:S
    sex_val   = floor((x - 1) / 16);
    cp_val    = floor(mod(x - 1, 16) / 4) + 1;
    fbs_val   = floor(mod(x - 1, 4) / 2);
    exang_val = mod(x - 1, 2);
    printf("%5d | %3d %2d %3d %5d | %5d %14.4f | %5d %14.4f", ...
        x, sex_val, cp_val, fbs_val, exang_val, ...
        n_x0(x), P_X_given_D0_smooth(x), n_x1(x), P_X_given_D1_smooth(x));
end
printf("%s", repmat('-', 1, 72));
printf("%-24s | %5d %14.4f | %5d %14.4f", ...
    "Total", sum(n_x0), sum(P_X_given_D0_smooth), sum(n_x1), sum(P_X_given_D1_smooth));

% 2.f - Evaluate classifier on test set
reduced_test_data = test_data(:, [2, 3, 6, 9, 14]); % sex, cp, fbs, exang, disease
D_test = reduced_test_data(:, 5);
test_states = get_state(reduced_test_data);
% Compute posterior scores P_hat(D = d) * P_hat(X = x | D = d) for each test patient
score_D0 = P_D0 * P_X_given_D0_smooth(test_states);
score_D1 = P_D1 * P_X_given_D1_smooth(test_states);
% Predict D = 1 if score_D1 >= score_D0, else 0
D_pred = double(score_D1 >= score_D0);
% Accuracy
num_test = length(D_test);
num_correct = sum(D_pred == D_test);
accuracy_2f = num_correct / num_test;
% 2x2 Confusion Matrix (Rows: True D=0,1 | Cols: Pred D=0,1)
conf_mat_2f = [
    sum(D_test == 0 & D_pred == 0), sum(D_test == 0 & D_pred == 1);
    sum(D_test == 1 & D_pred == 0), sum(D_test == 1 & D_pred == 1)
];
printf("\n--- Part 2.f: Joint Conditional PMF Classifier Results ---");
printf("Test Accuracy: %.4f (%d / %d) [%.2f%%]", accuracy_2f, num_correct, num_test, accuracy_2f * 100);
printf("\nConfusion Matrix (Rows: True D, Cols: Predicted D):");
printf("%12s | %10s %10s", "", "Pred D=0", "Pred D=1");
printf("%s", repmat('-', 1, 36));
printf("%12s | %10d %10d", "True D=0", conf_mat_2f(1,1), conf_mat_2f(1,2));
printf("%12s | %10d %10d", "True D=1", conf_mat_2f(2,1), conf_mat_2f(2,2));


% part 3.a 
names = ["sex","cp","fbs","exang"];
values = {[0 1], 1:4, [0 1], [0 1]};
alpha = 1;
P_NB = cell(4,1);   % row: feature value, column: D=0, D=1

printf("\n--- Part 3.a: Class-Conditional PMFs (Laplace, alpha=1) ---");
for j = 1:4
    v = values{j};
    K = numel(v);
    P_NB{j} = zeros(K,2);
    for d = 0:1
        n_d = sum(D_train == d);
        for k = 1:K
            c = sum(reduced_training_data(:,j) == v(k) & D_train == d);
            P_NB{j}(k,d+1) = (c + alpha) / (n_d + alpha*K);
        end
    end
    disp(sum(P_NB{j}));   % control: [1 1]
end
printf("\n--- Part 3.a: Class-Conditional PMFs (Laplace, alpha=1) ---");
printf("%-8s | %5s | %10s | %10s", "Feature", "Value", "P(v|D=0)", "P(v|D=1)");
printf("%s", repmat('-', 1, 42));
for j = 1:4
    v = values{j};
    for k = 1:numel(v)
        printf("%-8s | %5d | %10.4f | %10.4f", names(j), v(k), P_NB{j}(k,1), P_NB{j}(k,2));
    end
    printf("%-8s | %5s | %10.4f | %10.4f", "", "Total", sum(P_NB{j}(:,1)), sum(P_NB{j}(:,2)));
    printf("%s", repmat('-', 1, 42));
end


% part 3.b
score_NB = [P_D0 * ones(num_test,1), P_D1 * ones(num_test,1)];  

for j = 1:4
    [~, idx] = ismember(reduced_test_data(:,j), values{j});  
    score_NB = score_NB .* P_NB{j}(idx,:);                   
end

D_pred_NB = double(score_NB(:,2) >= score_NB(:,1));  

num_correct_NB = sum(D_pred_NB == D_test);
accuracy_NB = num_correct_NB / num_test;

conf_mat_NB = [
    sum(D_test == 0 & D_pred_NB == 0), sum(D_test == 0 & D_pred_NB == 1);
    sum(D_test == 1 & D_pred_NB == 0), sum(D_test == 1 & D_pred_NB == 1)
];

printf("\n--- Part 3.c: Naive Bayes Classifier Results ---");
printf("Test Accuracy: %.4f (%d / %d) [%.2f%%]", accuracy_NB, num_correct_NB, num_test, accuracy_NB*100);
printf("\nConfusion Matrix (Rows: True D, Cols: Predicted D):");
printf("%12s | %10s %10s", "", "Pred D=0", "Pred D=1");
printf("%s", repmat('-', 1, 36));
printf("%12s | %10d %10d", "True D=0", conf_mat_NB(1,1), conf_mat_NB(1,2));
printf("%12s | %10d %10d", "True D=1", conf_mat_NB(2,1), conf_mat_NB(2,2));
printf("\nDifferent predictions (Joint vs NB): %d", sum(D_pred ~= D_pred_NB));
% part 4.a discretization using training tertiles
num_cols = [1 4 5 8 10];            
cat_cols = [2 3 6 7 9 11 12 13];    
num_names = ["age","trestbps","chol","thalach","oldpeak"];

train_disc = training_data;         
test_disc  = test_data;
thresholds = zeros(numel(num_cols), 2);

printf("\n--- Part 4.a: Tertile Discretization ---");
printf("%-9s | %8s | %8s | %-14s", "Feature", "t1", "t2", "Train counts");

for i = 1:numel(num_cols)
    col = num_cols(i);

    t = quantile(training_data(:,col), [1/3 2/3]);
    thresholds(i,:) = t;

    train_disc(:,col) = 1 + (training_data(:,col) > t(1)) + (training_data(:,col) > t(2));
    test_disc(:,col)  = 1 + (test_data(:,col)     > t(1)) + (test_data(:,col)     > t(2));

    printf("%-9s | %8.3f | %8.3f | %3d %3d %3d", num_names(i), t(1), t(2), ...
        sum(train_disc(:,col)==1), sum(train_disc(:,col)==2), sum(train_disc(:,col)==3));
end

% part 4.b conditional PMFs for all 13 features (Laplace, alpha=1)
all_names = ["age","sex","cp","trestbps","chol","fbs","restecg", ...
             "thalach","exang","oldpeak","slope","ca","thal"];

all_values = {1:3, [0 1], 1:4, 1:3, 1:3, [0 1], [0 1 2], ...
              1:3, [0 1], 1:3, 1:3, 0:3, [3 6 7]};

alpha = 1;
P_all = cell(13,1);

printf("\n--- Part 4.b: Class-Conditional PMFs (13 features) ---");
printf("%-9s | %5s | %10s | %10s", "Feature", "Value", "P(v|D=0)", "P(v|D=1)");
printf("%s", repmat('-', 1, 43));

for j = 1:13
    v = all_values{j};
    K = numel(v);
    P_all{j} = zeros(K,2);

    for d = 0:1
        n_d = sum(D_train == d);
        for k = 1:K
            c = sum(train_disc(:,j) == v(k) & D_train == d);
            P_all{j}(k,d+1) = (c + alpha) / (n_d + alpha*K);
        end
    end

    for k = 1:K
        printf("%-9s | %5d | %10.4f | %10.4f", all_names(j), v(k), P_all{j}(k,1), P_all{j}(k,2));
    end
    printf("%-9s | %5s | %10.4f | %10.4f", "", "Total", sum(P_all{j}(:,1)), sum(P_all{j}(:,2)));
    printf("%s", repmat('-', 1, 43));
end

% part 4.c naive Bayes (13 features) on the test set
score_NB13 = [P_D0 * ones(num_test,1), P_D1 * ones(num_test,1)];

for j = 1:13
    [found, idx] = ismember(test_disc(:,j), all_values{j});
    assert(all(found), "Unknown category in feature %d", j);
    score_NB13 = score_NB13 .* P_all{j}(idx,:);
end

D_pred_NB13 = double(score_NB13(:,2) >= score_NB13(:,1));

num_correct_NB13 = sum(D_pred_NB13 == D_test);
accuracy_NB13 = num_correct_NB13 / num_test;

conf_mat_NB13 = [
    sum(D_test == 0 & D_pred_NB13 == 0), sum(D_test == 0 & D_pred_NB13 == 1);
    sum(D_test == 1 & D_pred_NB13 == 0), sum(D_test == 1 & D_pred_NB13 == 1)
];

printf("\n--- Part 4.c: Naive Bayes (13 features) Results ---");
printf("Test Accuracy: %.4f (%d / %d) [%.2f%%]", accuracy_NB13, num_correct_NB13, num_test, accuracy_NB13*100);
printf("\nConfusion Matrix (Rows: True D, Cols: Predicted D):");
printf("%12s | %10s %10s", "", "Pred D=0", "Pred D=1");
printf("%s", repmat('-', 1, 36));
printf("%12s | %10d %10d", "True D=0", conf_mat_NB13(1,1), conf_mat_NB13(1,2));
printf("%12s | %10d %10d", "True D=1", conf_mat_NB13(2,1), conf_mat_NB13(2,2));

printf("\n--- Comparison ---");
printf("Joint PMF (4 features): %.2f%%", accuracy_2f*100);
printf("Naive Bayes (4 features): %.2f%%", accuracy_NB*100);
printf("Naive Bayes (13 features): %.2f%%", accuracy_NB13*100);


% part 5.a one-hot expansion
X_train = [];
X_test  = [];
col_names = strings(1,0);

for j = 1:13
    if ismember(j, cat_cols)
        v = all_values{j};
        X_train = [X_train, double(training_data(:,j) == v)];
        X_test  = [X_test,  double(test_data(:,j) == v)];
        col_names = [col_names, all_names(j) + "_" + string(v)];
    else
        X_train = [X_train, training_data(:,j)];
        X_test  = [X_test,  test_data(:,j)];
        col_names = [col_names, all_names(j)];
    end
end

printf("\n--- Part 5.a: One-Hot Expansion ---");
printf("Training matrix: %d x %d", size(X_train,1), size(X_train,2));
printf("Test matrix:     %d x %d", size(X_test,1), size(X_test,2));
for k = 1:numel(col_names)
    printf("X%-2d : %s", k, col_names(k));
end
% PART 5.b - Correlation ranking (training data only)
D_train = training_data(:,14);
n_feat = size(X_train,2);

rho = zeros(1,n_feat);
for k = 1:n_feat
    R = corrcoef(X_train(:,k), D_train);
    rho(k) = R(1,2);
end


owner = [];
for j = 1:13
    if ismember(j, cat_cols)
        owner = [owner, j*ones(1,numel(all_values{j}))];
    else
        owner = [owner, j];
    end
end

[~, order] = sort(abs(rho), 'descend');

printf("\n--- Part 5.b: Feature Ranking by |rho| ---");
printf("%4s | %4s | %-10s | %8s", "Rank", "Col", "Name", "rho");
for r = 1:n_feat
    k = order(r);
    printf("%4d | X%-3d | %-10s | %+8.4f", r, k, col_names(k), rho(k));
end

K_list = [4 6 8 10 13];
distinct = true;
selected = cell(numel(K_list),1);

for i = 1:numel(K_list)
    K = K_list(i);
    sel = []; used = [];
    for k = order
        if ~distinct || ~ismember(owner(k), used)
            sel(end+1) = k;
            used(end+1) = owner(k);
            if numel(sel) == K, break; end
        end
    end
    selected{i} = sel;
    printf("K = %2d: %s", K, strjoin(col_names(sel), ", "));
end
