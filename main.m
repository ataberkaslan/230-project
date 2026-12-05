clc; close all; clear all;

output_on = true; % controls console output of printf
printf = @(fmt, varargin) (output_on && fprintf(fmt + "\n", varargin{:}));

% Load dataset (relative filename only, per submission guidelines)
heart_data = load("cleveland_heart_data.txt");
heart_data(:, 14) = heart_data(:, 14) > 0; % converts 1,2,3,4 -> 1 and 0 -> 0

training_data_len = 200; % 200 train / 97 test (~67.3% / 32.7%)
K_list = [4 6 8 10 13];
distinct = true;

% =========================================================================
% PARTITION 1 (Primary Split - Seed 77316669): Full Detailed Output
% =========================================================================
seed1 = 77316669;
printf("========================================================================");
printf("  PARTITION 1 (Primary Split, rng(%d), %d train / %d test)", ...
    seed1, training_data_len, size(heart_data, 1) - training_data_len);
printf("========================================================================");
res1 = run_all_phases(heart_data, seed1, training_data_len, K_list, distinct, output_on, true);

% =========================================================================
% PARTITION 2 (Alternative Split): Parts 2.g, 3.d, 4.d, 5.d
% =========================================================================
seed2 = 33331111;
printf("\n========================================================================");
printf("  PARTITION 2 (Alternative Split, rng(%d), %d train / %d test)", ...
    seed2, training_data_len, size(heart_data, 1) - training_data_len);
printf("========================================================================");
res2 = run_all_phases(heart_data, seed2, training_data_len, K_list, distinct, output_on, false);

% =========================================================================
% SIDE-BY-SIDE COMPARISON: PARTITION 1 vs PARTITION 2 (2.g, 3.d, 4.d, 5.d)
% =========================================================================
printf("\n========================================================================");
printf("  SUMMARY COMPARISON: PARTITION 1 (rng %d) vs PARTITION 2 (rng %d)", seed1, seed2);
printf("========================================================================");
printf("%-34s | %11s | %11s | %9s", "Classifier / Setting", ...
    sprintf("Seed %d", seed1), sprintf("Seed %d", seed2), "Diff");
printf("%s", repmat('-', 1, 74));

comp_names = [
    "Part 2 (Joint PMF, 4 feat.)"
    "Part 3 (Naive Bayes, 4 feat.)"
    "Part 4 (Naive Bayes, 13 feat.)"
];
comp_acc1 = [res1.acc_2f; res1.acc_NB; res1.acc_NB13];
comp_acc2 = [res2.acc_2f; res2.acc_NB; res2.acc_NB13];

for r = 1:numel(comp_names)
    printf("%-34s | %10.2f%% | %10.2f%% | %+8.2f%%", ...
        comp_names(r), comp_acc1(r)*100, comp_acc2(r)*100, (comp_acc2(r)-comp_acc1(r))*100);
end
printf("%s", repmat('-', 1, 74));
for i = 1:numel(K_list)
    printf("%-34s | %10.2f%% | %10.2f%% | %+8.2f%%", ...
        sprintf("Part 5 (LogReg, K = %2d)", K_list(i)), ...
        res1.lr_acc(i)*100, res2.lr_acc(i)*100, (res2.lr_acc(i)-res1.lr_acc(i))*100);
end
printf("%s", repmat('-', 1, 74));
printf("Best K: Partition 1 -> K = %d (%.2f%%) | Partition 2 -> K = %d (%.2f%%)", ...
    res1.best_K, res1.best_lr_acc*100, res2.best_K, res2.best_lr_acc*100);

%% ========================================================================
%  LOCAL FUNCTION: Run Phases 2, 3, 4, and 5 for a given random seed
%  ========================================================================
function res = run_all_phases(heart_data, seed, training_data_len, K_list, distinct, output_on, show_full_tables)
    rng(seed);

    % Helpers
    counter   = @(column, value) sum(column == value, "all");
    printf    = @(fmt, varargin) (output_on && fprintf(fmt + "\n", varargin{:}));
    get_state = @(data) 16*data(:,1) + 4*(data(:,2)-1) + 2*data(:,3) + data(:,4) + 1;

    N = size(heart_data, 1);
    shuffled_idx = randperm(N);
    training_data = heart_data(shuffled_idx(1:training_data_len), :);
    test_data     = heart_data(shuffled_idx(training_data_len+1:end), :);

    % ---------------------------------------------------------------------
    % PART 2 - A classifier based on a joint conditional PMF
    % ---------------------------------------------------------------------
    reduced_training_data = training_data(:, [2, 3, 6, 9, 14]); % sex, cp, fbs, exang, disease
    D_train = reduced_training_data(:, 5);

    n0 = counter(D_train, 0);
    n1 = counter(D_train, 1);
    P_D0 = n0 / training_data_len;
    P_D1 = n1 / training_data_len;

    printf("\n--- Part 2.b: Class Prior Probabilities ---");
    printf("P(D=0) = %.3f (n0 = %3d)", P_D0, n0);
    printf("P(D=1) = %.3f (n1 = %3d)", P_D1, n1);

    % 2.c - Unsmoothed conditional PMFs
    train_states = get_state(reduced_training_data);
    S = 32;
    n_x0 = zeros(S, 1);
    n_x1 = zeros(S, 1);
    for x = 1:S
        n_x0(x) = sum(train_states == x & D_train == 0);
        n_x1(x) = sum(train_states == x & D_train == 1);
    end
    P_X_given_D0 = n_x0 / n0;
    P_X_given_D1 = n_x1 / n1;

    if show_full_tables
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
    end

    % 2.d - Laplace-smoothed conditional PMFs (alpha = 1)
    alpha = 1;
    P_X_given_D0_smooth = (n_x0 + alpha) / (n0 + alpha * S);
    P_X_given_D1_smooth = (n_x1 + alpha) / (n1 + alpha * S);

    if show_full_tables
        printf("\n--- Part 2.d: Laplace-smoothed Conditional PMFs ---");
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
    end

    % 2.f / 2.g - Evaluate Joint PMF classifier on test set
    reduced_test_data = test_data(:, [2, 3, 6, 9, 14]);
    D_test = reduced_test_data(:, 5);
    test_states = get_state(reduced_test_data);
    score_D0 = P_D0 * P_X_given_D0_smooth(test_states);
    score_D1 = P_D1 * P_X_given_D1_smooth(test_states);
    D_pred = double(score_D1 >= score_D0);

    num_test = length(D_test);
    num_correct = sum(D_pred == D_test);
    accuracy_2f = num_correct / num_test;
    conf_mat_2f = compute_cm(D_test, D_pred);

    printf("\n--- Part 2.f: Joint Conditional PMF Classifier Results ---");
    printf("Test Accuracy: %.4f (%d / %d) [%.2f%%]", accuracy_2f, num_correct, num_test, accuracy_2f * 100);
    print_cm(conf_mat_2f, printf);

    % ---------------------------------------------------------------------
    % PART 3 - Naive Bayes classifier using the same four features
    % ---------------------------------------------------------------------
    names = ["sex", "cp", "fbs", "exang"];
    values = {[0 1], 1:4, [0 1], [0 1]};
    n_class = [n0, n1];
    P_NB = cell(4, 1);

    for j = 1:4
        v = values{j};
        K = numel(v);
        P_NB{j} = zeros(K, 2);
        for d = 0:1
            for k = 1:K
                c = sum(reduced_training_data(:, j) == v(k) & D_train == d);
                P_NB{j}(k, d+1) = (c + alpha) / (n_class(d+1) + alpha * K);
            end
        end
        assert(all(abs(sum(P_NB{j}) - 1) < 1e-12), "PMF normalization failed for feature %d", j);
    end

    if show_full_tables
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
    end

    % 3.b & 3.c / 3.d - Evaluate Naive Bayes (4 features) in log-space
    log_score_NB = repmat([log(P_D0), log(P_D1)], num_test, 1);
    for j = 1:4
        [found, idx] = ismember(reduced_test_data(:, j), values{j});
        assert(all(found), "Unknown category in feature %d", j);
        log_score_NB = log_score_NB + log(P_NB{j}(idx, :));
    end

    D_pred_NB = double(log_score_NB(:, 2) >= log_score_NB(:, 1));
    num_correct_NB = sum(D_pred_NB == D_test);
    accuracy_NB = num_correct_NB / num_test;
    conf_mat_NB = compute_cm(D_test, D_pred_NB);

    printf("\n--- Part 3.c: Naive Bayes (4 Features) Results ---");
    printf("Test Accuracy: %.4f (%d / %d) [%.2f%%]", accuracy_NB, num_correct_NB, num_test, accuracy_NB * 100);
    print_cm(conf_mat_NB, printf);
    printf("Different predictions (Joint vs NB): %d", sum(D_pred ~= D_pred_NB));

    % ---------------------------------------------------------------------
    % PART 4 - Naive Bayes classifier using all 13 input features
    % ---------------------------------------------------------------------
    num_cols = [1 4 5 8 10];
    cat_cols = [2 3 6 7 9 11 12 13];
    num_names = ["age", "trestbps", "chol", "thalach", "oldpeak"];

    train_disc = training_data;
    test_disc  = test_data;
    thresholds = zeros(numel(num_cols), 2);

    printf("\n--- Part 4.a: Tertile Discretization ---");
    printf("%-9s | %8s | %8s | %-14s", "Feature", "t1", "t2", "Train counts");
    for i = 1:numel(num_cols)
        col = num_cols(i);
        t = quantile(training_data(:, col), [1/3 2/3]);
        thresholds(i, :) = t;

        train_disc(:, col) = 1 + (training_data(:, col) > t(1)) + (training_data(:, col) > t(2));
        test_disc(:, col)  = 1 + (test_data(:, col)     > t(1)) + (test_data(:, col)     > t(2));

        printf("%-9s | %8.3f | %8.3f | %3d %3d %3d", num_names(i), t(1), t(2), ...
            sum(train_disc(:, col) == 1), sum(train_disc(:, col) == 2), sum(train_disc(:, col) == 3));
    end

    all_names = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", ...
                 "thalach", "exang", "oldpeak", "slope", "ca", "thal"];
    all_values = {1:3, [0 1], 1:4, 1:3, 1:3, [0 1], [0 1 2], ...
                  1:3, [0 1], 1:3, 1:3, 0:3, [3 6 7]};

    P_all = cell(13, 1);
    if show_full_tables
        printf("\n--- Part 4.b: Class-Conditional PMFs (13 features) ---");
        printf("%-9s | %5s | %10s | %10s", "Feature", "Value", "P(v|D=0)", "P(v|D=1)");
        printf("%s", repmat('-', 1, 43));
    end

    for j = 1:13
        v = all_values{j};
        K = numel(v);
        P_all{j} = zeros(K, 2);
        for d = 0:1
            for k = 1:K
                c = sum(train_disc(:, j) == v(k) & D_train == d);
                P_all{j}(k, d+1) = (c + alpha) / (n_class(d+1) + alpha * K);
            end
        end
        assert(all(abs(sum(P_all{j}) - 1) < 1e-12), "PMF normalization failed for feature %d", j);

        if show_full_tables
            for k = 1:K
                printf("%-9s | %5d | %10.4f | %10.4f", all_names(j), v(k), P_all{j}(k,1), P_all{j}(k,2));
            end
            printf("%-9s | %5s | %10.4f | %10.4f", "", "Total", sum(P_all{j}(:,1)), sum(P_all{j}(:,2)));
            printf("%s", repmat('-', 1, 43));
        end
    end

    % 4.c / 4.d - Evaluate Naive Bayes (13 features) in log-space
    log_score_NB13 = repmat([log(P_D0), log(P_D1)], num_test, 1);
    for j = 1:13
        [found, idx] = ismember(test_disc(:, j), all_values{j});
        assert(all(found), "Unknown category in feature %d", j);
        log_score_NB13 = log_score_NB13 + log(P_all{j}(idx, :));
    end

    D_pred_NB13 = double(log_score_NB13(:, 2) >= log_score_NB13(:, 1));
    num_correct_NB13 = sum(D_pred_NB13 == D_test);
    accuracy_NB13 = num_correct_NB13 / num_test;
    conf_mat_NB13 = compute_cm(D_test, D_pred_NB13);

    printf("\n--- Part 4.c: Naive Bayes (13 Features) Results ---");
    printf("Test Accuracy: %.4f (%d / %d) [%.2f%%]", accuracy_NB13, num_correct_NB13, num_test, accuracy_NB13 * 100);
    print_cm(conf_mat_NB13, printf);

    % ---------------------------------------------------------------------
    % PART 5 - Feature selection and logistic regression
    % ---------------------------------------------------------------------
    X_train = [];
    X_test  = [];
    col_names = strings(1, 0);
    owner = [];

    for j = 1:13
        if ismember(j, cat_cols)
            v = all_values{j};
            X_train = [X_train, double(training_data(:, j) == v)]; %#ok<AGROW>
            X_test  = [X_test,  double(test_data(:, j) == v)]; %#ok<AGROW>
            col_names = [col_names, all_names(j) + "_" + string(v)]; %#ok<AGROW>
            owner = [owner, j * ones(1, numel(v))]; %#ok<AGROW>
        else
            X_train = [X_train, training_data(:, j)]; %#ok<AGROW>
            X_test  = [X_test,  test_data(:, j)]; %#ok<AGROW>
            col_names = [col_names, all_names(j)]; %#ok<AGROW>
            owner = [owner, j]; %#ok<AGROW>
        end
    end

    if show_full_tables
        printf("\n--- Part 5.a: One-Hot Expansion ---");
        printf("Training matrix: %d x %d", size(X_train, 1), size(X_train, 2));
        printf("Test matrix:     %d x %d", size(X_test, 1), size(X_test, 2));
        for k = 1:numel(col_names)
            printf("X%-2d : %s", k, col_names(k));
        end
    end

    % 5.b - Correlation ranking (training data only)
    n_feat = size(X_train, 2);
    rho = zeros(1, n_feat);
    for k = 1:n_feat
        if std(X_train(:, k)) == 0
            rho(k) = 0; % constant column in training split has zero informativeness
        else
            R = corrcoef(X_train(:, k), D_train);
            rho(k) = R(1, 2);
        end
    end

    % Deterministic sort: descending by |rho| (rounded to 1e-12), breaking ties by positive rho
    [~, order_col] = sortrows([round(abs(rho(:)), 12), rho(:)], [-1, -2]);
    order = order_col.';

    if show_full_tables
        printf("\n--- Part 5.b: Feature Ranking by |rho| ---");
        printf("%4s | %4s | %-10s | %8s", "Rank", "Col", "Name", "rho");
        for r = 1:n_feat
            k = order(r);
            printf("%4d | X%-3d | %-10s | %+8.4f", r, k, col_names(k), rho(k));
        end
    end

    num_K = numel(K_list);
    selected = cell(num_K, 1);
    printf("\n--- Part 5.b: Selected Features (distinct = %d) ---", distinct);
    for i = 1:num_K
        K = K_list(i);
        sel = []; used = [];
        for k = order
            if ~distinct || ~ismember(owner(k), used)
                sel(end+1) = k; %#ok<AGROW>
                used(end+1) = owner(k); %#ok<AGROW>
                if numel(sel) == K, break; end
            end
        end
        selected{i} = sel;
        printf("K = %2d: %s", K, strjoin(col_names(sel), ", "));
    end

    % 5.c & 5.d - Fit logistic regression with glmfit/glmval for each K
    lr_coeffs = cell(num_K, 1);
    lr_loglik = zeros(num_K, 1);
    lr_acc    = zeros(num_K, 1);
    lr_cm     = cell(num_K, 1);

    printf("\n--- Part 5.c & 5.d: Logistic Regression Results ---");
    for i = 1:num_K
        K = K_list(i);
        sel = selected{i};
        Z_tr = X_train(:, sel);
        Z_te = X_test(:, sel);

        beta = glmfit(Z_tr, D_train, 'binomial', 'link', 'logit');
        lr_coeffs{i} = beta;

        p_tr = glmval(beta, Z_tr, 'logit');
        p_tr_clip = min(max(p_tr, 1e-15), 1 - 1e-15);
        lr_loglik(i) = sum(D_train .* log(p_tr_clip) + (1 - D_train) .* log(1 - p_tr_clip));

        p_te = glmval(beta, Z_te, 'logit');
        D_pred_lr = double(p_te >= 0.5);
        num_correct_lr = sum(D_pred_lr == D_test);
        lr_acc(i) = num_correct_lr / num_test;
        cm = compute_cm(D_test, D_pred_lr);
        lr_cm{i} = cm;

        if show_full_tables
            printf("\nLogistic Regression (K = %d):", K);
            printf("  Train Log-Likelihood: %.4f", lr_loglik(i));
            printf("  Test Accuracy:        %.4f (%d / %d) [%.2f%%]", lr_acc(i), num_correct_lr, num_test, lr_acc(i)*100);
            printf("  Fitted Parameters:");
            printf("    %-12s : %+10.4f", "Intercept b", beta(1));
            for m = 1:K
                printf("    %-12s : %+10.4f", col_names(sel(m)), beta(m+1));
            end
            print_cm(cm, printf);
        end
    end

    [best_lr_acc, best_idx] = max(lr_acc);
    best_K = K_list(best_idx);

    printf("\n--- Part 5.d Summary: Accuracy Across K ---");
    printf("%4s | %12s | %12s | %5s %5s %5s %5s", "K", "Log-Lik", "Test Acc", "TN", "FP", "FN", "TP");
    printf("%s", repmat('-', 1, 58));
    for i = 1:num_K
        cm = lr_cm{i};
        printf("%4d | %12.4f | %11.2f%% | %5d %5d %5d %5d", ...
            K_list(i), lr_loglik(i), lr_acc(i)*100, cm(1,1), cm(1,2), cm(2,1), cm(2,2));
    end
    printf("Best K: K = %d (Test Accuracy = %.2f%%)", best_K, best_lr_acc*100);

    % Pack results struct
    res = struct( ...
        'seed', seed, 'n0', n0, 'n1', n1, 'P_D0', P_D0, 'P_D1', P_D1, ...
        'acc_2f', accuracy_2f, 'cm_2f', conf_mat_2f, ...
        'acc_NB', accuracy_NB, 'cm_NB', conf_mat_NB, 'diff_2_3', sum(D_pred ~= D_pred_NB), ...
        'thresholds', thresholds, 'acc_NB13', accuracy_NB13, 'cm_NB13', conf_mat_NB13, ...
        'rho', rho, 'order', order, 'col_names', col_names, 'selected', {selected}, ...
        'lr_coeffs', {lr_coeffs}, 'lr_loglik', lr_loglik, 'lr_acc', lr_acc, 'lr_cm', {lr_cm}, ...
        'best_K', best_K, 'best_lr_acc', best_lr_acc);
end

function cm = compute_cm(y_true, y_pred)
    cm = [
        sum(y_true == 0 & y_pred == 0), sum(y_true == 0 & y_pred == 1);
        sum(y_true == 1 & y_pred == 0), sum(y_true == 1 & y_pred == 1)
    ];
end

function print_cm(cm, printf)
    printf("Confusion Matrix (Rows: True D, Cols: Predicted D):");
    printf("%12s | %10s %10s", "", "Pred D=0", "Pred D=1");
    printf("%s", repmat('-', 1, 36));
    printf("%12s | %10d %10d", "True D=0", cm(1,1), cm(1,2));
    printf("%12s | %10d %10d", "True D=1", cm(2,1), cm(2,2));
end
