def _lambda_to_weights(self, X, y, lambda_star):
        """
        Compute the support-vector weights and the bias w0 using the optimal lambda values. 
        To compute the bias w0, find one point known to be on the margin and use it to solve for w0.

        (this function is used in the fit method)

        Parameters:
        - X: training data (n_examples, n_features)
        - y: class labels (n_examples, 1) in {-1, 1} format
        - lambda_star: optimal values of the Lagrange multipliers (n_examples, 1)
        Returns:
        - w: support-vector weights (n_support_vectors, 1)
        - w0: bias (scalar)

        """
        w = None
        w0 = None
        support_mask = lambda_star > self.tol
        w_col = lambda_star[support_mask].reshape(-1, 1) * y[support_mask].reshape(-1, 1)
        sv_indices = np.where(support_mask)[0]
        j = sv_indices[0]
        k_j = self._kernel(X[j:j+1], X[support_mask])
        w0 = float((y[j] - k_j @ w_col).item())
        w=w_col.ravel()
        return w, w0

def fit(self, X, y):
        """
        Fit training data by solving the dual soft-margin SVM QP.
        """
        X = np.asarray(X, dtype=float)
        y = self._labels_to_pm1(y)
        n_examples = X.shape[0]
        self._gamma = self.gamma if self.gamma is not None else 1.0 / X.shape[1]

        # Empty matrices and vectors for the QP. Assign them the appropriate values in the space below.
        P = None
        q = None
        G = None
        h = None
        A = None
        b = None
        # you may find this matrix useful
        K = self._kernel(X, X)
        
        y = y.reshape(-1, 1)
        P = (y @ y.T) * K
        q = -np.ones((n_examples,))
        G = np.vstack([np.eye(n_examples), -np.eye(n_examples)])
        h = np.hstack([self.C * np.ones((n_examples,)), np.zeros((n_examples,))])
        A = y.reshape(1, -1)
        b = np.array([0.0])

        lambda_star = solve_QP(P, q, G, h, A, b)
        self.lambda_star = lambda_star
        self.support_mask = lambda_star > self.tol
        self.support_vectors_ = X[self.support_mask]

        self.w, self.w0 = self._lambda_to_weights(X, y, lambda_star)
    
        return self


def cross_validation(X, y, n_folds, classifier, random_state=42):
    """
    n-fold cross-validation. Split the data randomly into n_folds roughly equal subsets.
    Repeat for i=1,...,n_folds iterations: set aside subset i, train a classifier
    using the remaining n_folds-1 subsets, and evaluate it on subset i.
    Return the average accuracy across all n_folds iterations.

    Parameters:
    ----------
    X : array-like of shape (n_samples, n_features)
        Training data.
    y : array-like of shape (n_samples,) or (n_samples, 1)
        Target values.
    n_folds : int
        Number of folds for cross-validation.
    classifier : object
        Classifier object that implements fit() and predict() methods.
    random_state : int
        Random seed for reproducibility.

    """

    # set random seed
    np.random.seed(random_state)

    # copy and reshape data so we will not shuffle the original data
    X = X.copy()
    y = np.reshape(y.copy(), (-1, 1))

    # shuffle data
    data_Xy = np.hstack((X, y.reshape(-1, 1)))
    np.random.shuffle(data_Xy)
    X = data_Xy[:, :-1]
    y = data_Xy[:, -1].reshape(-1,1)

    # build folds
    X_folds = np.array_split(X, n_folds)
    y_folds = np.array_split(y, n_folds)

    accuracy = None
    accuracies = []
    for i in range(n_folds):
        X_train = np.vstack([X_folds[j] for j in range(n_folds) if j != i])
        y_train = np.vstack([y_folds[j] for j in range(n_folds) if j != i])
        X_val = X_folds[i]
        y_val = y_folds[i]
        classifier.fit(X_train, y_train)
        y_pred = classifier.predict(X_val)
        accuracy_fold = np.mean(y_pred.flatten() == y_val.flatten())
        accuracies.append(accuracy_fold)

    accuracy = np.mean(accuracies)    
    return accuracy