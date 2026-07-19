import numpy as np
import copy


def sample_data(n_dimensions, class_means, n_left, n_right, seed=42):
    """
    Sample data from two Gaussian classes with identity covariance.
    !! DO NOT MODIFY THIS FUNCTION !!!

    Parameters
    ----------
    n_dimensions : int
        Number of features for each sample.
    class_means : array-like of shape (2, n_dimensions)
        Mean vectors for the two classes. The first mean is labeled -1 and
        the second mean is labeled 1.
    n_left : int
        Number of samples from the first Gaussian.
    n_right : int
        Number of samples from the second Gaussian.
    seed : int, optional (default=42)
        Random number generator seed.

    Returns
    -------
    X : ndarray of shape (n_left + n_right, n_dimensions)
        Sampled feature vectors.
    y : ndarray of shape (n_left + n_right,)
        Class labels in {-1, 1}.
    """
    class_means = np.asarray(class_means, dtype=float)
    if class_means.shape != (2, n_dimensions):
        raise ValueError("class_means must have shape (2, n_dimensions)")

    rng = np.random.default_rng(seed)
    cov = np.eye(n_dimensions)

    X_left = rng.multivariate_normal(class_means[0], cov, size=n_left)
    X_right = rng.multivariate_normal(class_means[1], cov, size=n_right)

    X = np.vstack([X_left, X_right])
    y = np.hstack([-np.ones(n_left, dtype=int), np.ones(n_right, dtype=int)])

    return X, y


class LinearSVM(object):
    """
    Linear SVM Classifier. Use hinge loss minimization with gradient descent.

    Parameters
    ----------
    C : float, optional (default=1.0)
        The slackness hyperparameter.
    learning_rate : float, optional (default=0.001)
        The learning rate for the gradient descent.
    max_iter : int, optional (default=10000)
        The maximum number of iterations for the gradient descent.
    random_state : int, optional (default=1)
        Random number generator seed for random weight
        initialization.
    eps : float, optional (default=0.000001)
        The minimum change in the loss to declare convergence.
    """


    def __init__(self, learning_rate=0.05, C=1.0, max_iter=100000, random_state=42, eps=1e-10):
        self.learning_rate = learning_rate
        self.C = C  # regularization parameter
        self.max_iter = max_iter
        self.random_state = random_state
        self.loss_history = [np.inf]
        self.eps = eps

        self.w = None
        self.w0 = None

    def predict_raw(self, X):
        """
        Compute raw predictions (before thresholding): <w,x> + w0
        !! DO NOT MODIFY THIS METHOD !!!
        """
        return X @ self.w + self.w0

    def predict(self, X):
        """
        Return the predicted class labels in {-1, 1}.
        !! DO NOT MODIFY THIS METHOD !!!
        """
        raw_predictions = self.predict_raw(X)
        return 2.0 * (raw_predictions >= 0) - 1.0

    def fit(self, X, y, verbose=False):
        """
        Fit training data (the learning phase).
        !! DO NOT MODIFY THIS METHOD !!!

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training samples, where n_examples is the number of examples and
            n_features is the number of features.
        y : array-like of shape (n_samples,) or (n_samples, 1)
            Class labels
        verbose : bool, optional (default=False)
            If True, print the loss every 100 iterations.
        """
        # set random seed
        np.random.seed(self.random_state)

        # get shape data
        n_examples = X.shape[0]
        n_features = X.shape[1]

        # guess random w and w0
        self.w = np.random.random((n_features, 1))
        self.w0 = np.random.random()

        # ensure y is in {-1, 1} format
        y = np.array(y).reshape(-1, 1)
        y = np.where(y == 0, -1, y)
        self.loss_history = [np.inf]

        for iteration in range(self.max_iter):
            # compute raw predictions (<w,x> + w0)
            raw_predictions = self.predict_raw(X)
            
            # compute hinge loss and gradients
            loss, dw, dw0 = self.compute_hinge_loss_gradients(X, y, raw_predictions)
            
            # print loss every 100 iterations
            if (iteration + 1) % 100 == 0 and verbose:
                print(f"Iteration {iteration + 1}: Loss = {loss:.6f}")
            
            # update parameters using gradient descent
            self.w  -= self.learning_rate * dw
            self.w0 -= self.learning_rate * dw0

            # check if the loss has converged:
            if abs(self.loss_history[-1] - loss) < self.eps:
                break
            
            self.loss_history.append(loss)
            

    def compute_hinge_loss_gradients(self, X, y, raw_predictions):
        """
        Compute hinge loss and its gradients
        Inputs:
        - X: training data (n_examples, n_features)
        - y: class labels (n_examples, 1) in {-1, 1} format
        - raw_predictions: raw predictions (<w,x> + w0) (n_examples, 1)
        Outputs:
        - loss: scalar, the hinge loss
        - dw: gradient of the loss with respect to w (n_features, 1)
        - dw0: gradient of the loss with respect to w0 (scalar)
        """

        loss = None
        dw   = None 
        dw0  = None 
        ###########################################################################
        # TODO: Implement the function in section below.                          #
        ###########################################################################
        n = X.shape[0]

        # compute margins for all examples: 1 - y * (<w,x> + w0)
        margins = 1.0 - y * raw_predictions

        # compute hinge loss: (1/n) * sum(max(0, margins)) + (1/2) * ||w||^2
        reg_term = 0.5 * np.sum(self.w ** 2)
        hinge_term = self.C / n * np.sum(np.maximum(0, margins))
        loss = reg_term + hinge_term

        # compute gradients:
        violate_mask = (margins > 0).astype(float)
        dw = self.w - self.C / n * (X.T @ (y * violate_mask))
        dw0 = -self.C / n * np.sum(y * violate_mask)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################

        return loss, dw, dw0


def is_separating_hyperplane(X_train, y_train, C):
    """
    Check if minimizing hinge loss with gradient descent will find a 
    separating hyperplane for the given data and C value.

    Inputs:
    - X_train: training data (n_examples, n_features)
    - y_train: class labels (n_examples, 1) in {-1, 1} format
    - C: hinge loss regularization parameter
    Output:
    - is_separating: bool, True if a separating hyperplane exists, False otherwise

    Note: use the default values for the LinearSVM class:
    max_iter=100000, learning_rate=0.05, eps=1e-10, random_state=42
    """

    is_separating = False
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    # create and fit the SVM model
    svm = LinearSVM(learning_rate=0.05, C=C, max_iter=100000, random_state=42, eps=1e-10)
    svm.fit(X_train, y_train)

    # predict on the training data and check if all predictions match the true labels
    y_pred = svm.predict(X_train)
    is_separating = np.all(y_pred.ravel() == y_train.flatten())
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return is_separating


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

    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    for i in range(n_folds):

        # build training and validation sets
        X_val = X_folds[i]
        y_val = y_folds[i]
        X_train = np.vstack(X_folds[:i] + X_folds[i+1:])
        y_train = np.vstack(y_folds[:i] + y_folds[i+1:])

        # fit the classifier on the training set and evaluate on the validation set
        clf = copy.deepcopy(classifier)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_val)
        accuracy_i = np.mean(y_pred.ravel() == y_val.ravel())

        if accuracy is None:
            accuracy = accuracy_i
        else:
            accuracy += accuracy_i
    
    accuracy /= n_folds
    
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################    
    return accuracy

def solve_QP(P, q, G=None, h=None, A=None, b=None, verbose=False):
    """
    Solve a quadratic programming problem using cvxpy.
    !! DO NOT MODIFY THIS FUNCTION !!!

    The QP is expected in the standard form:
        min_z  0.5 * z.T @ P @ z + q.T @ z
        s.t.   G @ z <= h
               A @ z == b

    Parameters
    ----------
    P : array-like of shape (p, p)
        Positive semidefinite quadratic term.
    q : array-like of shape (p,)
        Linear term.
    G : array-like of shape (m, p), optional
        Inequality constraint matrix.
    h : array-like of shape (m,), optional
        Inequality constraint vector.
    A : array-like of shape (r, p), optional
        Equality constraint matrix.
    b : array-like of shape (r,), optional
        Equality constraint vector.

    Returns
    -------
    z : ndarray of shape (p,)
        The optimizer.
    """
    try:
        from importlib import import_module
        cp = import_module("cvxpy")
    except ImportError as exc:
        raise ImportError("solve_QP requires cvxpy. Install it with `pip install cvxpy`.") from exc

    P = np.asarray(P, dtype=float)
    q = np.asarray(q, dtype=float).ravel()
    P = 0.5 * (P + P.T)

    z = cp.Variable(q.shape[0])
    objective = cp.Minimize(0.5 * cp.quad_form(z, cp.psd_wrap(P)) + q @ z)
    constraints = []

    if G is not None and h is not None:
        constraints.append(np.asarray(G, dtype=float) @ z <= np.asarray(h, dtype=float).ravel())
    if A is not None and b is not None:
        constraints.append(np.asarray(A, dtype=float) @ z == np.asarray(b, dtype=float).ravel())

    problem = cp.Problem(objective, constraints)
    for solver in ("OSQP", "CLARABEL", "SCS"): # solvers to try
        try:
            problem.solve(solver=solver, verbose=verbose)
        except cp.SolverError:
            continue
        if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return np.asarray(z.value, dtype=float).ravel()

    raise ValueError(f"QP solver failed with status: {problem.status}")


class KernelSVM(object):
    """
    Kernel SVM classifier trained by solving the soft-margin dual problem.

    Parameters
    ----------
    C : float, optional (default=1.0)
        Slackness hyperparameter.
    kernel : {'rbf', 'poly', 'polynomial'}, optional (default='rbf')
        Kernel type.
    degree : int, optional (default=3)
        Polynomial kernel degree.
    coef0 : float, optional (default=1.0)
        Additive constant in the polynomial kernel.
    gamma : float, optional (default=None)
        Kernel scale. If None, uses 1 / n_features during fitting.
    tol : float, optional (default=1e-5)
        Threshold for identifying support vectors.
    """

    def __init__(self, C=1.0, kernel='rbf', degree=3, coef0=1.0, gamma=None, tol=1e-5):
        self.C = C
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.tol = tol

        self.lambda_star = None
        self.support_vectors_ = None
        self.w0 = None
        self._gamma = None

    def _labels_to_pm1(self, y):
        """
        Convert labels to {-1, 1} format. If the label is 0, convert it to -1.
        !! DO NOT MODIFY THIS METHOD !!!
        """
        y = np.asarray(y).ravel()
        return np.where(y == 0, -1.0, y.astype(float))

    def predict_raw(self, X):
        """
        Compute raw predictions before thresholding. 
        !! DO NOT MODIFY THIS METHOD !!!
        """
        X = np.asarray(X, dtype=float)
        K = self._kernel(X, self.support_vectors_)
        return K @ self.w + self.w0

    def predict(self, X):
        """
        Return predicted class labels in {-1, 1}.
        !! DO NOT MODIFY THIS METHOD !!!
        """
        raw_predictions = self.predict_raw(X)
        return 2.0 * (raw_predictions >= 0) - 1.0

    def score(self, X, y):
        """
        Return classification accuracy.
        !! DO NOT MODIFY THIS METHOD !!!
        """
        y = self._labels_to_pm1(y)
        y_hat = self.predict(X)
        return float(np.mean(y_hat == y))

    def _kernel(self, x, z):
        """
        Compute the kernel function between x and z.
        This function is vectorized, so if x and z are matrices of size n X p, 
        the output will be a matrix of the same shape n X n in which each entry is 
        K(x_i,z_j).
        !! DO NOT MODIFY THIS METHOD !!!

        Parameters:
        - x: array-like of shape (n_samples, n_features)
        - z: array-like of shape (n_samples, n_features)
        Returns:
        - kernel_matrix: array-like of shape (n_samples, n_samples)
        """
        x = np.asarray(x, dtype=float)
        z = np.asarray(z, dtype=float)
        kernel = self.kernel.lower()
        if kernel in ('poly', 'polynomial'):
            return (self._gamma * (x @ z.T) + self.coef0) ** self.degree
        if kernel == 'rbf':
            X_norm = np.sum(x ** 2, axis=1)[:, None]
            Z_norm = np.sum(z ** 2, axis=1)[None, :]
            distances = X_norm + Z_norm - 2.0 * (x @ z.T)
            return np.exp(-self._gamma * distances)

        raise ValueError("kernel must be one of {'rbf', 'poly', 'polynomial'}")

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
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        y = np.asarray(y).flatten()
        lambda_star = np.asarray(lambda_star).flatten()

        # Identify support vectors: those with lambda > tolerance, handle case with no support vectors
        support_mask = lambda_star > self.tol
        if not np.any(support_mask):
            w = np.zeros((X.shape[1], 1))
            w0 = 0.0
            return w, w0

        # Extract Lagrange multipliers and labels for support vectors
        sv_lambda = lambda_star[support_mask]
        sv_y = y[support_mask]

        # Compute weight vector: w = sum(lambda_i * y_i * x_i) for support vectors
        w_col = (sv_lambda * sv_y)[:, None]
        w = w_col
        support_vectors = X[support_mask]

        # Identify margin support vectors: those strictly between 0 and C, handle case with no margin support vectors
        margin_mask = (lambda_star > self.tol) & (lambda_star < self.C - self.tol)
        if not np.any(margin_mask):
            margin_mask = support_mask
        
        # Get first margin vector and its label
        x_margin = X[margin_mask][0:1]
        y_margin = y[margin_mask][0]

        # Compute bias: w0 = y_margin - f(x_margin) where f(x) = sum(lambda_i * y_i * K(x_i, x))
        K_margin = self._kernel(x_margin, support_vectors)
        pred_margin = float((K_margin @ w_col).ravel()[0])
        w0 = float(y_margin - pred_margin)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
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
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # Compute kernel matrix K(x_i, x_j) for all pairs of training examples
        K = self._kernel(X, X)
        
        # P_ij = y_i * y_j * K(x_i, x_j)
        y_col = y.reshape(-1, 1)
        P = (y_col @ y_col.T) * K
        
        # q = All -1s (objective minimizes -sum(lambda_i))
        q = -np.ones(n_examples, dtype=float)
        
        # G, h for inequality constraints: 0 <= lambda_i <= C 
        G = np.vstack([np.eye(n_examples), -np.eye(n_examples)])
        h = np.concatenate([self.C * np.ones(n_examples, dtype=float), np.zeros(n_examples, dtype=float)])
        
        # A, b for equality constraint: sum(lambda_i * y_i) = 0
        A = y.reshape(1, -1)
        b = np.zeros(1, dtype=float)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        lambda_star = solve_QP(P, q, G, h, A, b)
        self.lambda_star = lambda_star
        self.support_mask = lambda_star > self.tol
        self.support_vectors_ = X[self.support_mask]

        self.w, self.w0 = self._lambda_to_weights(X, y, lambda_star)
    
        return self

