import numpy as np


def get_random_centroids(X, k, random_state=None):
    '''
    Each centroid is a point in RGB space (color) in the image.
    This function should randomly sample `k` different pixels from the input
    image as the initial centroids for the K-means algorithm.
    The selected `k` pixels should be sampled uniformly from all sets
    of `k` pixels in the image.
    Input: a single image of shape `(num_pixels, 3)`, `k`, the number of centroids,
    and optional `random_state` for reproducible random sampling.
    Notice we are flattening the image to a two dimensional array.
    Output: Randomly chosen centroids of shape `(k, 3)` as a numpy array.
    '''
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    if random_state is not None:
        np.random.seed(random_state)
    indices = np.random.choice(X.shape[0], size=k, replace=False)
    return X[indices]
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################


def l_p_dist_from_centroids(X, centroids, p=2):
    '''
    Inputs:
    A single image of shape (num_pixels, 3)
    The centroids of shape (k, 3)
    The parameter p for the L_p norm distance measure.

    Output: numpy array of shape `(k, num_pixels)`,
    in which entry [j, i] holds the distance of the i-th pixel from the j-th centroid.
    '''
    distances = None
    k = len(centroids)
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    distances = np.zeros((k, X.shape[0]))
    for i, centroid in enumerate(centroids):
        distances[i] = np.linalg.norm(X.astype(np.float64) - centroid, ord=p, axis=1)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return distances


def kmeans(X, k, p, max_iter=100, epsilon=1e-8, random_state=None):
    """
    Inputs:
    - X: a single image of shape (num_pixels, 3).
    - k: number of centroids.
    - p: the parameter governing the L_p distance measure.
    - max_iter: the maximum number of iterations to perform.
    - epsilon: the threshold for convergence.
    - random_state: optional random seed for centroid initialization and empty-cluster handling.

    Outputs:
    - The final centroids as a numpy array of shape `(k, 3)`.
    - The final assignment of all pixels to the closest centroids as a 1-D
      integer numpy array of shape `(num_pixels,)`.
    - The final WCSS as a float.

    If a cluster has no assigned pixels in an update step, randomly choose one
    datapoint from X and set it as the new centroid of that cluster.
    """
    cluster_assignments = None
    centroids = get_random_centroids(X, k, random_state=random_state).astype(np.float64)
    WCSS = None
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    for iteration in range(max_iter):
        old_centroids = centroids.copy()
        
        # Assign each pixel to the closest centroid
        distances = l_p_dist_from_centroids(X, centroids, p=p)
        cluster_assignments = np.argmin(distances, axis=0)
        
        # Update centroids by averaging the pixels in each cluster
        new_centroids = np.zeros_like(centroids)
        for j in range(k):
            cluster_pixels = X[cluster_assignments == j]
            
            if len(cluster_pixels) > 0:
                new_centroids[j] = np.mean(cluster_pixels, axis=0)
            else:
                # If a cluster is empty, randomly pick a data point from X
                random_idx = np.random.choice(X.shape[0])
                new_centroids[j] = X[random_idx]
                
        # Check for convergence
        centroid_shifts = np.sum(np.abs(new_centroids - old_centroids) ** p, axis=1) ** (1 / p)
        if np.all(centroid_shifts < epsilon):
            centroids = new_centroids
            break
            
        centroids = new_centroids

    # Compute final assignments and WCSS
    distances = l_p_dist_from_centroids(X, centroids, p=p)
    cluster_assignments = np.argmin(distances, axis=0)
    min_distances = distances[cluster_assignments, np.arange(X.shape[0])]
    WCSS = np.sum(min_distances ** p)

    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return centroids, cluster_assignments, WCSS


def norm_pdf(x, mu, sigma):
    """
    Normal density function.
    Inputs:
    - x: a real value or a vector of real values
    - mu: mean of the normal distribution
    - sigma: standard deviation of the normal distribution
    Outputs:
    - prob: the probability densities of the normal distribution at x,
      as a numpy array. If `mu` and `sigma` are scalars, the output shape is
      `(n, 1)`, where n is the number of values in x. If `mu` and `sigma`
      describe k distributions, the output broadcasts to shape `(n, k)`.
    """
    x = np.reshape(x, (-1, 1))
    prob = np.zeros_like(x, dtype=float)
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    # Calculate the normal PDF using the formula:
    prob = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return prob


def gmm_pdf(x, weights, mus, sigmas):
    """
    Probability density function of a univariate Gaussian mixture model.
    Inputs:
    - x: a real value or a vector of real values
    - weights: a vector of weights for each Gaussian component
    - mus: a vector of means for each Gaussian component
    - sigmas: a vector of standard deviations for each Gaussian component
    Outputs:
    - prob: the probability densities of the GMM at x,
      as a numpy array of shape `(n, 1)`, where n is the number of values in x.
    """
    x = np.reshape(x, (-1, 1))
    prob = np.zeros_like(x, dtype=float)
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    # Calculate the PDF of each Gaussian component at x
    comp_pdfs = norm_pdf(x, mus, sigmas)
    weights = np.array(weights, dtype=float)

    # Calculate the weighted sum of the component PDFs to get the GMM PDF
    prob = np.sum(weights * comp_pdfs, axis=1, keepdims=True)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return prob


class GMM(object):
    """
    Fit a Gaussian Mixture Model (EM) to one-dimensional data.

    Parameters
    ----------
    k : int
      Number of Gaussian components
    max_iter : int
      Maximum number of passes over the training dataset in the EM process
    eps : float
      Minimal change in the cost to declare convergence
    random_state : int
      Random number generator seed for random parameter initialization
    """

    def __init__(self, k=1, max_iter=1000, eps=0.000001, random_state=42):
        """
        THIS CONSTRUCTOR IS ALREADY IMPLEMENTED. DO NOT MODIFY IT.
        """
        # parameters defining the GMM
        self.k = k
        self.weights = None
        self.mus = None
        self.sigmas = None

        # parameters for the EM algorithm
        self.max_iter = max_iter
        self.eps = eps
        self.random_state = random_state
        np.random.seed(self.random_state)

        # attributes for the EM algorithm
        self.responsibilities = None
        self.losses = None

    def get_dist_params(self):
        """
        Return the distribution parameters of the GMM.
        Outputs:
        - params: a dictionary with keys 'weights', 'mus', 'sigmas'
          containing the GMM parameters.
        THIS FUNCTION IS ALREADY IMPLEMENTED. DO NOT MODIFY IT.
        """
        return {'weights': self.weights, 'mus': self.mus, 'sigmas': self.sigmas}

    def init_params(self, X):
        """
        Initialize GMM parameters (weights, mus, sigmas).
        Used in the beginning of the EM algorithm.
        Inputs:
        - X: training data as a 1-D array of shape `(n_examples,)` or a
          2-D column array of shape `(n_examples, 1)`
        THIS FUNCTION IS ALREADY IMPLEMENTED. DO NOT MODIFY IT.
        """
        self.losses = []

        self.weights = np.array([1 / self.k] * self.k)

        if self.k == 1:
            # If k is 1, a good guess is the empirical mean and std.
            self.mus = np.array([np.mean(X)])
            self.sigmas = np.array([np.std(X)])
        else:
            self.mus = np.random.random(self.k)
            self.sigmas = np.random.random(self.k)

            # Avoid starting with sigmas that are too small.
            self.sigmas[self.sigmas < 0.25] += 0.25

    def fit(self, X, verbose=False):
        """
        Fit GMM to data using the EM algorithm.
        Use init_params to initialize all model parameters and then apply the
        EM algorithm by invoking the expectation and maximization functions (see below).
        Store the parameters in attributes of the EM object and the losses in
        self.losses.
        The function halts when the difference between current and previous loss
        is less than eps or when max_iter is reached.
        Inputs:
        - X: training data as a 1-D array of shape `(n_examples,)` or a
          2-D column array of shape `(n_examples, 1)`
        - verbose: if True, print initial parameters and the loss every 5 iterations
        """
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # Inititialization
        X = np.asarray(X).reshape(-1, 1)
        self.init_params(X)
        prev_loss = self.loss(X)
        self.losses.append(prev_loss)
        if verbose:
            print(f"Initial parameters: weights={self.weights}, mus={self.mus}, sigmas={self.sigmas}")
            print(f"Initial loss: {prev_loss}")

        # Run EM algorithm
        for iteration in range(self.max_iter):
            self.expectation(X)
            self.maximization(X)

            # Calculate negative log likelihood loss after parameters update
            current_loss = self.loss(X)
            self.losses.append(current_loss)

            if verbose and iteration % 5 == 0:
                print(f"Iteration {iteration}: loss={current_loss}")
            
            # Check for convergence
            if abs(current_loss - prev_loss) < self.eps:
                break

            prev_loss = current_loss
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################

    def expectation(self, X):
        """
        Implement the E step of the EM algorithm.
        Calculate the responsibilities (posterior probabilities) of each Gaussian
        component for each data point. Update self.responsibilities.
        Inputs:
        - X: training data as a 1-D array of shape `(n_examples,)` or a
          2-D column array of shape `(n_examples, 1)`
        """
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        X = np.asarray(X).reshape(-1, 1)

        # Calculate component PDFs for all examples across all Gaussian components
        component_pdfs = norm_pdf(X, self.mus, self.sigmas)

        # Multiply each component PDF by its corresponding weight
        weighted_pdfs = self.weights * component_pdfs

        # Calculate the denominator by summing weights across components
        sum_weighted_pdfs = np.sum(weighted_pdfs, axis=1, keepdims=True)

        self.responsibilities = weighted_pdfs / sum_weighted_pdfs
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################

    def maximization(self, X):
        """
        Implement the M step of the EM algorithm.
        Update the GMM parameters (weights, mus, sigmas) based on the current
        responsibilities.
        Inputs:
        - X: training data as a 1-D array of shape `(n_examples,)` or a
          2-D column array of shape `(n_examples, 1)`
        """
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        X = np.asarray(X).reshape(-1, 1)

        # Sum of responsibilities for each gaussian component
        N_k = np.sum(self.responsibilities, axis=0)

        # Update weights, mus and sigmas
        self.weights = N_k / X.shape[0]
        self.mus = np.sum(self.responsibilities * X, axis=0) / N_k
        self.sigmas = np.sqrt(np.sum(self.responsibilities * (X - self.mus) ** 2, axis=0) / N_k)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################

    def loss(self, X):
        """
        Calculate the loss function for the GMM.
        The loss is the negative log likelihood of the data given the GMM parameters.
        Inputs:
        - X: training data as a 1-D array of shape `(n_examples,)` or a
          2-D column array of shape `(n_examples, 1)`
        Outputs:
        - c: the loss value (scalar)
        """
        # Truncate very small sigmas to avoid numerical issues.
        sigma_eps = 0.000000000001
        self.sigmas[self.sigmas < sigma_eps] = sigma_eps
        c = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # Evaluate the GMM PDF at each data point
        probs = self.pdf(X)

        # Compute the negative log likelihood
        c = -np.sum(np.log(probs))
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return c

    def pdf(self, x):
        """
        Return the probability density function of the GMM at point x.
        Inputs:
        - x: a real value or a vector of real values
        Outputs:
        - prob: the probability densities of the GMM at x,
          as a numpy array of shape `(n, 1)`, where n is the number of values in x.
        """
        prob = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        prob = gmm_pdf(x, self.weights, self.mus, self.sigmas)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return prob


class NaiveBayesGMM(object):
    """
    Naive Bayes classifier using Gaussian mixture models.

    Parameters
    ----------
    k : int
      Number of Gaussians in each one-dimensional GMM
    random_state : int
      Random number generator seed for random parameter initialization
    """

    def __init__(self, k=1, random_state=42):
        self.k = k
        self.random_state = random_state

        self.prior = None
        self.gmm_dict = None

    def fit(self, X, y, verbose=False):
        """
        Fit class conditional distributions and prior probabilities.
        A GMM is fitted for each feature of each class using the EM algorithm.
        The fitted GMM objects are stored in a dictionary, where the keys are
        class labels and feature indices. The prior probabilities are stored in
        self.prior.
        Inputs:
        - X: training data (n_examples, n_features)
        - y: class labels as a 1-D array of shape `(n_examples,)` or a
          2-D column array of shape `(n_examples, 1)`
        """
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        y = np.ravel(y)
        n_examples, n_features = X.shape
        classes = np.unique(y)
        self.prior = {}
        self.gmm_dict = {}

        # Iterate through each class and feature to fit a GMMs
        for cls in classes:
            class_mask = (y == cls)

            # Prior probability is the fraction of samples in this class
            self.prior[cls] = np.mean(class_mask)

            # Extract training data for class cls
            x_cls = X[class_mask]

            # For each feature, fit a 1D GMM
            for f in range(n_features):
                # 1D data for the f-th feature of class cls
                feature_data = x_cls[:, f]
                
                # Instantiate and fit a GMM with k components
                gmm = GMM(k=self.k, random_state=self.random_state)
                gmm.fit(feature_data)
                self.gmm_dict[(cls, f)] = gmm
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################

    def predict(self, X):
        """
        Return the predicted class labels.
        Inputs:
        - X: test data (n_examples, n_features)
        Outputs:
        - class_predictions: predicted class labels (n_examples, 1)

        You may compute the MAP rule using log probabilities instead of
        multiplying probabilities directly. This is numerically more stable and
        gives the same argmax.
        """
        class_predictions = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        n_examples, n_features = X.shape
        classes = list(self.prior.keys())
        num_classes = len(classes)

        # Create a matrix to hold log posterior probabilities for each class and sample
        log_posteriors = np.zeros((n_examples, num_classes))
        
        # Compute log posterior probabilities for each class
        for i, cls in enumerate(classes):
            
            # Initialize log prior
            log_posteriors[:,i] = np.log(self.prior[cls])
            
            # Add log likelihoods for each feature
            for f in range(n_features):
                gmm = self.gmm_dict[(cls, f)]

                # Evaulate GMM PDF for the f-th feature of all samples
                pdfs = gmm.pdf(X[:, f].ravel().reshape(-1, 1))

                # Add log likelihood to log posterior
                log_posteriors[:,i] += np.log(pdfs.flatten())

        # Predict the class with the highest log posterior probability for each sample
        best_class_indices = np.argmax(log_posteriors, axis=1)

        # Map indices back to class labels
        class_predictions = np.array([classes[i] for i in best_class_indices]).reshape(-1, 1)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return class_predictions
