import numpy as np
import math
import statistics

def poisson_log_pmf(k, rate):
    """
    k: A discrete instance or an array of discrete instances
    rate: poisson rate parameter (lambda)

    return the log pmf value for instances k given the rate
    """

    log_p = None
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    # log(P(X=k)) = k * log(lambda) - lambda - log(k!)
    k = np.asarray(k)
    log_factorial = np.vectorize(lambda n: math.log(math.factorial(int(n))))(k)
    log_p = k * np.log(rate) - rate - log_factorial
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return log_p


def poission_analytic_mle(samples):
    """
    samples: set of univariate discrete observations

    return: the rate that maximizes the likelihood
    """
    mean = None
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    mean = np.mean(samples)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return mean

def poission_confidence_interval(lambda_mle, n, alpha=0.05):
    """
    lambda_mle: an MLE for the rate parameter (lambda) in a Poisson distribution
    n: the number of samples used to estimate lambda_mle
    alpha: the significance level for the confidence interval (typically small value like 0.05)
 
    return: a tuple (lower_bound, upper_bound) representing the confidence interval
    """
    # You may use statistics.NormalDist().inv_cdf to compute the inverse of the normal CDF
    lower_bound = None
    upper_bound = None
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    z = statistics.NormalDist().inv_cdf(1 - alpha / 2)  # z-score for the confidence level
    standard_error = math.sqrt(lambda_mle / n)  # standard error of the MLE
    lower_bound = lambda_mle - z * standard_error
    upper_bound = lambda_mle + z * standard_error
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return lower_bound, upper_bound

def get_poisson_log_likelihoods(samples, rates):
    """
    samples: set of univariate discrete observations
    rates: an iterable of rates to calculate log-likelihood by.

    return: 1d numpy array, where each value represents the log-likelihood value of rates[i]
    """
    likelihoods = None
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    sum_log_pmf = lambda rate: np.sum(poisson_log_pmf(samples, rate))
    likelihoods = np.array([sum_log_pmf(rate) for rate in rates])
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return likelihoods

class conditional_independence():

    def __init__(self):

        # You need to fill the None value with *valid* probabilities
        self.X = {0: 0.3, 1: 0.7}  # P(X=x)
        self.Y = {0: 0.3, 1: 0.7}  # P(Y=y)
        self.C = {0: 0.5, 1: 0.5}  # P(C=c)

        ###########################################################################
        # TODO: Fill in the joint probability dictionaries below.                 #
        #       Make sure that X, Y, C, X_Y, X_C, and Y_C are all                 #
        #       consistent with X_Y_C                                             # 
        ###########################################################################
        # P(X=x, Y=y, C=c)
        self.X_Y_C = {
            (0, 0, 0): 0.08,
            (0, 0, 1): 0.02,
            (0, 1, 0): 0.12,
            (0, 1, 1): 0.08,
            (1, 0, 0): 0.12,
            (1, 0, 1): 0.08,
            (1, 1, 0): 0.18,
            (1, 1, 1): 0.32,
        } 
        # P(X=x, Y=y)
        self.X_Y = {
            (0, 0): 0.1,
            (0, 1): 0.2,
            (1, 0): 0.2,
            (1, 1): 0.5
        }

        # P(X=x, C=c)
        self.X_C = {
            (0, 0): 0.2,
            (0, 1): 0.1,
            (1, 0): 0.3,
            (1, 1): 0.4
        }

        # P(Y=y, C=c)
        self.Y_C = {
            (0, 0): 0.2,
            (0, 1): 0.1,
            (1, 0): 0.3,
            (1, 1): 0.4
        }

        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################

    def is_X_Y_dependent(self):
        """
        return True iff X and Y are dependent
        """
        X = self.X
        Y = self.Y
        X_Y = self.X_Y
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # Check if P(X,Y) == P(X)*P(Y) for all x,y
        for x in X:
            for y in Y:
                if X_Y[(x, y)] != X[x] * Y[y]:
                    return True
        return False
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################

    def is_X_Y_given_C_independent(self):
        """
        return True iff X_given_C and Y_given_C are independent
        """
        X = self.X
        Y = self.Y
        C = self.C
        X_C = self.X_C
        Y_C = self.Y_C
        X_Y_C = self.X_Y_C
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # Check if P(X,Y|C) == P(X|C)*P(Y|C) for all x,y,c
        for c in C:
            for x in X:
                for y in Y:
                    # P(X,Y|C) == P(X|C)*P(Y|C)  <=>  P(X,Y,C) == P(X,C)*P(Y,C)/P(C)
                    if not math.isclose(X_Y_C[(x, y, c)],
                                        X_C[(x, c)] * Y_C[(y, c)] / C[c]):
                        return False
        return True
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################


def normal_pdf(x, mean, std):
    """
    Calculate normal density function for a given x, mean and standard deviation.
 
    Input:
    - x: A value we want to compute the distribution for.
    - mean: The mean value of the distribution.
    - std:  The standard deviation of the distribution.
 
    Returns the normal distribution pdf according to the given mean and std for the given x.    
    """
    p = None
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    # The normal distribution formula
    p = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean) / std) ** 2)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return p

class NaiveNormalClassDistribution():
    def __init__(self, class_value):
        """
        A class which encapsulates information on the feature-specific
        class conditional distributions for a given class label.
        Each of these distributions is a univariate normal distribution with
        separate parameters (mean and std).
        The distribution parameters are estimated using the fit method.
        
        Input
        - class_value : The class label to calculate the class conditionals for.
        """
        self.class_value = class_value
        self.prior = None
        self.means = None
        self.stds = None

    def fit(self, dataset):
        """
        Fit the class prior and feature-specific normal parameters from data.

        Input
        - dataset: The training dataset as a 2d numpy array, assuming the class label is the last column
        """
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        class_data = dataset[dataset[:, -1] == self.class_value] # filter dataset for the given class label
        self.prior = len(class_data) / len(dataset)
        self.means = np.mean(class_data[:, :-1], axis=0) 
        self.stds = np.std(class_data[:, :-1], axis=0, ddof=0)  # MLE standard deviation (divide by N)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
    
    def get_prior(self):
        """
        Returns the prior probability of the class, as computed from the training data.
        """
        prior = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        prior = self.prior
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return prior
    
    def get_instance_likelihood(self, x):
        """
        Returns the likelihood of the instance given the class label according to
        the feature-specific class conditionals fitted to the training data.
        """
        likelihood = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # Multiply the pdf values of each feature
        likelihood = 1
        for i in range(len(x)):
            likelihood *= normal_pdf(x[i], self.means[i], self.stds[i])
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return likelihood
    
    def get_instance_joint_prob(self, x):
        """
        Returns the joint probability of the input instance (x) and the class label.
        """
        joint_prob = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # Product of the prior and the likelihood
        joint_prob = self.get_prior() * self.get_instance_likelihood(x)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return joint_prob

class MAPClassifier():
    def __init__(self, ccd0 , ccd1):
        """
        A Maximum a posteriori classifier. 
        This class holds a ClassDistribution object (either NaiveNormal or MultiNormal)
        for each of the two class labels (0 and 1). 
        Using these objects it predicts class labels for input instances using the MAP rule.
    
        Input
            - ccd0 : A ClassDistribution object for class label 0.
            - ccd1 : A ClassDistribution object for class label 1.
        """
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        self.ccd0 = ccd0
        self.ccd1 = ccd1
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################

    def predict(self, x):
        """
        Predicts the instance class using the 2 distribution objects given in the object constructor.
    
        Input
            - An instance to predict.
        Output
            - 0 if the posterior probability of class 0 is higher and 1 otherwise.
        """
        pred = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # Compute the posterior probabilities for both classes and compare them
        posterior_0 = self.ccd0.get_instance_joint_prob(x)
        posterior_1 = self.ccd1.get_instance_joint_prob(x)
        pred = 0 if posterior_0 > posterior_1 else 1
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return pred

    
def multi_normal_pdf(x, mean, cov):
    """
    Calculate multivariate normal density function under specified mean vector
    and covariance matrix for a given x.
 
    Input:
    - x: A value we want to compute the distribution for.
    - mean: The mean vector of the distribution.
    - cov:  The covariance matrix of the distribution.
 
    Returns the normal distribution pdf according to the given mean and var for the given x.    
    """
    pdf = None
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    # The multivariate normal distribution formula is given by:
    # f(x) = (1 / ((2*pi)^(d/2) * sqrt(det(cov)))) * exp(-0.5 * (x - mean).T @ inv(cov) @ (x - mean))
    d = len(mean)
    x_minus_mean = np.array(x) - np.array(mean)
    cov_inv = np.linalg.inv(cov) # Inverse of the covariance matrix
    exponent = -0.5 * np.dot(x_minus_mean.T, np.dot(cov_inv, x_minus_mean))
    denominator = np.power(2 * math.pi, d / 2) * np.sqrt(np.linalg.det(cov))
    pdf = np.exp(exponent) / denominator
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return pdf

class MultiNormalClassDistribution():

    def __init__(self, class_value):
        """
        A class which encapsulates the multivariate normal distribution
        representing the class conditional distribution for a given class label.
        The distribution parameters are estimated using the fit method.
        
        Input
        - class_value : The class label to calculate the parameters for.
        """
        self.class_value = class_value
        self.prior = None
        self.mean = None
        self.cov = None

    def fit(self, dataset):
        """
        Fit the class prior, mean vector, and covariance matrix from data.

        Input
        - dataset: The training dataset as a 2d numpy array, assuming the class label is the last column
        The covariance matrix should be estimated using the sample covariance matrix.
        """
        ###########################################################################
        # TODO: Complete the function.                                           #
        ###########################################################################
        class_data = dataset[dataset[:, -1] == self.class_value]
        self.prior = len(class_data) / len(dataset)
        self.mean = np.mean(class_data[:, :-1], axis=0)
        self.cov = np.cov(class_data[:, :-1], rowvar=False, ddof=0)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        
    def get_prior(self):
        """
        Returns the prior probability of the class, as computed from the training data.
        """
        prior = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        prior = self.prior
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return prior
    
    def get_instance_likelihood(self, x):
        """
        Returns the likelihood of the instance given the class label according to
        the multivariate class conditionals fitted to the training data.
        """
        likelihood = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # Use the multi_normal_pdf function to compute the likelihood of x under 
        # the multivariate normal distribution defined by self.mean and self.cov
        likelihood = multi_normal_pdf(x, self.mean, self.cov)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return likelihood
    
    def get_instance_joint_prob(self, x):
        """
        Returns the joint probability of the input instance (x) and the class label.
        """
        joint_prob = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # P(X,Y) = P(X|Y)*P(Y)
        joint_prob = self.get_prior() * self.get_instance_likelihood(x)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return joint_prob



def compute_accuracy(test_set, map_classifier):
    """
    Compute the accuracy of a given MAP classifier on a given test set.
    
    Input
        - test_set: The test data (Numpy array) on which to compute the accuracy. The class label is the last column
        - map_classifier : A MAPClassifier object that predicts the class label from a feature vector.
        
    Output
        - Accuracy = #Correctly Classified / number of test samples
    """
    acc = None
    ###########################################################################
    # TODO: Implement the function.                                           #
    ###########################################################################
    # Iterate through test set, use map_classifier to predict class label for each instance, and count true labels to compute accuracy.
    correct_predictions = 0
    for instance in test_set:
        x = instance[:-1]  # features
        true_label = instance[-1]  # true class label
        predicted_label = map_classifier.predict(x)  # predicted class label
        if predicted_label == true_label: 
            correct_predictions += 1
    acc = correct_predictions / len(test_set)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return acc

class DiscreteNBClassDistribution():
    def __init__(self, class_value):
        """
        A class which encapsulates the probabilities for a discrete naive bayes
        class conditional distribution for a given class label.
        The feature-specific class conditional probabilities are estimated using
        the fit method with Laplace smoothing.
        
        Input
        - class_value : The class label to calculate the probabilities for.
        """
        self.class_value = class_value
        self.n_class = None
        self.prior = None
        self.feature_values = None
        self.probabilities = None

    def fit(self, dataset):
        """
        Fit the class prior and feature-specific discrete probabilities from data.

        Input
        - dataset: The training dataset as a 2d numpy array, assuming the class label is the last column
        """
        # find the feature-specific class conditional probabilities with Laplace smoothing
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # Filter the dataset for the given class label to compute the prior and the probabilities
        class_data = dataset[dataset[:, -1] == self.class_value]
        self.prior = len(class_data) / len(dataset)
        self.n_class = len(np.unique(dataset[:, -1]))
        self.n_class_samples = len(class_data)  # n_y, used for Laplace smoothing of unseen values
        self.feature_values = [np.unique(dataset[:, i]) for i in range(dataset.shape[1] - 1)]
        self.probabilities = {}

        # Compute the probabilities P(X_i = value | Y = class_value) for each feature i and each possible value of that feature.
        for i in range(dataset.shape[1] - 1):
            for value in self.feature_values[i]:
                count = np.sum(class_data[:, i] == value)
                self.probabilities[(i, value)] = (count + 1) / (len(class_data) + len(self.feature_values[i]))
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
    
    def get_prior(self):
        """
        Returns the prior probability of the class, as computed from the training data.
        """
        prior = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        prior = self.prior
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return prior
    
    def get_instance_likelihood(self, x):
        """
        Returns the likelihood of the instance given the class label according to
        the product of feature-specific discrete class conditionals fitted to the training data.
        """
        likelihood = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # likelihood = P(X_1=x_1|Y)*P(X_2=x_2|Y)*...*P(X_n=x_n|Y)
        likelihood = 1.0
        for i, value in enumerate(x):
            default = 1 / (self.n_class_samples + len(self.feature_values[i]))
            likelihood *= self.probabilities.get((i, value), default)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return likelihood
    
    def get_instance_joint_prob(self, x):
        """
        Returns the joint probability of the input instance (x) and the class label.
        """
        joint_prob = None
        ###########################################################################
        # TODO: Implement the function.                                           #
        ###########################################################################
        # P(X,Y) = P(X|Y)*P(Y)
        joint_prob = self.get_prior() * self.get_instance_likelihood(x)
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return joint_prob
