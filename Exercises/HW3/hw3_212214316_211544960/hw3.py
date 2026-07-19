###### Your ID ######
# ID1: 212214316
# ID2: 211544960
#####################
import numpy as np

def add_bias_term(X):
    """
    Add a bias term to each sample of the input data.
    """

    # Adds a bias column
    n = X.shape[0]
    return np.hstack((X, np.ones((n, 1))))

class LogisticRegressionGD():
    """
    Logistic Regression Classifier.

    Fields:
    -------
    w_ : array-like, shape = [n_features]
      Weights vector, where n_features is the number of features.
    learning_rate : float
      Learning rate (between 0.0 and 1.0)
    max_iter : int
      Maximum number of iterations for gradient descent
    eps : float
      Minimum BCE loss reduction from previous iteration to declare convergence.
    random_state : int
      Random number generator seed for random weight
      initialization.
    loss_history_ : list of float or None
      BCE loss after each gradient-descent iteration; set by ``fit``.
    """
    
    def __init__(self, learning_rate=0.0001, max_iter=10000, eps=0.000001, random_state=1):
       
        # Initialize the weights vector with small random values
        self.random_state = random_state
        self.w_ = np.nan
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.eps = eps
        self.class_names = None
        self.loss_history_ = None


    def predict_proba(self, X):
        """
        Return the predicted probabilities for the positive class (label 1) to all samples in X

        Parameters
        ----------
        X : {array-like}, shape = [n_samples, n_features]
          Instance vectors, where n_samples is the number of samples and
          n_features is the number of features.

        Returns
        -------
        y_pred_prob : array-like, shape = [n_samples]
          Predicted probabilities (for class 1) for all the instances
        """

        # Using the logistic function
        class_1_prob = np.nan * np.ones(X.shape[0])
        assert X.shape[1] == self.w_.shape[0]
        class_1_prob = 1 / (1 + np.exp(-X.dot(self.w_)))
        return class_1_prob
        

    def predict(self, X, threshold=0.5):
        """
        Return the predicted class label according to the threshold

        Parameters
        ----------
        X : {array-like}, shape = [n_samples, n_features]
          Instance vectors, where n_samples is the number of samples and
          n_features is the number of features.
        threshold : float, optional
          Threshold for the predicted class label.
        
        Returns
        -------
        y_pred : array-like, shape = [n_samples]
          Predicted class labels for all the instances; must use the **same type and value** as in ``y_true`` passed to ``fit``.
        """
        y_pred = np.nan * np.ones(X.shape[0])
        assert X.shape[1] == self.w_.shape[0]
        class_1_prob = self.predict_proba(X)

        # Assign labels based on threshold
        for i in range(X.shape[0]):
            if class_1_prob[i] >= threshold:
                y_pred[i] = self.class_names[1]
            else:
                y_pred[i] = self.class_names[0]
        return y_pred

    
    def BCE_loss(self, X, y):
        """
        Calculate the BCE loss (not needed for training)

        Parameters
        ----------
        X : {array-like}, shape = [n_samples, n_features]
          Instance vectors, where n_samples is the number of samples and
          n_features is the number of features.
        y : array-like, shape = [n_samples]
          Class labels. 

        Returns
        -------
        BCE_loss : float
          The BCE loss.
          Make sure to normalize the BCE loss by the number of samples.
        """

        y_01 = np.where(y == self.class_names[0], 0, 1) # represents the class 0/1 labels
        loss = None

        y_pred_prob = self.predict_proba(X)
        # Assign the predicted probability for the actual true class
        for i in range(X.shape[0]):
            if y_01[i] == 1:
                true_class_prob = y_pred_prob[i]
            else:
                true_class_prob = 1 - y_pred_prob[i]
        
        # Sum the negative loss of all samples
        loss = -np.mean(np.log(true_class_prob))
        
        return loss


    def fit(self, X, y):
        """ 
        Fit training data by minimizing the BCE loss using gradient descent.
        Updates the weight vector (field of the object) in each iteration using gradient descent.
        The gradient should correspond to the BCE loss.
        Stop the function when the difference between the previous BCE loss and the current is less than eps
        or when you reach max_iter.
        Record the BCE loss after each iteration in self.loss_history_ (similar to scikit-learn estimators).
        Note that this is the function that maps the class labels in y to {0,1}.

        Parameters
        ----------
        X : {array-like}, shape = [n_samples, n_features]
          Training vectors, where n_samples is the number of samples and
          n_features is the number of features.
        y : array-like, shape = [n_samples]
          Class labels.

        """

        # Initial weights are set in constructor
        self.loss_history_ = []

        # map classes to 0,1 
        self.class_names = np.unique(y)
        y_01 = np.where(y == self.class_names[0], 0, 1)
        np.random.seed(self.random_state)
        self.w_ = 1e-6 * np.random.randn(X.shape[1])

        for i in range(self.max_iter):
            # Calculate BCE loss and append to history
            loss = self.BCE_loss(X, y)
            self.loss_history_.append(loss)
            
            # Check convergence
            if self.eps is not None and i > 0:
                if abs(self.loss_history_[-2] - self.loss_history_[-1]) < self.eps:
                    break
                    
            # Calculate probabilities for the positive class then calculate the gradient and update weights
            y_pred_prob = self.predict_proba(X)
            gradient = X.T.dot(y_pred_prob - y_01) / X.shape[0]            
            self.w_ -= self.learning_rate * gradient

        return self
                


class LogisticRegressionGD_MB(LogisticRegressionGD):
    """
    Logistic Regression Classifier with mini-batch gradient descent.
    """
    def __init__(self, learning_rate=0.0001, eps=0.000001, random_state=1, batch_size=32, num_epochs=100):
        INF = np.inf
        super().__init__(learning_rate, max_iter=INF, eps=eps, random_state=random_state)
        self.batch_size = batch_size
        self.num_epochs = num_epochs

    def fit(self, X, y, num_epochs=None, batch_size=None):
        """ 
        Fit training data by minimizing the BCE loss using mini-batch gradient descent.

        Parameters
        ----------
        X : {array-like}, shape = [n_samples, n_features]
          Training vectors, where n_samples is the number of samples and
          n_features is the number of features.
        y : array-like, shape = [n_samples]
          Class labels.
        num_epochs : int, optional
          The number of epochs to train the model. If None, use ``self.num_epochs``.
        batch_size : int, optional
          The number of samples in each mini-batch. If None, use ``self.batch_size``.
        """
        if num_epochs is None:
            num_epochs = self.num_epochs
        if batch_size is None:
            batch_size = self.batch_size

        # make sure to use 0,1 labels:
        self.class_names = np.unique(y)
        y_01 = np.where(y == self.class_names[0], 0, 1)
        np.random.seed(self.random_state)
        self.w_ = 1e-6 * np.random.randn(X.shape[1])

        self.loss_history_ = []

        def shuffle_data(X, y, y_01):
          # usage: X_shuffled, y_shuffled, y_01_shuffled = shuffle_data(X, y, y_01)
            permutation = np.random.permutation(X.shape[0])
            X_shuffled = X[permutation]
            y_shuffled = y[permutation]
            y_01_shuffled = y_01[permutation]
            return X_shuffled, y_shuffled, y_01_shuffled

        for epoch in range(num_epochs):
            X_shuffled, y_shuffled, y_01_shuffled = shuffle_data(X, y, y_01)

            for i in range(0, X.shape[0], batch_size):
                X_batch = X_shuffled[i:i + batch_size]
                y_batch_01 = y_01_shuffled[i:i + batch_size]

                # Calculate probabilities for positive class then calculate the gradient and update weights
                y_pred_prob = self.predict_proba(X_batch)
                gradient = X_batch.T.dot(y_pred_prob - y_batch_01) / X_batch.shape[0]
                self.w_ -= self.learning_rate * gradient

            # Calculate BCE loss for dataset at the end of each epoch and append to history
            loss = self.BCE_loss(X, y)
            self.loss_history_.append(loss)    
      
def calc_metrics(y_true, y_pred, positive_class):
    """
    Calculate the metrics for the LogisticRegression classifier.
    Parameters
    ----------
    y_true : {array-like}, shape = [n_samples]
           True class labels for samples in dataset
    y_pred : {array-like}, shape = [n_samples]
           Predicted class labels for samples in dataset
    positive_class : the class label to consider as positve 
           (the other label will be considered as negative)
           Must use the **same type and value** as in ``y_true``
    Returns
    -------
    metric_dict : a dictionary with metric names and values
    """

    metric_dict = dict(tp=None, fp=None, tn=None, fn=None, tpr=None, fpr=None,
                       tnr=None, fnr=None, accuracy=None, precision=None, risk=None, f1=None)
    # Calculate the metrics
    
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    # Calculate prediction rates of each category
    metric_dict['tp'] = int(np.sum((y_true == positive_class) & (y_pred == positive_class)))
    metric_dict['fp'] = int(np.sum((y_true != positive_class) & (y_pred == positive_class)))
    metric_dict['tn'] = int(np.sum((y_true != positive_class) & (y_pred != positive_class)))
    metric_dict['fn'] = int(np.sum((y_true == positive_class) & (y_pred != positive_class)))
    
    # Calculate the rates needed for KPIs
    metric_dict['tpr'] = metric_dict['tp'] / (metric_dict['tp'] + metric_dict['fn']) if (metric_dict['tp'] + metric_dict['fn']) > 0 else 0.0
    metric_dict['fpr'] = metric_dict['fp'] / (metric_dict['fp'] + metric_dict['tn']) if (metric_dict['fp'] + metric_dict['tn']) > 0 else 0.0
    metric_dict['tnr'] = metric_dict['tn'] / (metric_dict['tn'] + metric_dict['fp']) if (metric_dict['tn'] + metric_dict['fp']) > 0 else 0.0
    metric_dict['fnr'] = metric_dict['fn'] / (metric_dict['fn'] + metric_dict['tp']) if (metric_dict['fn'] + metric_dict['tp']) > 0 else 0.0
    
    # Calculate KPIs
    total = metric_dict['tp'] + metric_dict['tn'] + metric_dict['fp'] + metric_dict['fn']
    metric_dict['accuracy'] = (metric_dict['tp'] + metric_dict['tn']) / total if total > 0 else 0.0
    metric_dict['precision'] = metric_dict['tp'] / (metric_dict['tp'] + metric_dict['fp']) if (metric_dict['tp'] + metric_dict['fp']) > 0 else 0.0
    metric_dict['risk'] = (metric_dict['fp'] + metric_dict['fn']) / total if total > 0 else 0.0
    metric_dict['f1'] = 2 * metric_dict['precision'] * metric_dict['tpr'] / (metric_dict['precision'] + metric_dict['tpr']) if (metric_dict['precision'] + metric_dict['tpr']) > 0 else 0.0
    
    return metric_dict


def fpr_tpr_per_threshold(y_true, positive_class_probs, positive_class):
    """
    Calculate FPR and TPR of a given classifier for different thresholds

    Parameters
    ----------
    y_true : {array-like}, shape = [n_samples]
           True class labels for samples in dataset
    positive_class_probs : {array-like}, shape = [n_samples]
           Predicted probabilities for the positive class for samples in dataset
    positive_class : the class label to consider as positve 
           (the other label will be considered as negative)
           Must use the **same type and value** as in ``y_true``

    We say that sample i is predicted as positive under threshold t if:
      positive_class_probs[i] >= t 
    """
    fpr = []
    tpr = []
    # consider thresholds from 0 to 1 with step 0.01
    prob_thresholds = np.arange(0, 1, 0.01)
    y_true = np.asarray(y_true)
    if not np.any(y_true == positive_class):
        raise ValueError(
            "No entry in y_true equals positive_class under ==. "
            "Match types: use e.g. positive_class=8 for integer labels or positive_class='8' for strings."
        )
    if np.all(y_true == positive_class):
        raise ValueError(
            "All labels equal positive_class; ROC needs both positive and negative samples."
        )
    y_true_binary = np.where(y_true == positive_class, 1, 0)
    
    # Iterate over thresholds and calculate binary predictions then compute FPR and TPR for each of them
    for t in prob_thresholds:
        y_pred_binary = np.where(positive_class_probs >= t, 1, 0)
        metrics = calc_metrics(y_true_binary, y_pred_binary, positive_class=1)
        fpr.append(metrics['fpr'])
        tpr.append(metrics['tpr'])

    return fpr, tpr


class OneVsAllClassifier:
    """
    One-vs-all multi-class classifier.

    This classifier receives a binary classifier class and trains one binary
    classifier per class. The classifier for class c is trained to distinguish
    class c from all other classes.

    Fields:
    -------
    binary_classifier_class : class
      The binary classifier class to instantiate for each one-vs-all problem.
      The class must implement fit and predict_proba.
    binary_classifier_kwargs : dict
      Keyword arguments passed to each binary classifier constructor.
    classes_ : array-like, shape = [n_classes]
      Sorted class labels seen during fit.
    classifiers_ : list
      The fitted binary classifiers, one per class in classes_.
    """

    def __init__(self, binary_classifier_class=LogisticRegressionGD_MB, **binary_classifier_kwargs):
        self.binary_classifier_class = binary_classifier_class
        self.binary_classifier_kwargs = binary_classifier_kwargs
        self.classes_ = None
        self.classifiers_ = []

    def fit(self, X, y):
        """
        Fit one binary classifier per class.

        Parameters
        ----------
        X : {array-like}, shape = [n_samples, n_features]
          Training vectors.
        y : array-like, shape = [n_samples]
          Multi-class labels.
        """
        self.classes_ = np.unique(y)
        self.classifiers_ = []

        for i in self.classes_:
            # Create binary labels for class i vs all
            binary_y = np.where(y == i, 1, 0)

            # Train a binary classifier for class i vs all then append to classifiers list
            classifier = self.binary_classifier_class(**self.binary_classifier_kwargs) 
            classifier.fit(X, binary_y)

            self.classifiers_.append(classifier)
        return self

    def predict_proba(self, X):
        """
        Return one-vs-all positive-class scores for every class.

        Parameters
        ----------
        X : {array-like}, shape = [n_samples, n_features]
          Instance vectors.

        Returns
        -------
        scores : array-like, shape = [n_samples, n_classes]
          scores[i, j] is the positive-class probability predicted by the
          classifier trained for classes_[j].
        """
        scores = np.nan * np.ones((X.shape[0], len(self.classes_)))

        # Predict probability for each class and store in scores array
        for j, classifier in enumerate(self.classifiers_):
            scores[:, j] = classifier.predict_proba(X)
        return scores

    def predict(self, X):
        """
        Return the class with the largest one-vs-all score for each sample.

        Parameters
        ----------
        X : {array-like}, shape = [n_samples, n_features]
          Instance vectors.
        """
        y_pred = np.nan * np.ones(X.shape[0])

        # Check highest probability class and assign label accordingly
        max_indices = np.argmax(self.predict_proba(X), axis=1)
        y_pred = self.classes_[max_indices]

        return y_pred
