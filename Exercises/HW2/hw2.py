###### Your ID ######
# ID1: 212214316
# ID2: 211544960
#####################

import numpy as np


def calc_gini(data):
    """
    Calculate gini impurity measure of a dataset.
 
    Input:
    - data: any dataset where the last column holds the labels.
 
    Returns:
    - gini: The gini impurity value.
    """
    gini = 0.0
    
    # numpy handling
    dataset = np.array(data)
    labels = dataset[:, -1]
    sample_size = len(labels)

    # Checks if database is empty
    if sample_size == 0:
        return 0.0
    
    # Calculating probabilites
    _ , count = np.unique(labels, return_counts=True)
    p = count / sample_size
    
    # Gini formula
    gini = 1.0 - np.sum(p ** 2)

    return gini

def calc_entropy(data):
    """
    Calculate the entropy of a dataset.

    Input:
    - data: any dataset where the last column holds the labels.

    Returns:
    - entropy: The entropy value.
    """
    entropy = 0.0
    
    # Identical to calc_gini except the last two rows
    dataset = np.array(data)
    labels = dataset[:, -1]
    sample_size = len(labels)

    if sample_size == 0:
        return 0.0
    
    _ , count = np.unique(labels, return_counts=True)
    p = count / sample_size
    
    # entropy formula
    entropy = -np.sum(p * np.log2(p))

    return entropy

class DecisionNode:

    
    def __init__(self, data, impurity_func, feature=-1, depth=0, max_depth=1000, gain_ratio=False):
        
        self.data = data # the data instances associated with the node
        self.terminal = False # True iff node is a leaf
        self.feature = feature # column index of feature/attribute used for splitting the node
        self.pred = self.calc_node_pred() # the class prediction associated with the node
        self.depth = depth # the depth of the node
        self.children = [] # the children of the node (array of DecisionNode objects)
        self.children_values = [] # the value associated with each child for the feature used for splitting the node
        self.max_depth = max_depth # the maximum allowed depth of the tree
        self.impurity_func = impurity_func # the impurity function to use for measuring goodness of a split
        self.gain_ratio = gain_ratio # True iff GainRatio is used to score features
    
    def calc_node_pred(self):
        """
        Calculate the node's prediction.

        If two classes have identical frequency, the class with the lowest index is the winner.


        Returns:
        - pred: the prediction of the node
        """
        pred = None
        
        # numpy handling
        dataset = np.array(self.data)
        labels = dataset[:, -1]
        
        # calculate occurrences for each label
        unique_labels, count = np.unique(labels, return_counts=True)

        # identify and return label with max count
        max_count = np.max(count)
        candidates = np.where(count == max_count)[0]
        
        pred = unique_labels[candidates[0]]
        return pred
        
    def add_child(self, node, val):
        """
        Adds a child node to self.children and updates self.children_values

        This function has no return value
        """
        # append the node and value instance to the children and values list
        self.children.append(node)
        self.children_values.append(val)
    
    def goodness_of_split(self, feature):
        """
        Calculate the goodness of split of a dataset given a feature and impurity function.

        Input:
        - feature: the feature index the split is being evaluated according to.

        Returns:
        - goodness: the goodness of split
        - groups: a dictionary holding the data after splitting 
                  according to the feature values.
        """
        goodness = 0
        groups = {} # groups[feature_value] = data_subset
        
        # load and handle early break if missing data
        data = np.array(self.data)
        if data.shape[0] == 0 :
            return 0, groups
        
        # calculate impurity of the parent node
        parent_impurity = self.impurity_func(data)
        
        # group into subsets based on distinct values of the candidate feature
        for value in np.unique(data[:,feature]) :
            groups[value] = data[data[:,feature] == value]
        
        weighted_impurity = 0.0
        split_info = 0.0
        
        # evaluate child impurity, accumulating the weighted sum
        for subset in groups.values():
            weight = subset.shape[0] / data.shape[0]
            weighted_impurity += self.impurity_func(subset) * weight
            
            # if GR is used, calculate the split info term
            if self.gain_ratio and weight != 0:
                split_info -= weight * np.log2(weight)

        goodness = parent_impurity - weighted_impurity
        
        # adjust with split info if applicable
        if self.gain_ratio and split_info != 0:
            goodness /= split_info
        
        return goodness, groups
    
    def split(self):
        """
        Splits the current node according to the self.impurity_func. This function finds
        the best feature to split according to and creates the corresponding children.
        This function should support depth pruning according to self.max_depth.

        If two features have identical goodness-of-split, the better feature is the attribute with the lowest index. 

        This function has no return value
        """
        data = np.array(self.data)
        
        # no data to check handling
        if data.shape[0] == 0:
            self.terminal = True
            return
            
        # stop in max depth
        if self.depth >= self.max_depth:
            self.terminal = True
            return
            
        # stop splitting if all labels are effectively the same
        labels = data[:,-1]
        if np.all(labels == labels[0]) :
            self.terminal = True
            return
        
        num_features = data.shape[1]-1
        best_goodness = 0
        best_feature = None
        best_groups = None

        # check all features for finding the highest split goodness
        for feature in range(num_features):
            goodness, groups = self.goodness_of_split(feature)
            
            if goodness > best_goodness:
                best_goodness = goodness
                best_feature = feature
                best_groups = groups

        if best_feature is None or best_goodness == 0 or not best_groups:
            self.terminal = True
            return
        
        self.feature = best_feature
        for val, subset in best_groups.items():
            child_node = DecisionNode(subset, self.impurity_func, depth=self.depth + 1, max_depth=self.max_depth, gain_ratio=self.gain_ratio)
            self.add_child(child_node, val)
            child_node.split()

                    
class DecisionTree:
    def __init__(self, data, impurity_func, feature=-1, max_depth=1000, gain_ratio=False):
        self.data = data # the training data used to construct the tree
        self.root = None # the root node of the tree
        self.max_depth = max_depth # the maximum allowed depth of the tree
        self.impurity_func = impurity_func # the impurity function to be used in the tree
        self.gain_ratio = gain_ratio
        # feature is kept for backward-compatible constructor signature.
        
    def depth(self):
        return self.root.depth

    def build_tree(self):
        """
        Build a tree using the given impurity measure and training dataset. 
        You are required to fully grow the tree until all leaves are pure 
        or the goodness of split is 0, or until max_depth is reached.

        This function has no return value
        """
        # initialize the root then split recursicely
        self.root = DecisionNode(
            self.data,
            self.impurity_func,
            max_depth=self.max_depth,
            gain_ratio=self.gain_ratio)
        
        self.root.split()
        

    def predict(self, instance):
        """
        Predict a given instance
     
        Input:
        - instance: a row vector from the dataset. Note that the last element 
                    of this vector is the label of the instance.
     
        Output: the prediction of the instance.
        """
        # Check if self is empty
        if self.root is None:
            return None
        
        node = self.root
        
        # traverse the tree as long as we're not at a terminal leaf node
        while node is not None and not node.terminal:
            feature = node.feature
            
            # check feature index is valid for the instance
            if feature < 0 or feature >= instance.shape[0] - 1:
                break

            next_node = None
            value = instance[feature]
            
            # search among the child branches to find the matching feature value
            for child, val in zip(node.children, node.children_values):
                if val == value:
                    next_node = child
                    break
            
            if next_node is None:
                break

            node = next_node

        return node.pred


    def calc_accuracy(self, dataset):
        """
        Calculate the accuracy of the tree on a given dataset.
     
        Input:
        - dataset: the dataset on which the accuracy is evaluated
     
        Output: the accuracy of the decision tree on the given dataset as a fraction in [0, 1].
        """
        dataset = np.array(dataset)
        if dataset.shape[0] == 0:
            return 0.0
            
        # get individual predictions for each test instance 
        predictions = np.array([self.predict(instance) for instance in dataset])
        
        # extract labels for accuracy comparison
        labels = dataset[:, -1]
        
        # return the exact fractions of correct classification matches
        return np.mean(predictions == labels)        

def depth_pruning(X_train, X_validation):
    """
    Calculate the training and validation accuracies for different depths
    using entropy impurity with gain_ratio=True.

    Input:
    - X_train: the training data where the last column holds the labels
    - X_validation: the validation data where the last column holds the labels
 
    Output: the training and validation accuracies per max depth
    """
    training = []
    validation  = []

    #Loop over required depths
    for max_depth in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
        tree = DecisionTree(X_train, calc_entropy, max_depth=max_depth, gain_ratio=True)
        tree.build_tree()

        # calculate accuracy on training set to track under/overfitting trends
        train_acc = tree.calc_accuracy(X_train)
        training.append(train_acc)

        # calculate accuracy on validation split
        validation_acc = tree.calc_accuracy(X_validation)
        validation.append(validation_acc)
            
    return training, validation


def cross_validate_depth(X_train, num_folds=5):
    """
    Use k-fold cross-validation to find the optimal max_depth for a decision tree.
    If two or more depths have identical CV accuracy, the winner is the smallest depth.

    The data should be split into num_folds consecutive folds. For each fold, train
    a tree on the remaining folds and evaluate on the held-out fold. Use the best
    Use entropy impurity with gain_ratio=True.

    Input:
    - X_train: the training data where the last column holds the labels
    - num_folds: number of folds for k-fold cross-validation

    Output:
    - best_depth: the max_depth value (from 1 to 10) with the highest CV accuracy
    - cv_acc: a list of mean CV accuracies, one per max_depth in [1, 2, ..., 10]
    """
    best_depth = None
    cv_acc = []
    
    # cases where no training data is supplied
    if X_train is None or X_train.shape[0] == 0:
        return best_depth, [0.0] * 10

    n = X_train.shape[0]
    folds = []
    start = 0

    for i in range(num_folds):
        # distribute elements
        end = start + n // num_folds
        if i < n % num_folds:
            end += 1

        folds.append(X_train[start:end])
        start = end

    all_val_accs = []
    
    # perform cross-validation iterations covering all splits as validation/holdouts
    for i in range(num_folds):
        X_val_cv = folds[i]
        
        # accumulate training splits by picking all folds except the one withheld
        X_train_list = []
        for j in range(num_folds):
            if j != i:
                X_train_list.extend(folds[j].tolist())
        
        # combine the selected folds tightly into a new array for training
        X_train_cv = np.array(X_train_list)
        
        # call depth_pruning to figure out validation metrics
        _, val_accs = depth_pruning(X_train_cv, X_val_cv)
        all_val_accs.append(val_accs)
        
    # calculate average over the columns (per each evaluated depth layer)
    cv_acc = np.mean(all_val_accs, axis=0).tolist()
    
    # pick the tree depth with the highest cv_acc
    best_depth = cv_acc.index(max(cv_acc)) + 1

    return best_depth, cv_acc


def build_best_tree(X_train, X_test, num_folds=5):
    """
    Use cross-validation to select the optimal tree depth, then train
    a decision tree on the full training set with that depth.
    Return the tree and its training and test accuracy. 

    Input:
    - X_train: the training data where the last column holds the labels
    - X_test:  the test data where the last column holds the labels
    - num_folds: number of folds for k-fold cross-validation

    Output:
    - final_tree: a DecisionTree trained on X_train with the CV-selected depth
    - best_depth: the selected max_depth
    - train_acc: training accuracy of the final tree
    - test_acc:  test accuracy of the final tree
    """
    final_tree = None
    best_depth = None
    train_acc = 0
    test_acc = 0

    # obtain the optimal depth based on cross_validate_depth(), then build tree based on it
    best_depth, _ = cross_validate_depth(X_train, num_folds)
    
    final_tree = DecisionTree(X_train, calc_entropy, max_depth=best_depth, gain_ratio=True)
    final_tree.build_tree()
    
    # check the final tree's test_accuracy and train_accuracy
    train_acc = final_tree.calc_accuracy(X_train)
    test_acc = final_tree.calc_accuracy(X_test)

    return final_tree, best_depth, train_acc, test_acc
