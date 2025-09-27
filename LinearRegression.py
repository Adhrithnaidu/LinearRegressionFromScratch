import copy, math
import random
from dbm import error

from sklearn.metrics import r2_score
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
import pandas as pd

class LinearRegression:

    def __init__(self):
        self.W = []
        self.b = []

    def sort_data(self, X):
        le = LabelEncoder()
        X['Extracurricular Activities'] = le.fit_transform(X['Extracurricular Activities'])
        return X

    def train_test_split(self, X, y, test_ratio, shuffle=True):
        data_size = len(X)
        indices = list(range(data_size))

        if shuffle:
            random.shuffle(indices)

        test_size = int(data_size * test_ratio)
        test_indices = indices[:test_size]
        train_indices = indices[test_size:]

        X_train = X[train_indices]
        X_test = X[test_indices]
        y_train = y[train_indices]
        y_test = y[test_indices]

        return X_train, X_test, y_train, y_test

    def initialise_params(self,X):
        features = X.shape[1]
        W1 = np.random.randn(features)
        B1 = np.random.randn(1,1)

        return W1,B1

    def compute_cost(self,X,y,w,b):
        m = X.shape[0]
        cost = 0.0
        for i in range(m):
            f_wb_i = np.dot(X[i], w) + b  # (n,)(n,) = scalar (see np.dot)
            cost = cost + (f_wb_i - y[i]) ** 2  # scalar
        cost = cost / (2 * m)  # scalar
        return cost

    def compute_gradients(self,X,y,w,b):
        m,n = X.shape
        dj_dw = np.zeros((n,))
        dj_db = 0.
        for i in range(m):
            err = (np.dot(X[i],w) + b) - y[i]
            for j in range(n):
                dj_dw[j] = dj_dw[j] + err * X[i,j]
            dj_db = dj_db + err
        dj_dw = dj_dw / m
        dj_db = dj_db / m
        return dj_dw, dj_db

    def gradient_descent(self,X,y,w,b,alpha,iterations):
        J_history =[]
        W = w
        B = b

        for i in range(iterations):
            dj_dw,dj_db = self.compute_gradients(X,y,W,B)

            W = W - alpha * dj_dw
            B = B - alpha * dj_db

            if i<10000000:
                J_history.append(self.compute_cost(X, y, W, B))

                # Print cost every at intervals 10 times or as many iterations if < 10
            if i % math.ceil(iterations / 100) == 0:
                print(f"Iteration {i:4d}: Cost {float(J_history[-1]):8.2f}   ")
        self.W = W
        self.b = B

        return W, B, J_history  # return final w,b and J history for graphing

    def predict(self, X):
        """
        Predict target values given input features X.
        """
        return np.dot(X, self.W) + self.b

    def compare_predictions(self, y_test, y_pred):
        """
        Display actual vs predicted values in a table.
        """
        comparison = np.concatenate((y_test.reshape(-1, 1), y_pred.reshape(-1, 1)), axis=1)
        df_comparison = pd.DataFrame(comparison, columns=['Actual', 'Predicted'])
        print(df_comparison.head(10))
        return df_comparison

    def evaluate_performance(self, y_test, y_pred):
        """
        Calculate and print MSE and R² score.
        """
        r2 = r2_score(y_test, y_pred)
        print(f"R² Score: {r2:.4f}")
        return  r2

    def plot_actual_vs_predicted(self, y_test, y_pred):
        """
        Plot actual vs predicted values.
        """
        plt.scatter(y_test, y_pred)
        plt.xlabel("Actual Values")
        plt.ylabel("Predicted Values")
        plt.title("Actual vs Predicted")
        plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--')
        plt.show()
