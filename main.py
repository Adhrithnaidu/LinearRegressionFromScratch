from LinearRegression import LinearRegression
import pandas as pd
import numpy as np

data = pd.read_csv("Student_Performance.csv")
X_matrix = data.iloc[:, :-1]
Y_vector = data.iloc[:, -1]

regressor = LinearRegression()
X_mod_mat = regressor.sort_data(X_matrix)

X_mod_mat = X_mod_mat.to_numpy()
Y_vector = Y_vector.to_numpy()

test_ratio = 0.2
shuffle = True

X_train, X_test, y_train, y_test = regressor.train_test_split(X_mod_mat, Y_vector, test_ratio, shuffle)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

W1, b = regressor.initialise_params(X_train)

alpha = 0.001
iterations = 5000

final_W, final_b, J_history = regressor.gradient_descent(X_train, y_train, W1, b, alpha, iterations)


y_pred = regressor.predict(X_test)

compared_values = regressor.compare_predictions(y_test,y_pred)
accuracy = regressor.evaluate_performance(y_test, y_pred)
graph = regressor.plot_actual_vs_predicted(y_test, y_pred)


print(graph)
