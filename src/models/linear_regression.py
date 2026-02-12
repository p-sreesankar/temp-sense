import numpy as np

class LinearRegression():
        def __init__(self, learning_rate=0.01, iterations=20000):
                self.lr = learning_rate
                self.iters = iterations
                self.weights = None
                self.biases = None

        def add_bias(self,X):
                X = np.insert(X, 0, 1, axis=1)
                return X
        def fit(self, X, Y):
                X = self.add_bias(X)
                self.weights = np.zeros(X.shape[1])
                previous_cost = None

                for i in range(self.iters):
                        y_hat = np.dot(X, self.weights)
                        error = y_hat - Y
                        dw = (1/X.shape[0])*np.dot(X.T,error)
                        self.weights -= self.lr*dw
                        if i % 1000 == 0:
                                cost = (1/(2*X.shape[0])) * np.sum(np.square(y_hat - Y))
                                print(f"Iteration {i}: Cost {cost}")
                                if previous_cost:
                                        if ((previous_cost - cost)/previous_cost) < 0.000001:
                                                print("converged")
                                                break
                                previous_cost = cost

        def predict(self, X):
                X = self.add_bias(X)
                prediction = np.dot(X, self.weights)
                return prediction
        
