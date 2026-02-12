from . import ingestion

data = ingestion.load_data()

def split_data(data):

        y_train = data[:int(0.8*data.shape[0]), 0]
        x_train = data[:int(0.8*data.shape[0]), 1:]

        y_test = data[:int(data.shape[0] - 0.8*data.shape[0]), 0]
        x_test = data[:int(data.shape[0] - 0.8*data.shape[0]), 1:]
        print("Successfully loaded training and testing data data")
        return y_train,x_train,y_test,x_test