import numpy as np 
import pandas as pd 
from sklearn.neural_network import MLPRegressor

x = np.array([1, 2, 3, 4, 5])

def encoding_function(data):
    df = pd.DataFrame(data, columns=['Numbers'])
    df['Squared'] = df['Numbers'] ** 2
    return df

result = encoding_function(x)

def positional_encoding(data):
    positions = np.arange(len(data)).reshape(-1, 1)
    encoded = data + positions
    return encoded
pos_encoded_result = positional_encoding(x)

#Self_attention mechanism
w_q = np.random.rand(5, 5)
w_k = np.random.rand(5, 5)
w_v = np.random.rand(5, 5)


def self_attention(data):
    Q = np.dot(data.reshape(1, -1), w_q)
    K = np.dot(data.reshape(1, -1), w_k)
    V = np.dot(data.reshape(1, -1), w_v)
    
    scores = np.dot(Q, K.T) / np.sqrt(K.shape[1])
    weights = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
    output = np.dot(weights, V)
    return output

self_attended_result = self_attention(x)



z  = x + self_attention(x).flatten()

def layer_normalization(data):
    mean = np.mean(data)
    std = np.std(data)
    normalized = (data - mean) / (std + 1e-6)
    return normalized

layer_norm_result = layer_normalization(z)

def feedforward_network(data):
    mlp = MLPRegressor(hidden_layer_sizes=(10, 10), max_iter=500)
    X_train = np.arange(len(data)).reshape(-1, 1)
    y_train = data
    mlp.fit(X_train, y_train)
    output = mlp.predict(X_train)
    return output

ffn_result = feedforward_network(layer_norm_result)

w_out = np.random.rand(5, 5)
def output_layer(data):
    output = np.dot(data.reshape(1, -1), w_out)
    return output

final_output = output_layer(ffn_result)

def logit_softmax(data):
    exps = np.exp(data - np.max(data))
    softmax = exps / np.sum(exps)
    return softmax

final_output1 = logit_softmax(final_output)

m = np.max(final_output1)

print("Final Output:", m)




