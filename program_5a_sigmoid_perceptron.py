# Program 5a: Sigmoid activation in a perceptron (AND and NAND gates)
import numpy as np

def perceptron(weight, bias, x):
    model = np.add(np.dot(x, weight), bias)
    logit = 1 / (1 + np.exp(-model))      # sigmoid
    return np.round(logit)

def compute(logictype, weightdict, dataset):
    weights = np.array([weightdict[logictype][w]
                        for w in weightdict[logictype].keys()])
    output = np.array([perceptron(weights, weightdict['bias'][logictype], val)
                       for val in dataset])
    print(logictype)
    return logictype, output

def template(dataset, name, data):
    print("Logic Function: {}".format(name[6:].upper()))
    print("X0\tX1\tX2\tY")
    to_print = ["{1}\t{2}\t{3}\t{0}".format(output, *datas)
                for datas, output in zip(dataset, data)]
    for i in to_print:
        print(i)

def main():
    logic = {
        'logic_and':  {'w0': -0.1, 'w1': 0.2,  'w2': 0.2},
        'logic_nand': {'w0': 0.6,  'w1': -0.8, 'w2': -0.8},
        'bias': {'logic_and': -0.2, 'logic_nand': 0.3}
    }
    dataset = np.array([[1, 0, 0],
                        [1, 0, 1],
                        [1, 1, 0],
                        [1, 1, 1]])

    logic_and = compute('logic_and', logic, dataset)
    logic_nand = compute('logic_nand', logic, dataset)

    for gate in [logic_and, logic_nand]:
        template(dataset, *gate)

if __name__ == '__main__':
    main()
