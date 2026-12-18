Character-Level MLP for Name Generation
=======================================

bigram_with_mlp.ipynb trains a multilayer perceptron (MLP) in PyTorch to
predict the next character of a name from the previous three characters.
The training data is bundled in inames.txt, with one name per line.

Run the notebook
----------------

From the repository root, run these commands in a Python 3 environment:

    python -m pip install jupyterlab torch matplotlib
    mkdir -p bigram_with_mlp/data
    cp inames.txt bigram_with_mlp/data/inames.txt
    python -m jupyterlab bigram_with_mlp.ipynb

Use the notebook's Python 3 kernel and run the code cells in order. Skip
the wget cell when using the bundled data. Also skip the standalone
manual loss example that starts with `loss = -prob[torch.arange(32), Y]`.
It uses 32 row indices with targets from the full dataset. The training
loop computes cross-entropy with F.cross_entropy.

How it works
------------

1. The notebook maps a-z to integer IDs and reserves ID 0 for a period
   (.). Each name starts with a context of three periods. For example,
   "ada" yields ... -> a, ..a -> d, .ad -> a, and ada -> .
2. It shuffles and splits the names into 80% training, 10% validation,
   and 10% test sets before building examples for each split.
3. The trained model looks up three 10-dimensional embeddings in C and
   concatenates them into 30 features. A 200-unit tanh hidden layer
   feeds an output layer with 27 logits, one for each character ID.
4. Training uses 200,000 minibatches of 32 examples. The learning rate
   is 0.1 for the first 100,000 updates and 0.01 for the rest.
5. The notebook plots the training curve, reports cross-entropy for all
   three splits, and samples 30 names. Each sample starts with an empty
   context padded with periods and ends when the model samples a period.
