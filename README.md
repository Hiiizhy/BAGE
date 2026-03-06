# BAGE

This repository contains Pytorch implementation of [BAGE](https://ieeexplore.ieee.org/abstract/document/11301763):

> BAGE constructs dual graphs—transition and exploratory—to model global item relationships and structural contexts, overcoming the information scarcity and transition-pattern neglect inherent in traditional basket recommendation. Additionally, BAGE integrates behavior-aware representation learning with contrastive cross-information modules, enabling the capture of multifaceted user preferences across diverse item dependencies and facilitating a more comprehensive interest analysis.

## Dataset

- TaFeng：https://www.kaggle.com/datasets/chiranjivdas09/ta-feng-grocery-dataset

- Dunnhumby：https://www.dunnhumby.com/source-files/

- Instacart：https://www.kaggle.com/c/instacart-market-basket-analysis

## Environments  

- torch 2.4.0+cuda 121.
- python 3.8.13.
- numpy 1.23.4.
- scipy 1.9.3.
- scikit-learn 1.1.3.
- dgl 2.4.0+cu121

We suggest you create a new environment: `conda create -n BAGE python=3.8`

## Running the code

```python
$ python main.py --dataset TaFeng --lr 0.001 --l2 0.01 --nusers 7999 --nitems 10826 --maxlen 86 --n_layers 5 --num_blocks 2 --num_heads 1 --batch_size 100 --dim 32
$ python main.py --dataset Dunnhumby --lr 0.001 --l2 0.01 --nusers 5632 --nitems 8332 --maxlen 410 --n_layers 5 --num_blocks 2 --num_heads 1 --batch_size 100 --dim 32
$ python main.py --2dataset Instacart --lr 0.001 --l2 0.01 --nusers 4787 --nitems 34358 --maxlen 100 --n_layers 5 --num_blocks 2 --num_heads 1 --batch_size 100 --dim 32
```

## Reference

```
@article{deng2025behavior,
  title={Behavior-Aware Global-Enhanced Neural Modeling for Sequential Set Recommendation},
  author={Deng, Zhiying and Liu, Wei and Li, Jianjun and Guo, Zhiqiang and Chen, Qian and Zhao, Juan},
  journal={IEEE Transactions on Artificial Intelligence},
  year={2025},
  publisher={IEEE}
}
```

