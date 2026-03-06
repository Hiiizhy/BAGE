import torch
import numpy as np
import argparse
import logging
from trainer import training
from data_loader import dataLoader
import os


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str,  default='BAGE')
    parser.add_argument('--dataset', type=str, default='TaFeng')
    parser.add_argument('--lr', type=float, default=1e-2) 
    parser.add_argument('--l2', type=float, default=1e-3)
    parser.add_argument('--batch_size', type=int, default=100)
    parser.add_argument('--opt', type=str, default='Adam')
    parser.add_argument('--dim', type=int, default=32)
    parser.add_argument('--isTrain', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--evalEpoch', type=int, default=1)
    parser.add_argument('--m', type=float, default=1)
    parser.add_argument('--n', type=float, default=0.002)
    parser.add_argument('--testOrder', type=int, default=1)
    parser.add_argument('--nitems', type=int, default=10826)
    parser.add_argument('--nusers', type=int, default=7999)
    parser.add_argument('--maxlen', type=int, default=86)
    parser.add_argument('--n_layers', type=int, default=5, help='Number of GNN layers.')
    parser.add_argument('--num_blocks', type=int, default=2)
    parser.add_argument('--num_heads', type=int, default=1)
    parser.add_argument('--alpha', type=float, default=0.2)
    config = parser.parse_args()
    config.device = device

    print(config)

    dataset = dataLoader(config)
    if config.isTrain:
        config.padIdx = dataset.numItemsTrain
    else:
        config.padIdx = dataset.numItemsTest
    
    print('start training')
    training(dataset, config, device)
