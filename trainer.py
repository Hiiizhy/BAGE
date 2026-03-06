import torch
import numpy as np
import random
import time
from utils import *
import sys
import pdb
from evaluation import evaluate_ranking
from model import Model
import torch.nn as nn
import dgl
from dgl.dataloading import GraphDataLoader
import os

def training(dataLoader, config, device):
    if config.isTrain:
        numUsers = dataLoader.numTrain
        numItems = dataLoader.numItemsTrain
    else:
        numUsers = dataLoader.numTrainVal
        numItems = dataLoader.numItemsTest

    if numUsers % config.batch_size == 0:
        numBatch = numUsers // config.batch_size
    else:
        numBatch = numUsers // config.batch_size + 1

    graphs, diff_graphs, labels, tars = map(list, zip(*dataLoader.TrainValdataTuD))
    print('Number of graphs:', len(graphs))

    wholegraph = dgl.batch(graphs)
    # whole_dg = dgl.batch(diff_graphs)

    # create dataloader for batch training
    dl = GraphDataLoader(dataLoader.TrainValdataTuD,
                                 batch_size=config.batch_size,
                                 collate_fn=collate,
                                 drop_last=False,
                                 shuffle=True)

    in_dim = wholegraph.ndata['feat'].shape[1]

    model = Model(config, numItems, in_dim).to(device)


    if config.opt == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.l2)
    elif config.opt == 'Adagrad':
        optimizer = torch.optim.Adagrad(model.parameters(), lr=config.lr, weight_decay=config.l2)
    elif config.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=0.9)
    elif config.optimizer == 'RMSprop':
        optimizer = torch.optim.RMSprop(model.parameters(), lr=0.01, alpha=0.99, eps=1e-08, weight_decay=0, momentum=0,
                                        centered=False)

    for epoch in range(config.epochs):
        timeEpStr = time.time()
        epochLoss = 0

        # 进入def collate:
        for graph, diff_graph, user_id, tars in dl:
            graph = graph.to(device)
            diff_graph = diff_graph.to(device)

            feat = graph.ndata['feat']
            edge_weight = diff_graph.edata['edge_weight']
            graph_id = graph.ndata['graph_id']

            batchList = user_id
            samples, userhis, itemhis, his, target, offset, lenX, targetList = generateBatchSamples(dataLoader,
                                                                                           batchList,
                                                                                           config,
                                                                                           isEval=0)
            samples = torch.from_numpy(samples).type(torch.LongTensor).to(device)
            userhis = torch.from_numpy(userhis).type(torch.FloatTensor).to(device)
            itemhis = torch.from_numpy(itemhis).type(torch.FloatTensor).to(device)
            his = torch.from_numpy(his).type(torch.FloatTensor).to(device)
            target = torch.from_numpy(target).type(torch.FloatTensor).to(device)
            offset = torch.from_numpy(offset).type(torch.FloatTensor).to(device)

            scores, loss_cl = model.forward(graph, diff_graph, feat, edge_weight, graph_id, samples, offset, userhis, itemhis, his, device)

            loss_main = -(torch.log(scores) * target * config.m +
                        torch.log(1 - scores) * (1 - target) * config.n).sum(-1).mean()

            loss = loss_main + loss_cl

            epochLoss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        epochLoss = epochLoss / float(numBatch)
        timeEpEnd = time.time()

        if epoch % config.evalEpoch == 0:
            timeEvalStar = time.time()
            print("start evaluation")

            recall, ndcg = evaluate_ranking(model, dataLoader, config, device, config.isTrain)

            timeEvalEnd = time.time()

            output_str = "Epoch %d \t recall@5=%.6f, recall@10=%.6f, recall@20=%.6f," \
                         "ndcg@5=%.6f, ndcg@10=%.6f, ndcg@20=%.6f,[%.1f s]" % (
                             epoch + 1, recall[0], recall[1], recall[2], ndcg[0], ndcg[1], ndcg[2],
                             timeEvalEnd - timeEvalStar)

            print("num_epoch: %d, elaspe: %.1f, loss: %.3f" % (epoch + 1, timeEpEnd - timeEpStr, epochLoss))

            print(output_str)

        else:
            print("num_epoch: %d, elaspe: %.1f, loss: %.3f" % (epoch, timeEpEnd - timeEpStr, epochLoss))

        if (epoch + 1) % 10 == 0:
            print('epoch:', epoch)


