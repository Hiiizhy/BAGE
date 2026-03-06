import torch
import numpy as np
import math
from utils import *
import torch.nn as nn
from dgl.dataloading import GraphDataLoader

def evaluate_ranking(model, dataLoader, config, device, isTrain):

    # create dataloader for batch TestdataTuD
    dl = GraphDataLoader(dataLoader.TestdataTuD,
                                 batch_size=config.batch_size,
                                 collate_fn=collate,
                                 drop_last=False,
                                 shuffle=True)

    Recall = []
    NDCG = []
    batch = -1

    for graph, diff_graph, user_id, tars in dl:
        batch += 1
        graph = graph.to(device)
        diff_graph = diff_graph.to(device)

        feat = graph.ndata['feat']
        edge_weight = diff_graph.edata['edge_weight']
        graph_id = graph.ndata['graph_id']

        batchList = user_id

        # target is the same with targetList in evaluation
        samples, userhis, itemhis, his, target, offset, lenX, _ = generateBatchSamples(dataLoader, batchList,
                                                                                               config, isEval=1)

        samples = torch.from_numpy(samples).type(torch.LongTensor).to(device)
        userhis = torch.from_numpy(userhis).type(torch.FloatTensor).to(device)
        itemhis = torch.from_numpy(itemhis).type(torch.FloatTensor).to(device)
        his = torch.from_numpy(his).type(torch.FloatTensor).to(device)
        offset = torch.from_numpy(offset).type(torch.FloatTensor).to(device)

        with torch.no_grad():
            scores, _ = model.forward(graph, diff_graph, feat, edge_weight, graph_id, samples, offset, userhis, itemhis, his, device)

        # get the index of top 40 items
        predIdx = torch.topk(scores, 100, largest=True)[1]
        predIdx = predIdx.cpu().data.numpy().copy()

        if batch == 0:
            predIdxArray = predIdx
            targetList = target
        else:
            predIdxArray = np.append(predIdxArray, predIdx, axis=0)
            targetList += target

    for k in [5, 10, 20]:
        recall = calRecall(targetList, predIdxArray, k)
        Recall.append(recall)
        NDCG.append(calNDCG(targetList, predIdxArray, k))
    return Recall, NDCG


def calRecall(target, pred, k):
    assert len(target) == len(pred)
    sumRecall = 0
    for i in range(len(target)):
        gt = set(target[i])
        ptar = set(pred[i][:k])

        if len(gt) == 0:
            print('Error')

        sumRecall += len(gt & ptar) / float(len(gt))

    recall = sumRecall / float(len(target))

    return recall


def calNDCG(target, pred, k):
    assert len(target) == len(pred)
    sumNDCG = 0
    for i in range(len(target)):
        valK = min(k, len(target[i]))
        gt = set(target[i])
        idcg = calIDCG(valK)
        dcg = sum([int(pred[i][j] in gt) / math.log(j + 2, 2) for j in range(k)])
        sumNDCG += dcg / idcg

    return sumNDCG / float(len(target))


# the gain is 1 for every hit, and 0 otherwise
def calIDCG(k):
    return sum([1.0 / math.log(i + 2, 2) for i in range(k)])


def calHr(target, pred, k):
    assert len(target) == len(pred)

    for i in range(len(target)):
        tar = set(pred[i][:k])
        if i in tar:
            return 1
    return 0
