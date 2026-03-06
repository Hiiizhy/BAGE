import numpy as np
import pickle
import torch
import random
import time
import pdb
import dgl
import torch.nn.functional as F
import math

def get_positive_expectation(p_samples, average=True):
    """Computes the positive part of a JS Divergence.
    Args:
        p_samples: Positive samples.
        average: Average the result over samples.
    Returns:
        th.Tensor
    """
    log_2 = math.log(2.)
    Ep = log_2 - F.softplus(- p_samples)

    if average:
        return Ep.mean()
    else:
        return Ep

def get_negative_expectation(q_samples, average=True):
    """Computes the negative part of a JS Divergence.
    Args:
        q_samples: Negative samples.
        average: Average the result over samples.
    Returns:
        th.Tensor
    """
    log_2 = math.log(2.)
    Eq = F.softplus(-q_samples) + q_samples - log_2

    if average:
        return Eq.mean()
    else:
        return Eq

def local_global_loss_(l_enc, g_enc, graph_id):

    num_graphs = g_enc.shape[0]
    num_nodes = l_enc.shape[0]

    device = g_enc.device

    pos_mask = torch.zeros((num_nodes, num_graphs)).to(device)
    neg_mask = torch.ones((num_nodes, num_graphs)).to(device)

    for nodeidx, graphidx in enumerate(graph_id):

        pos_mask[nodeidx][graphidx] = 1.
        neg_mask[nodeidx][graphidx] = 0.

    res = torch.mm(l_enc, g_enc.t())  # node, graph

    E_pos = get_positive_expectation(res * pos_mask, average=False).sum()
    E_pos = E_pos / num_nodes
    E_neg = get_negative_expectation(res * neg_mask, average=False).sum()
    E_neg = E_neg / (num_nodes * (num_graphs - 1))

    return E_neg - E_pos


def generateBatchSamples(dataLoader, batchIdx, config, isEval):

    samples, sampleLen, userhis, itemhis, his, target = dataLoader.batchLoader(batchIdx, config.isTrain, isEval)
    
    # max length of sequence
    maxLenSeq = max([len(userLen) for userLen in sampleLen])

    # max length of basket
    maxLenBas = max([max(userLen) for userLen in sampleLen])

    # pad users
    # last pad
    paddedSamples = []
    paddedOffset  = []
    targetList    = []
    lenList       = []
    for user in samples:
        #the last one is to calculate errors
        trainU  = user[:-1]
        testU   = user[-1]
        targetList.append(testU)

        paddedU = []
        offsetU = []
        lenList.append([len(trainU) - 1])
        for eachBas in trainU:  # baskets
            paddedBas = eachBas + [config.padIdx] * (maxLenBas - len(eachBas))
            paddedU.append(paddedBas)  # [batch, maxLenBas]
            #offset = maxLenBas/actLenBas
            offsetU.append(maxLenBas/float(len(eachBas)))
        paddedU = paddedU + [[config.padIdx] * maxLenBas] * (maxLenSeq - len(paddedU))
        offsetU = offsetU + [0] * (maxLenSeq-len(offsetU))
        #add a sample
        paddedSamples.append(paddedU) # [batch, maxLenSeq]
        paddedOffset.append(offsetU)  # [batch, maxLenSeq]
 
    paddedOffset = np.asarray(paddedOffset).reshape(len(samples), -1, 1)  # [batch, maxLenSeq,1]

    #1-hot vectors
    lenTen = torch.tensor(lenList, dtype=torch.long)  # [batch,1]
    lenX   = torch.FloatTensor(len(samples), maxLenSeq)  # [batch, maxLenSeq]
    lenX.zero_()
    lenX.scatter_(1,lenTen,1)  # [batch, maxLenSeq]
    return np.asarray(paddedSamples), userhis, itemhis, his, target, paddedOffset, lenX, targetList

def collate(samples):
    ''' collate function for building the graph dataloader'''
    graphs, diff_graphs, labels, tars = map(list, zip(*samples))

    # generate batched graphs and labels
    batched_graph = dgl.batch(graphs)
    batched_labels = torch.tensor(labels)
    batched_diff_graph = dgl.batch(diff_graphs)
    batched_tars = list()
    for t in tars:
        t = torch.tensor(t)
        batched_tars.append(t)

    n_graphs = len(graphs)
    graph_id = torch.arange(n_graphs)
    graph_id = dgl.broadcast_nodes(batched_graph, graph_id)

    batched_graph.ndata['graph_id'] = graph_id

    return batched_graph, batched_diff_graph, batched_labels, tars # batched_tars

def preTrain(dataLoader, config, model, logger, device):

    rows, cols = dataLoader.SPMI.nonzero()
    valus      = np.asarray(dataLoader.SPMI[rows, cols]).reshape(-1)

    numNonZero = len(rows)
    numBatch   = numNonZero // config.preTrainBatchSize + 1
    epochs     = config.preTrainEpochs
    idxList    = [i for i in range(numNonZero)]

    optimizer = torch.optim.Adagrad(model.parameters(), lr=config.lr, weight_decay=config.l2)

    logger.info('start preTrain')

    #in case the matrix is too big
    #we factorize it batch by batch
    for epoch in range(epochs):
        sEpoch = time.time()
        random.shuffle(idxList)
        epochErr = 0

        for batch in range(numBatch):
            start = batch * config.preTrainBatchSize
            end   = min(numNonZero, start+config.preTrainBatchSize)
            batchValues = valus[start:end]
            batchRows   = rows[start:end]
            batchCols   = cols[start:end]

            batchRows  = torch.from_numpy(batchRows).type(torch.LongTensor).to(device)
            batchCols  = torch.from_numpy(batchCols).type(torch.LongTensor).to(device) 
            batchValues = torch.from_numpy(batchValues).type(torch.FloatTensor).to(device)

            res = model.forward(batchRows, batchCols)
            err = torch.pow(res-batchValues, 2).mean()

            epochErr += err.item()

            optimizer.zero_grad()
            err.backward()
            optimizer.step()

        epochErr = epochErr / float(numBatch)
        eEpoch   = time.time()
        
        logger.info("num_epoch: %d, elaspe: %.1f, loss: %.3f" % (epoch, eEpoch - sEpoch, epochErr))

    logger.info('end preTrain')
    logger.info('\n')

    return model.outEmbs.weight

def padBasWise(trainBatch, config):

    maxBasLen = max([len(bas) for bas in trainBatch])
    paddedtrainBatch = []
    offset = []

    for bas in trainBatch:
        bas += [config.padIdx] * (maxBasLen-len(bas))
        paddedtrainBatch.append(bas)
        offset.append(maxBasLen/float(len(bas)))

    return np.asarray(paddedtrainBatch), np.asarray(offset).reshape(-1,1)

def generateBatchBas(trans, idxList, isEval):
    if not isEval:
        trainBatch = [trans.train.training[idx] for idx in idxList]
        targetBatch= [trans.train.target[idx] for idx in idxList]
        userBatch  = [trans.train.UserList[idx] for idx in idxList]
    else:
        trainBatch = [trans.test.training[idx] for idx in idxList]
        targetBatch= [trans.test.target[idx] for idx in idxList]
        userBatch  = [trans.test.UserList[idx] for idx in idxList]

    return trainBatch, targetBatch, userBatch

#generate negatives in fly
def negSamp(posInds, nItems, nSamp):
    """ Pre-verified with binary search
    `pos_inds` is assumed to be ordered
    reference: https://tech.hbc.com/2018-03-23-negative-sampling-in-numpy.html
    """
    #pos_inds is an array
    posInds.sort(kind='heapsort')
    rawSamp = np.random.randint(0, nItems - len(posInds), size=nSamp)
    posIndsAdj = posInds - np.arange(len(posInds))
    negInds = rawSamp + np.searchsorted(posIndsAdj, rawSamp, side='right')
    return negInds

def generateNegatives(targetList, nItems, config):

    maxBasLen = max([len(Bas) for Bas in targetList])

    negListPad = []
    tarListPad = []

    for Bas in targetList:
        #eliminate the duplicate
        BasSet = set(Bas)
        BasArr = np.asarray(list(BasSet))
        negIdx = negSamp(BasArr, nItems, len(Bas))
        
        Bas = Bas + [config.padIdx] * (maxBasLen - len(Bas))
        negIdx = negIdx.tolist() + [config.padIdx] * (maxBasLen - len(negIdx))

        tarListPad.append(Bas)
        negListPad.append(negIdx)

    return np.asarray(tarListPad), np.asarray(negListPad)
