from scipy import sparse
import numpy as np
import pickle
from scipy.sparse import csr_matrix
import scipy
from sklearn.preprocessing import normalize
import time
import os
import dgl
from dgl.data import DGLDataset
import networkx as nx
from scipy.linalg import fractional_matrix_power, inv
import torch

class dataLoader():
    def __init__(self, config):

        self.ensure_directories(config)

        root = config.dataset + '/' + config.dataset
        dataRoot = root + '.pkl'
        with open(dataRoot, 'rb') as f:
            dataDict = pickle.load(f)

        user2item = self.generate_user_list(dataDict)

        numRe, user2idx = self.generate_sets(user2item)
        self.numItems = self.get_num_items() + 1

        print("num_users_removed   %d" % numRe)
        print("num_valid_users   %d" % len(self.testList))
        print("num_items   %d" % self.numItems)

        # to generate his
        self.numTrain, self.numValid, self.numTrainVal, self.numTest = len(self.testList), len(self.testList), len(
            self.testList), len(self.testList)
        # same number of items for training and testing
        self.numItemsTrain, self.numItemsTest = self.numItems, self.numItems
        # same id in training, validation and testing
        self.valid2train = {}
        self.test2trainVal = {}
        for i in range(len(self.trainList)):
            self.valid2train[i] = i
            self.test2trainVal[i] = i

        if config.isTrain:  # Train
            self.lenTrain = self.generateLens(self.trainList)  # train
            self.lenVal = self.generateLens(self.validList)  # test
        else:  # Test
            self.lenTrainVal = self.generateLens(self.trainValList)  # train
            self.lenTest = self.generateLens(self.testList)  # test

        start = time.time()

        if config.isTrain:
            # generate and store the matrices in the first run
            # and just load these matrices in the following runs
            self.userhisMatTra, self.itemhisMatTra, self.hisMatTra, self.tarMatTra = self.generateHis(self.trainList,
                                                                                                      isTrain=1,
                                                                                                      isEval=0)
            self.userhisMatVal, self.itemhisMatVal, self.hisMatVal, self.tarMatVal = self.generateHis(self.validList,
                                                                                                      isTrain=1,
                                                                                                      isEval=1)

            scipy.sparse.save_npz('his/seq/his_train/' + config.dataset + '/' + config.dataset + '_hisMatTra_' + str(
                config.testOrder) + '.npz', self.hisMatTra)
            scipy.sparse.save_npz('his/seq/his_train/' + config.dataset + '/' + config.dataset + '_hisMatVal_' + str(
                config.testOrder) + '.npz', self.hisMatVal)
            scipy.sparse.save_npz('his/seq/his_train/' + config.dataset + '/' + config.dataset + '_tarMatTra_' + str(
                config.testOrder) + '.npz', self.tarMatTra)
            with open('his/seq/his_train/' + config.dataset + '/' + config.dataset + '_tarMatVal_' + str(
                    config.testOrder) + '.pkl', 'wb') as f:
                pickle.dump(self.tarMatVal, f)
            print('Mat done')
        else:
            # generate and store the matrices in the first run
            # and just load these matrices in the following runs
            self.userhisMatTraVal, self.itemhisMatTraVal, self.hisMatTraVal, self.tarMatTraVal = self.generateHis(
                self.trainValList, isTrain=0, isEval=0)
            self.userhisMatTest, self.itemhisMatTest, self.hisMatTest, self.tarMatTest = self.generateHis(self.testList,
                                                                                                          isTrain=0, isEval=1)

            src = os.path.join('./', config.dataset)
            checkdir = os.path.join(src, 'adj_train.npy')
            self.TrainValdataTuD = self.graphConstruct(config, src, checkdir, self.trainList, self.validListGCL, 'train')

            src = os.path.join('./', config.dataset)
            checkdir = os.path.join(src, 'adj_test.npy')
            self.TestdataTuD = self.graphConstruct(config, src, checkdir, self.testGCL, self.testListGCL, 'test')


            scipy.sparse.save_npz('his/seq/his_test/' + config.dataset + '/' + config.dataset + '_hisMatTraVal_' + str(
                config.testOrder) + '.npz', self.hisMatTraVal)
            scipy.sparse.save_npz('his/seq/his_test/' + config.dataset + '/' + config.dataset + '_hisMatTest_' + str(
                config.testOrder) + '.npz', self.hisMatTest)
            scipy.sparse.save_npz('his/seq/his_test/' + config.dataset + '/' + config.dataset + '_tarMatTraVal_' + str(
                config.testOrder) + '.npz', self.tarMatTraVal)
            with open('his/seq/his_test/' + config.dataset + '/' + config.dataset + '_tarMatTest_' + str(
                    config.testOrder) + '.pkl', 'wb') as f:
                pickle.dump(self.tarMatTest, f)
            print('Mat done')

        print("finish generating his matrix, elaspe: %.3f" % (time.time() - start))
    
    def ensure_directories(self, config):
        dirs = [
            os.path.join('his/seq/his_test', config.dataset),
            os.path.join('./', config.dataset)
        ]
        for d in dirs:
            if not os.path.exists(d):
                os.makedirs(d)
                print(f"Created directory: {d}")

    ''' Compute Personalized Page Ranking'''
    def compute_ppr(self, graph: nx.Graph, alpha, self_loop=True):
        a = nx.convert_matrix.to_numpy_array(graph)
        if self_loop:
            a = a + np.eye(a.shape[0])  # A^ = A + I_n  # np.eye
        d = np.diag(np.sum(a, 1))  # D^ = Sigma A^_ii
        dinv = fractional_matrix_power(d, -0.5)  # D^(-1/2)
        at = np.matmul(np.matmul(dinv, a), dinv)  # A~ = D^(-1/2) x A^ x D^(-1/2)
        return alpha * inv((np.eye(a.shape[0]) - (1 - alpha) * at))  # a(I_n-(1-a)A~)^-1
        # inv
    def process(self, config, TraindataList, TestdataList):
        # assign each node to the corresponding graph
        bidx = config.nitems
        adj_list = {idx: [] for idx in range(0, config.nusers)}  # Adjacency matrix
        index_graph = {idx: [] for idx in range(0, config.nusers)}
        for u, bas in enumerate(TraindataList):
            for b in bas:
                for i in b:
                    adj_list[u].append((bidx, i))  # Adjacency matrix
                    index_graph[u] += [bidx, i]  # node
                bidx += 1
        for k in index_graph.keys():  # graph
            index_graph[k] = [u for u in set(index_graph[k])]

        target_items = {idx: [] for idx in range(0, config.nusers)}
        for u, bas in enumerate(TestdataList):
            for b in bas:
                for i in b:
                    target_items[u] += [i]
        for k in target_items.keys():
            target_items[k] = [u for u in set(target_items[k])]

        graphs, pprs = [], []
        for idx in range(0, len(adj_list)):  # len(adj_list)
            graph = nx.from_edgelist(adj_list[idx])  # graph: Graph with x nodes and x edges

            # relabeling
            mapping = {}
            for node_idx, node in enumerate(graph.nodes()):
                mapping[node] = node_idx

            graphs.append(nx.relabel_nodes(graph, mapping))
            pprs.append(self.compute_ppr(graph, alpha=config.alpha))

        max_deg = max([max(dict(graph.degree).values()) for graph in graphs])
        for graph in graphs:
            for u in graph.nodes(data=True):
                f = np.zeros(max_deg + 1)
                f[graph.degree[u[0]]] = 1.0
                graph.nodes[u[0]]['feat'] = f

        tar_items = list()
        for k in target_items.keys():
            tar_items.append(np.array(target_items[k]))

        return graphs, pprs, tar_items


    # def generate_user_list(self, trainDict, validDict, testDict):
    def generate_user_list(self, dataDict):
        all_users = list(dataDict.keys())
        user2item = {}
        for user in all_users:
            user2item[user] = dataDict.get(user, [])
        return user2item

    def generate_sets(self, user2item):
        self.trainList = []
        self.validList = []
        self.validListGCL = []
        self.trainValList = []
        self.testList = []
        self.testGCL = []
        self.testListGCL = []
        count = 0
        count_remove = 0
        user2idx = {}

        for user in user2item:
            # only keep the users with validation and testing baskets
            if len(user2item[user]) < 4:
                count_remove += 1
                continue
            user2idx[user] = count
            count += 1
            self.trainList.append(user2item[user][:-2])
            self.validList.append(user2item[user][:-1])
            self.trainValList.append(user2item[user][:-1])
            self.testList.append(user2item[user])

            self.validListGCL.append(user2item[user][-2:-1])
            self.testGCL.append(user2item[user][:-1])
            self.testListGCL.append([user2item[user][-1]])
        return count_remove, user2idx

    def get_num_items(self):
        numItem = 0
        for baskets in self.testList:
            # all the baskets of users
            for basket in baskets:
                for item in basket:
                    numItem = max(item, numItem)

        return numItem

    def batchLoader(self, batchIdx, isTrain, isEval):
        if isTrain and not isEval:
            train = [self.trainList[idx] for idx in batchIdx]
            trainLen = [self.lenTrain[idx] for idx in batchIdx]
            userhis = self.userhisMatTra[batchIdx, :].todense()
            itemhis = self.itemhisMatTra[batchIdx, :].todense()
            his = self.hisMatTra[batchIdx, :].todense()
            target = self.tarMatTra[batchIdx, :].todense()
        elif isTrain and isEval:
            train = [self.validList[idx] for idx in batchIdx]
            trainLen = [self.lenVal[idx] for idx in batchIdx]
            userhis = self.userhisMatVal[batchIdx, :].todense()
            itemhis = self.itemhisMatVal[batchIdx, :].todense()
            his = self.hisMatVal[batchIdx, :].todense()
            target = [self.tarMatVal[idx] for idx in batchIdx]
        elif not isTrain and not isEval:
            train = [self.trainValList[idx] for idx in batchIdx]
            trainLen = [self.lenTrainVal[idx] for idx in batchIdx]
            userhis = self.userhisMatTraVal[batchIdx, :].todense()
            itemhis = self.itemhisMatTraVal[batchIdx, :].todense()
            his = self.hisMatTraVal[batchIdx, :].todense()
            target = self.tarMatTraVal[batchIdx, :].todense()

        else:
            train = [self.testList[idx] for idx in batchIdx]
            trainLen = [self.lenTest[idx] for idx in batchIdx]
            userhis = self.userhisMatTest[batchIdx, :].todense()
            itemhis = self.itemhisMatTest[batchIdx, :].todense()
            his = self.hisMatTest[batchIdx, :].todense()
            target = [self.tarMatTest[idx] for idx in batchIdx]

        return train, trainLen, userhis, itemhis, his, target

    def generateLens(self, userList):
        # list of list of lens of baskets
        lens = []
        # pre-calculate the len of each sequence and basket
        for user in userList:
            lenUser = []
            # the last bas is the traget to calculate errors
            trainEUser = user[:-1]
            for bas in trainEUser:
                lenUser.append(len(bas))
            lens.append(lenUser)

        return lens

    def generateHis(self, userList, isTrain, isEval):

        # pre generate the history vector and target vector for each user
        if isTrain and not isEval:  # Train(train)
            hisMat = np.zeros((self.numTrain, self.numItemsTrain))
        elif isTrain and isEval:  # Train(test)
            hisMat = np.zeros((self.numValid, self.numItemsTrain))
        elif not isTrain and not isEval:  # Test(train)
            hisMat = np.zeros((self.numTrainVal, self.numItemsTest))
        else:  # Test(test)
            hisMat = np.zeros((self.numTest, self.numItemsTest))

        if not isEval and isTrain:  # Train(train)
            tarMat = np.zeros((self.numTrain, self.numItemsTrain))
        elif not isEval and not isTrain:  # Test(train)
            tarMat = np.zeros((self.numTrain, self.numItemsTest))
        else:  # Train(test)/Test(test)
            tarMat = []

        for i in range(len(userList)):
            trainUser = userList[i][:-1]
            targetUser = userList[i][-1]

            for Bas in trainUser:
                for item in Bas:
                    hisMat[i, item] += 1
            if not isEval:  # Train(train)/Test(train)
                for item in targetUser:
                    tarMat[i, item] = 1
            else:  # Train(test)/Test(test)
                tarMat.append(targetUser)

        # convert numpy to csr matrix
        hisMat = csr_matrix(hisMat)
        if not isEval:
            tarMat = csr_matrix(tarMat)

        userHisMat = normalize(hisMat, norm='l1', axis=1, copy=False)
        itemHisMat = normalize(hisMat, norm='l1', axis=0, copy=False)

        return userHisMat, itemHisMat, hisMat, tarMat

    def graphConstruct(self, config, src, checkdir, tra, tes, flag):
        if not os.path.exists(checkdir):
            graphs, diff, tar = self.process(config, tra, tes)
            feat, adj, labels = [], [], []

            for idx, graph in enumerate(graphs):
                adj.append(nx.to_numpy_array(graph))
                feat.append(np.array(list(nx.get_node_attributes(graph, 'feat').values())))

            adj, diff, feat, tar = np.array(adj), np.array(diff), np.array(feat), np.array(tar)
            np.save(f'{src}/adj_{flag}.npy', adj)
            np.save(f'{src}/diff_{flag}.npy', diff)
            np.save(f'{src}/feat_{flag}.npy', feat)
            np.save(f'{src}/tar_{flag}.npy', tar)
        else:
            adj = np.load(f'{src}/adj_{flag}.npy', allow_pickle=True)
            diff = np.load(f'{src}/diff_{flag}.npy', allow_pickle=True)
            feat = np.load(f'{src}/feat_{flag}.npy', allow_pickle=True)
            tar = np.load(f'{src}/tar_{flag}.npy', allow_pickle=True)

        n_graphs = adj.shape[0]

        graphs = []
        diff_graphs = []
        graphs_idx = []
        targets = []

        for i in range(n_graphs):
            a = adj[i]
            edge_indexes = a.nonzero()

            graph = dgl.graph(edge_indexes)
            graph = graph.add_self_loop()
            graph.ndata['feat'] = torch.tensor(feat[i]).float()

            diff_adj = diff[i]
            diff_indexes = diff_adj.nonzero()
            diff_weight = torch.tensor(diff_adj[diff_indexes]).float()

            diff_graph = dgl.graph(diff_indexes)
            diff_graph.edata['edge_weight'] = diff_weight
            graphs.append(graph)
            diff_graphs.append(diff_graph)
            targets.append(tar[i])
            graphs_idx.append(i)
        graphs_idx = torch.tensor(graphs_idx)

        dataTuD = TUDataset(graphs, diff_graphs, graphs_idx, targets)
        return dataTuD

class TUDataset(DGLDataset):
    def __init__(self, graphs, diff_graphs, graphs_idx, tars):
        super(TUDataset, self).__init__(name='tu')
        self.graphs = graphs
        self.diff_graphs = diff_graphs
        self.graphs_idx = graphs_idx
        self.tars = tars

    def process(self):
        return

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx], self.diff_graphs[idx], self.graphs_idx[idx], self.tars[idx]
