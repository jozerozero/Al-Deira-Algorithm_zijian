import numpy as np
import pandas as pd
from math import sqrt, log
import sys
from itertools import combinations
import os

class LinearSCM(object):
    def __init__(self, seed=0):
        self.vars = []
        self.xvars = []
        self.lvars = []

        # f_ij: vi->vj, V=F^T@V+e
        self.F = None 
        # variance of error terms
        self.omega = [] 

        self.seed = seed
        np.random.seed(self.seed)

    def get_causallearn_adj(self):
        adj=np.zeros_like(self.F)
        for i in range(len(self.F)):
            for j in range(len(self.F)):
                if self.F[i,j]!=0:
                    adj[i,j]=-1
                    adj[j,i]=1

        return adj

    def get_causal_order(self):
        import networkx as nx
        adj = self.F!=0
        G = nx.from_numpy_array(adj, create_using=nx.DiGraph)
        causal_order = list(nx.topological_sort(G))

        return causal_order
    

    def random_variance(self):
        return np.random.uniform(0.1, 0.5)

    def random_coef(self):
        coef = 0
        while abs(coef) < 0.1:
            coef = np.random.uniform(low=-1, high=1)
        return coef

    def expand_F(self, parents):
        n = len(self.vars)
        newF = np.zeros((n, n))
        newF[: (n - 1), : (n - 1)] = self.F  # Padded
        for parent in parents:
            pindex = self.vars.index(parent)
            newF[pindex, n - 1] = self.random_coef()
        return newF

    def add_variable(self, varname, observed=True):

        self.vars.append(varname)
        if observed:
            self.xvars.append(varname)
        else:
            self.lvars.append(varname)

        self.omega.append(self.random_variance())  # Add noise variance

        if len(self.vars) == 1:
            self.F = np.zeros((1, 1))
        else:
            self.F = self.expand_F(parents=[])

    def add_edge(self, pa, ch):

        assert(pa in self.vars)
        assert(ch in self.vars)

        paindex = self.vars.index(pa)
        chindex = self.vars.index(ch)

        self.F[paindex,chindex]=self.random_coef()

    def normalize_to_have_unit_variance(self, normalize_var_type='x_and_l'):
        causal_order = self.get_causal_order()
        covariance = self.covariance()
        for i in causal_order:
            if (normalize_var_type=='x_and_l') or (normalize_var_type=='x' and self.vars[i] in self.xvars) or (normalize_var_type=='l' and self.vars[i] in self.lvars): 
                k = sqrt(1/(abs(covariance[i][i]+1e-8)))

                self.F[:,i] = self.F[:,i]*k
                self.omega[i] = self.omega[i]*k*k
                self.F[i,:] = self.F[i,:]/k


    def generate_data(self, N=100, normalized=True, noise_type='gaussian', leaky_1=1, leaky_2=1):
        np.random.seed(self.seed)
        df_x = pd.DataFrame(columns=self.xvars)
        df_v = pd.DataFrame(columns=self.vars)

        data_v = np.zeros((N,len(self.vars)))
        causal_order = self.get_causal_order()

        for i in causal_order:
            std = sqrt(self.omega[i])
            if noise_type=='gaussian':
                noise = np.random.normal(loc=0, scale=std, size=N)
            elif noise_type=='uniform':
                noise = np.random.uniform(low=-np.sqrt(3)*std, high=np.sqrt(3)*std, size=N)
            elif noise_type=='laplace':
                noise = np.random.laplace(loc=0.0, scale=std/np.sqrt(2), size=N)
            else:
                raise NotImplementedError
            
            data_v[:,i] = (data_v@self.F)[:,i] + noise
            inds_1 = data_v[:,i]>=0
            data_v[inds_1,i] = leaky_1 * data_v[inds_1,i]
            inds_2 = data_v[:,i]<0
            data_v[inds_2,i] = leaky_2 * data_v[inds_2,i]
 
        for i, varname in enumerate(self.vars):
            df_v[varname] = data_v[:, i]
            if varname in self.xvars:
                df_x[varname] = data_v[:, i]

        if normalized:
            df_x=(df_x-df_x.mean())/df_x.std()
            df_v=(df_v-df_v.mean())/df_v.std()

        return df_x, df_v

    def covariance(self):
        n = len(self.vars)
        lamb = np.identity(n) - self.F
        lamb_inv = np.linalg.inv(lamb)
        omega = np.diag(self.omega)
        cov = lamb_inv.T @ omega @ lamb_inv
        return cov

    def cross_covariance_by_varname(self, rowvars, colvars):
        rowindex = [self.vars.index(var) for var in rowvars]
        colindex = [self.vars.index(var) for var in colvars]
        cov = self.covariance()
        return cov[np.ix_(rowindex, colindex)]

    def cross_covariance_rank_by_varname(self, rowvars, colvars):
        cross_cov = self.cross_covariance_by_varname(rowvars, colvars)
        return np.linalg.matrix_rank(cross_cov)
    
    def cross_covariance_rank_by_idx_in_xvars(self, pcols, qcols):

        pcols = [self.vars.index(self.xvars[idx]) for idx in pcols]
        qcols = [self.vars.index(self.xvars[idx]) for idx in qcols]

        cov = self.covariance()
        cross_cov = cov[np.ix_(pcols, qcols)]
        return np.linalg.matrix_rank(cross_cov)

    # Test all possible combinations of subcovariance rank test
    def all_rank_tests(self):
        rankDict = {}
        n = len(self.xvars)

        # Test all 2-combinations of numbers from 1 to n
        numbers = list(range(1, n+1))
        combns = []

        for i in range(1, n+1):
            for j in range(i, n+1):
                combns.append((i,j))

        result_str = ""

        for i, j in combns:
            print(f"Testing i={i} vs j={j}...")
            Asets = list(combinations(self.xvars, i))
            Bsets = list(combinations(self.xvars, j))
            for A in Asets:
                for B in Bsets:
                    Aset = frozenset(A)
                    Bset = frozenset(B)

                    #if len(Aset.intersection(Bset)) > 0:
                    #    continue

                    if Aset==Bset:
                        continue

                    key = frozenset([Aset, Bset])

                    #if len(list(key))==1:
                    #    print("!!!")

                    if key in rankDict:
                        continue

                    A = sorted(A)
                    B = sorted(B)
                    rk = self.cross_covariance_rank_by_varname(A, B)
                    rankDict[key] = rk
                    result_str=result_str+str(rk)

        for k, v in rankDict.items():
            set1, set2 = list(k)[0], list(k)[1]

            intersection = set1.intersection(set2)
            newset1 = set1.difference(set2)
            newset2 = set2.difference(set1)

            if v < min(len(newset1), len(newset2))+len(intersection):
                print(set1, set2, v)
        
        return rankDict, result_str