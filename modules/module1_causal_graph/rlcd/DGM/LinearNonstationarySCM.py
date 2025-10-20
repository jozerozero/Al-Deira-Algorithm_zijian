import numpy as np
import pandas as pd
from math import sqrt, log
import sys
from itertools import combinations
import os
from module1_causal_graph.rlcd.DGM.LinearSCM import LinearSCM

class LinearNonstationarySCM(LinearSCM):
    def __init__(self, seed=0):

        super(LinearNonstationarySCM, self).__init__()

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