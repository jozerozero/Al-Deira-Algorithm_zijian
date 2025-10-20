import numpy as np
import torch
import random
import yaml
from copy import deepcopy
from munch import Munch
import torch.nn.init as init


def weights_init(init_type='gaussian', gain=0.02):
    def init_fun(m):
        classname = m.__class__.__name__
        if (classname.find('Conv') == 0 or classname.find('Linear') == 0 or classname.find('Embedding')) and hasattr(m, 'weight') and ('Norm' not in classname):
            # print m.__class__.__name__
            if init_type == 'gaussian':
                init.normal_(m.weight.data, 0.0,  gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=gain)
            elif init_type == 'xavier_uniform':
                init.xavier_uniform_(m.weight.data)
            elif init_type == 'kaiming':
                init.kaiming_uniform_(m.weight.data)
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=math.sqrt(2))
            elif init_type == 'default':
                pass
            else:
                assert 0, "Unsupported initialization: {}".format(init_type)

        elif classname.find(
                'Norm') != -1:  # BatchNorm Layer's weight is not a matrix; only normal distribution applies.
            init.normal_(m.weight.data, 1.0, 0.02)
            init.constant_(m.bias.data, 0.0)
    return init_fun


class LinearBlock(nn.Module):
    def __init__(self, input_dim, output_dim, norm='none', activation='relu'):
        super(LinearBlock, self).__init__()
        use_bias = True
        # initialize fully connected layer
        if norm == 'sn':
            self.fc = nn.utils.spectral_norm(nn.Linear(input_dim, output_dim, bias=use_bias))
        elif norm == 'wn':
            self.fc = nn.utils.weight_norm(nn.Linear(input_dim, output_dim, bias=use_bias))
        else:
            self.fc = nn.Linear(input_dim, output_dim, bias=use_bias)

        # initialize normalization
        norm_dim = output_dim
        if norm == 'bn':
            self.norm = nn.BatchNorm1d(norm_dim)
        elif norm == 'in':
            self.norm = nn.InstanceNorm1d(norm_dim)
        elif norm == 'ln':
            self.norm = nn.LayerNorm(norm_dim)
        elif norm == 'none' or norm == 'sn' or norm == 'wn':
            self.norm = None
        else:
            assert 0, "Unsupported normalization: {}".format(norm)

        # initialize activation
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'lrelu':
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == 'prelu':
            self.activation = nn.PReLU()
        elif activation == 'selu':
            self.activation = nn.SELU(inplace=True)
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'elu':
            self.activation = nn.ELU()
        elif activation == 'swish':
            self.activation = nn.SiLU()
        elif activation == 'none':
            self.activation = None
        else:
            assert 0, "Unsupported activation: {}".format(activation)

    def forward(self, x):
        out = self.fc(x)
        if self.norm:
            out = self.norm(out)
        if self.activation:
            out = self.activation(out)
        return out


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, dim, n_blk=1, norm='none', activ='relu'):

        super(MLP, self).__init__()
        self.model = []
        self.model += [LinearBlock(input_dim, dim, norm=norm, activation=activ)]
        for i in range(n_blk - 2):
            self.model += [LinearBlock(dim, dim, norm=norm, activation=activ)]
        self.model += [LinearBlock(dim, output_dim, norm='none', activation='none')] # no output activations
        self.model = nn.Sequential(*self.model)

    def forward(self, x):
        return self.model(x.view(x.size(0), -1))
    

class MyContinuousTreatmentParentNet(nn.Module):
    def __init__(self, hidden_dim, covariate_dim, treatment_dim, target_dim):
        """
        We use different models for each treatment following existing methods
        We take in covariate, treatment and targets and outputs the quantile value for each sample in [0,1]
        :param model_config:
        :param data_config:
        """
        super().__init__()
        self.fcs = nn.ModuleList()
        self.output_layer = nn.ModuleList()
        self.fcs.append(LinearBlock(covariate_dim + treatment_dim + target_dim, hidden_dim, "none", "elu"))
        self.output_layer.append(LinearBlock(hidden_dim, 1), "none", "none")
        
    def forward(self, covariate, treatment, targets):
        h = torch.cat([covariate, treatment, targets], 1)
        h = self.fcs(h)
        h = self.output_layer(h)
        return torch.sigmoid(h).view(-1)
    

class MyContinuousTreatmentChildNet(nn.Module):
    def __init__(self, hidden_dim, covariate_dim, treatment_dim, lower, upper):
        super().__init__()
        self.register_buffer("lower", torch.tensor(float(lower)))
        self.register_buffer("upper", torch.tensor(float(upper)))

        self.fcs = nn.ModuleList()
        self.fcs.append(LinearBlock(covariate_dim + treatment_dim + 1, hidden_dim, "none", "elu"))
        self.output_layer.append(LinearBlock(hidden_dim, 1), "none", "none")

    def forward(self, covariate, treatment, tau, return_pair=False):
        covariate = covariate.view(len(covariate), -1)
        treatment = treatment.view(len(treatment), -1)
        tau = tau.view(len(tau), -1)

        h = torch.cat([covariate, treatment, tau], 1)
        h = self.fcs(h)

        y = self.lower + (self.upper - self.lower) * torch.sigmoid(h)
        return y
