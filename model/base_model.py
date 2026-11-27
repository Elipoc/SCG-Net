import os
import torch
import torch.nn as nn


class BaseModel():
    def __init__(self, opt):
        self.opt = opt
        self.device = torch.device(
            'cuda' if opt['gpu_ids'] is not None else 'cpu')
        self.begin_step = 0
        self.begin_epoch = 0

    def feed_data(self, data):#接收参数
        pass

    def optimize_parameters(self):
        pass

    def get_current_visuals(self):
        pass

    def get_current_losses(self):
        pass

    def print_network(self):
        pass

    def set_device(self, x):#set_device是把输入的数据x移动到device上并返回这个x
        # Recursive move: the multi-scale ControlNet passes SPM features as a
        # list of tensors, so nested containers must be walked as well.
        if isinstance(x, dict):
            for key, item in x.items():
                if item is not None:
                    x[key] = self.set_device(item)
        elif isinstance(x, list):
            x = [self.set_device(item) if item is not None else None for item in x]
        elif isinstance(x, tuple):
            x = tuple(self.set_device(item) if item is not None else None for item in x)
        elif hasattr(x, "to"):
            x = x.to(self.device)
        else:
            return x
        return x

    def get_network_description(self, network):
        '''Get the string and total parameters of the network'''
        if isinstance(network, nn.DataParallel):
            network = network.module
        s = str(network)
        n = sum(map(lambda x: x.numel(), network.parameters()))
        return s, n
