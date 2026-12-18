import torch
from torch import nn
from torch.distributions.categorical import Categorical
import numpy as np

class Agent(nn.Module):
    def __init__(self, n_obs_space, n_act_space):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(n_obs_space, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(n_obs_space, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, n_act_space), std=0.01),
        )

    def get_value(self, x):
        return self.critic(x)

    def get_action(self, x):
        return self.actor(x)

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        # left: 0 , right: 1
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

