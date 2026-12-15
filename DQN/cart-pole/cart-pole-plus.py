# https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html

import gymnasium as gym
import math
import random
import matplotlib.pyplot as plt
from collections import namedtuple, deque
from itertools import count

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from net import DQN
from conf import *

env = gym.make("CartPole-v1")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward'))
#
# class ReplayMemory:
#
#     def __init__(self, capacity, terminal_ratio=0.3):
#         self.memory_s = deque([], maxlen=capacity)   # next_state != None
#         self.memory_f = deque([], maxlen=capacity)   # next_state == None
#         self.terminal_ratio = terminal_ratio
#
#     def push(self, *args):
#         tr = Transition(*args)
#
#         if tr.next_state is None:
#             self.memory_f.append(tr)
#         else:
#             self.memory_s.append(tr)
#
#     def sample(self, batch_size):
#
#         # 원하는 종료 샘플 개수
#         n_terminal = int(batch_size * self.terminal_ratio)
#         n_non_terminal = batch_size - n_terminal
#
#         # 실제 메모리에 부족하면 가능한 만큼만 사용
#         n_terminal = min(n_terminal, len(self.memory_f))
#         n_non_terminal = min(n_non_terminal, len(self.memory_s))
#
#         # 부족한 만큼 반대쪽에서 채우기
#         remain = batch_size - (n_terminal + n_non_terminal)
#
#         if remain > 0:
#             extra_non = min(remain, len(self.memory_s) - n_non_terminal)
#             n_non_terminal += extra_non
#             remain -= extra_non
#
#         if remain > 0:
#             extra_terminal = min(remain, len(self.memory_f) - n_terminal)
#             n_terminal += extra_terminal
#
#         samples = (
#             random.sample(self.memory_s, n_non_terminal) +
#             random.sample(self.memory_f, n_terminal)
#         )
#
#         random.shuffle(samples)
#         return samples
#
#     def __len__(self):
#         return len(self.memory_s) + len(self.memory_f)

class ReplayMemory:

    def __init__(self, capacity, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha

        self.memory = deque([], maxlen=capacity)
        self.priorities = deque([], maxlen=capacity)


    def push(self, *args):

        transition = Transition(*args)

        # 새로운 데이터는 최대 priority
        if len(self.priorities) == 0:
            max_priority = 1.0
        else:
            max_priority = max(self.priorities)

        self.memory.append(transition)
        self.priorities.append(max_priority)


    def sample(self, batch_size):

        priorities = torch.tensor(
            self.priorities,
            dtype=torch.float32
        )

        probs = priorities ** self.alpha
        probs /= probs.sum()


        indices = torch.multinomial(
            probs,
            batch_size
        )


        samples = [
            self.memory[i]
            for i in indices
        ]

        return samples, indices


    def update_priorities(self, indices, priorities):

        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority.item()


    def __len__(self):
        return len(self.memory)

# Get number of actions from gym action space
n_actions = env.action_space.n
# Get the number of state observations
state, info = env.reset()
n_observations = len(state)

policy_net = DQN(n_observations, n_actions).to(device)
target_net = DQN(n_observations, n_actions).to(device)
target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
memory = ReplayMemory(10000)

steps_done = 0
episode_durations = []

def select_action(state):
    global steps_done
    sample = random.random()
    eps_threshold = EPS_END + (EPS_START - EPS_END) * \
        math.exp(-1. * steps_done / EPS_DECAY)
    steps_done += 1
    if sample > eps_threshold:
        with torch.no_grad():
            # t.max(1) will return the largest column value of each row.
            # second column on max result is index of where max element was
            # found, so we pick action with the larger expected reward.
            return policy_net(state).max(1).indices.view(1, 1)
    else:
        return torch.tensor([[env.action_space.sample()]], device=device, dtype=torch.long)


def plot_durations(show_result=False):
    plt.figure(1)
    durations_t = torch.tensor(episode_durations, dtype=torch.float)
    if show_result:
        plt.title('Result')
    else:
        plt.clf()
        plt.title('Training...')
    plt.xlabel('Episode')
    plt.ylabel('Duration')
    plt.plot(durations_t.numpy())

    # Take 100 episode averages and plot them too
    if len(durations_t) >= 100:
        means = durations_t.unfold(0, 100, 1).mean(1).view(-1)
        means = torch.cat((torch.zeros(99), means))
        plt.plot(means.numpy())

    plt.pause(0.001)  # pause a bit so that plots are updated


def optimize_model():
    if len(memory) < BATCH_SIZE:
        return
    #transitions = memory.sample(BATCH_SIZE)
    transitions, indices = memory.sample(BATCH_SIZE)
    # Transpose the batch (see https://stackoverflow.com/a/19343/3343043 for
    # detailed explanation). This converts batch-array of Transitions
    # to Transition of batch-arrays.
    batch = Transition(*zip(*transitions))

    # Compute a mask of non-final states and concatenate the batch elements
    # (a final state would've been the one after which simulation ended)
    # 다음 스테이트가 있는것만 True
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None,
                                          batch.next_state)), device=device, dtype=torch.bool)
    non_final_next_states = torch.cat([s for s in batch.next_state
                                                if s is not None])
    state_batch = torch.cat(batch.state)
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)

    # Compute Q(s_t, a) - the model computes Q(s_t), then we select the
    # columns of actions taken. These are the actions which would've been taken
    # for each batch state according to policy_net
    state_action_values = policy_net(state_batch).gather(1, action_batch)

    # Compute V(s_{t+1}) for all next states.
    # Expected values of actions for non_final_next_states are computed based
    # on the "older" target_net; selecting their best reward with max(1).values
    # This is merged based on the mask, such that we'll have either the expected
    # state value or 0 in case the state was final.
    next_state_values = torch.zeros(BATCH_SIZE, device=device)
    with torch.no_grad():
        # double DQN 선택: policy net, 점수 평가: target net
        next_actions = policy_net(non_final_next_states).argmax(1)
        next_q_values = target_net(non_final_next_states)
        next_state_values[non_final_mask] = (
            next_q_values
            .gather(1, next_actions.unsqueeze(1))
            .squeeze(1)
        )


    # Compute the expected Q values
    # 다음 스테이트가 있는것들만 1 + 예언된 reward, 예언이 없으면(실패) 1
    expected_state_action_values = (next_state_values * GAMMA) + reward_batch

    td_error = (
            expected_state_action_values.unsqueeze(1)
            - state_action_values
    ).detach()

    priority = td_error.abs() + 1e-5
    memory.update_priorities(
        indices,
        priority.squeeze()
    )

    # Compute Huber loss
    criterion = nn.SmoothL1Loss()
    # 실패한 액션은 1이 돼게하고 성공한 액션은 1 + 미래에 얻어질 reward 가 돼게한다.
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    # Optimize the model
    optimizer.zero_grad()
    loss.backward()
    # In-place gradient clipping
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
    optimizer.step()

def train():
    '''

    - select action from policy net or random
    - add transition to replay memory continuously
    - train policy net with next_reward of target net
        state -> (policy net, random) -> action -> (env) -> reward, next state
        next state -> (target net) -> next reward
        action value == reward + discount * next_reward
    - soft update target net by policy net

    '''

    num_episodes  = 1000 if torch.cuda.is_available() else 50

    for i_episode in range(num_episodes):
        # Initialize the environment and get it's state
        state, info = env.reset()
        state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        for t in count():
            action = select_action(state)
            observation, reward, terminated, truncated, _ = env.step(action.item())
            reward = torch.tensor([reward], device=device)
            done = terminated or truncated

            if terminated:
                next_state = None
            else:
                next_state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)

            # Store the transition in memory
            memory.push(state, action, next_state, reward)

            # Move to the next state
            state = next_state

            # Perform one step of the optimization (on the policy network)
            optimize_model()

            # Soft update of the target network's weights
            # θ′ ← τ θ + (1 −τ )θ′
            target_net_state_dict = target_net.state_dict()
            policy_net_state_dict = policy_net.state_dict()
            for key in policy_net_state_dict:
                target_net_state_dict[key] = policy_net_state_dict[key] * TAU + target_net_state_dict[key] * (1 - TAU)
            target_net.load_state_dict(target_net_state_dict)

            if done:
                episode_durations.append(t + 1)
                plot_durations()
                # 최근 60 에피소드 모두 500 step 달성 시 종료
                if len(episode_durations) >= EARLY_STOP_COUNT:
                    if min(episode_durations[-EARLY_STOP_COUNT:]) >= TARGET_STEP:
                        print(f"\nSolved! Last {TARGET_STEP} episodes all reached {TARGET_STEP} steps.")
                        print(f"Stop at episode {i_episode + 1}")
                        return

                break

train()
torch.save(policy_net.state_dict(), './cart-pole-plus.pth')
plot_durations(show_result=False)
plt.savefig('./cart-pole-durations-plus.png')
print('Complete')
