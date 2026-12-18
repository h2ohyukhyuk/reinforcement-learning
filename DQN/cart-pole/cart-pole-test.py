
import gymnasium as gym
import random
import torch
from net import DQN

print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))

env = gym.make("CartPole-v1")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Get number of actions from gym action space
n_actions = env.action_space.n
# Get the number of state observations
state, info = env.reset()
n_observations = len(state)

policy_net = DQN(n_observations, n_actions).to(device)

def test_render():

    random_action_prob = 0.05
    env = gym.make("CartPole-v1", render_mode="human")

    #path_model = './cart-pole-exam.pth'
    path_model = 'cart-pole-plus.pth'
    policy_net.load_state_dict(torch.load(path_model, map_location=device))
    policy_net.eval()

    for i in range(100000):

        if i % 2000 == 0:
            print("reset")
            state, info = env.reset()
            state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)


        if random.random() < random_action_prob:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = policy_net(state).max(1).indices.view(1, 1).item()

        observation, reward, terminated, truncated, info = env.step(action)

        state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)

        done = terminated or truncated

        if reward != 1:
            break

test_render()
