import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
import matplotlib.pyplot as plt
from net import Agent



@torch.no_grad()
def evaluate_episode(agent, env, device, seed):
    obs, _ = env.reset(seed=seed)
    duration = 0
    while True:
        state = torch.as_tensor(obs, dtype=torch.float32, device=device)
        action = agent.get_action(state).argmax(dim=-1).item()
        obs, _, terminated, truncated, _ = env.step(action)
        duration += 1
        if terminated or truncated:
            return duration


def plot_durations(durations, show_result=False):
    plt.figure(1)
    plt.clf()
    plt.title("Result" if show_result else "Training...")
    plt.xlabel("Iteration")
    plt.ylabel("Evaluation episode length")
    plt.plot(range(1, len(durations) + 1), durations)
    if len(durations) >= 100:
        means = np.convolve(durations, np.ones(100) / 100, mode="valid")
        plt.plot(range(100, len(durations) + 1), means)

    if show_result:
        plt.savefig("./cart-pole-durations-ppo.png", dpi=150)
    else:
        plt.pause(0.001)

@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    # Algorithm specific arguments
    env_id: str = "CartPole-v1"
    """the id of the environment"""
    total_timesteps: int = 500000
    """total timesteps of the experiments"""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""
    num_envs: int = 4
    """the number of parallel game environments"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def make_env(env_id, idx, capture_video, run_name):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        return env

    return thunk



if __name__ == "__main__":
    args = tyro.cli(Args)
    args.batch_size = int(args.num_envs * args.num_steps) # 4 * 128 = 512
    args.minibatch_size = int(args.batch_size // args.num_minibatches) # 512 // 4 = 128
    args.num_iterations = args.total_timesteps // args.batch_size # 500000 // 512 = 976
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"

    episode_durations = []

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, i, args.capture_video, run_name) for i in range(args.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    # create agent net
    n_obs_space = np.array(envs.single_observation_space.shape).prod() # 4
    n_act_space = envs.single_action_space.n # 2
    agent = Agent(n_obs_space, n_act_space).to(device)

    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # ALGO Logic: Storage setup
    shape_storage = (args.num_steps, args.num_envs) # (128, 4)
    shape_storage_obs = shape_storage + envs.single_observation_space.shape # (128, 4) + (4)
    shape_storage_act = shape_storage + envs.single_action_space.shape # # (128, 4) + ()

    obs = torch.zeros(shape_storage_obs).to(device) # (128, 4, 4)
    actions = torch.zeros(shape_storage_act).to(device) # (128, 4)
    logprobs = torch.zeros(shape_storage).to(device) # (128, 4)
    rewards = torch.zeros(shape_storage).to(device) # (128, 4)
    dones = torch.zeros(shape_storage).to(device) # (128, 4)
    values = torch.zeros(shape_storage).to(device) # (128, 4)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    for iteration in range(1, args.num_iterations + 1): # 976
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        # roll out
        for step in range(0, args.num_steps): # 128
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # next_obs -> action
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # (action) -> reward, next_obs, done with info
            # if next_done == TRUE, env ignores action and returns reset obs as next_obs
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())

            next_obs = torch.Tensor(next_obs).to(device)
            rewards[step] = torch.tensor(reward).to(device).view(-1)

            next_done = np.logical_or(terminations, truncations)
            next_done = torch.Tensor(next_done).to(device)

            # store: done, obs, action, critic_v, reward
            '''
            step	상태	        reward	next_done	학습 사용
            19	    정상→정상	    1   	False   	O
            20	    정상→쓰러짐	1	    True	    O
            21	    쓰러짐→초기화	0   	False	    X
            22	    초기화→정상	1	    False	    O
            '''

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]

                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values # A(s,a)=Q(s,a)-V(s), Q(s,a)=A(s,a)+V(s)

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape) # n x 4
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape) # n x 1
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size) # 512
        clipfracs = []
        for epoch in range(args.update_epochs): # 4
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size # 128
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])
                # exp(log Q - log P) = Q / P = r
                # Q: new, P: old
                logratio = newlogprob - b_logprobs[mb_inds] # log ( Q / P)
                ratio = logratio.exp() # r

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    # In Monte Carlo estimation, the probability distribution is already reflected in the sampled data
                    # Dkl(P|Q) = Ep[log(P/Q)] = Ep[-log(Q/P)] ~mc~ mean(-log(r))
                    old_approx_kl = (-logratio).mean()
                    # mean(-log(r)) ~taylor exp~ mean(-(r-1)) + mean(r-1^2/2)
                    # Ep(r-1) = sigma[P * (Q/P - 1)] =  sigma[Q] - sigma[P] = 1-1 = 0
                    # Ep(r-1) ~ mean(r-1) = mean(r) - 1 = 0
                    # Subtract the 1st term in the Taylor exp, whose expectation is zero
                    # to reduce variance (control variate).
                    approx_kl = old_approx_kl + ratio.mean() - 1

                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = mb_advantages * ratio
                pg_loss2 = mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = -torch.min(pg_loss1, pg_loss2).mean()

                # Value loss
                old_value = b_values[mb_inds]
                new_value = newvalue.view(-1)
                target = b_returns[mb_inds]

                # Value prediction loss
                v_loss = (new_value - target).square()

                if args.clip_vloss:
                    # Limit the change from the old prediction
                    change = new_value - old_value
                    clipped_change = change.clamp(-args.clip_coef, args.clip_coef)
                    clipped_value = old_value + clipped_change

                    # Calculate loss using the clipped prediction
                    clipped_loss = (clipped_value - target).square()

                    # v_loss > clipped_loss -> v_loss
                    # clipped_loss > v_loss -> clipped_loss, gradient -> 0
                    v_loss = torch.maximum(v_loss, clipped_loss)

                v_loss = 0.5 * v_loss.mean()

                entropy_loss = entropy.mean()
                # Higher entropy encourages more exploration by making action probabilities more uniform.
                loss = pg_loss - entropy_loss * args.ent_coef + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                # Stop training on stale data (learned enough from this data)
                # the policy has already diverged significantly from the old policy.
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # Evaluate the updated policy on one independent episode.
        agent.eval()
        with gym.make(args.env_id) as eval_env:
            duration = evaluate_episode(agent, eval_env, device, args.seed + args.num_envs + iteration)
        agent.train()
        episode_durations.append(duration)
        plot_durations(episode_durations)

    envs.close()
    plot_durations(episode_durations, show_result=True)
    plt.show()
