import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import maddpg.common.torch_util as U
from maddpg.common.torch_distributions import make_pdtype
from maddpg import AgentTrainer
from maddpg.trainer.replay_buffer import ReplayBuffer
from typing import List, Tuple, Any

# ==============================================================================
# Helper Functions
# ==============================================================================

def discount_with_dones(rewards, dones, gamma):
    """
    Compute discounted cumulative rewards (Return).
    计算带折扣的累积回报。
    """
    discounted = []
    running_add = 0
    for reward, done in zip(rewards[::-1], dones[::-1]):
        running_add = reward + gamma * running_add
        running_add = running_add * (1.0 - done)
        discounted.append(running_add)
    return discounted[::-1]

def soft_update(target_net: nn.Module, source_net: nn.Module, polyak: float = 0.99):
    """
    Perform soft update for target networks.
    目标网络软更新: \theta_target = \tau * \theta_source + (1 - \tau) * \theta_target
    """
    for target_param, param in zip(target_net.parameters(), source_net.parameters()):
        target_param.data.copy_(
            polyak * target_param.data + (1.0 - polyak) * param.data
        )

# ==============================================================================
# Network Architectures 
# 1. Modularized MLP class 
# 2. Layer Normalization for stability 
# 3. LeakyReLU activation 
# 4. Orthogonal Initialization 
# ==============================================================================

class MLP(nn.Module):
    """
    A multi-layer perceptron with LayerNorm and LeakyReLU.
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 3):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList()
        
        # Input Layer
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        self.layers.append(nn.LayerNorm(hidden_dim)) 
        self.layers.append(nn.LeakyReLU(0.01))        
        
        # Hidden Layers
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
            self.layers.append(nn.LayerNorm(hidden_dim)) 
            self.layers.append(nn.LeakyReLU(0.01))      
            
        # Output Layer (Raw logits/values)
        self.out = nn.Linear(hidden_dim, output_dim)
        
        # Weight Initialization
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight)
            nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.out(x)

class MADDPGActor(nn.Module):
    """
    Actor Network: Maps observations to action probabilities/logits.
    """
    def __init__(self, obs_dim, act_dim, num_units=64, num_layers=3):
        super(MADDPGActor, self).__init__()
        self.core_net = MLP(obs_dim, num_units, act_dim, num_layers=num_layers)

    def forward(self, obs):
        return self.core_net(obs)

class MADDPGCritic(nn.Module):
    """
    Critic Network: Maps (observations, actions) to Q-values.
    """
    def __init__(self, input_dim, num_units=64, local_q_func=False, num_layers=3):
        super(MADDPGCritic, self).__init__()
        self.local_q_func = local_q_func
        self.core_net = MLP(input_dim, num_units, 1, num_layers=num_layers)

    def forward(self, x):
        return self.core_net(x)

# ==============================================================================
# Agent Trainer
# ==============================================================================

class MADDPGAgentTrainer(AgentTrainer):
    """
    The main class for training an agent using MADDPG algorithm.
    Wrapper around the Actor and Critic networks with update logic.
    """
    def __init__(self, name, model, obs_shape_n, act_space_n, agent_index, args, local_q_func=False):
        self.name = name
        self.n = len(obs_shape_n)
        self.agent_index = agent_index
        self.args = args
        self.device = U.get_device()
        self.local_q_func = local_q_func

        # --- Action Space Handling ---
        self.action_space = act_space_n[agent_index]
        self.is_multidiscrete = self._check_multidiscrete(self.action_space)
        self.act_dim = self._get_act_dim(self.action_space)

        # --- Hyperparameters ---
        self.num_layers = getattr(args, 'num_layers', 3)
        buffer_size = getattr(args, 'buffer_size', 1e6)
        
        # --- Initialize Networks ---
        # 1. Actor (Policy)
        obs_dim = obs_shape_n[agent_index][0]
        self.actor = MADDPGActor(obs_dim, self.act_dim, args.num_units, self.num_layers).to(self.device)
        self.actor_target = MADDPGActor(obs_dim, self.act_dim, args.num_units, self.num_layers).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        # 2. Critic (Value)
        critic_input_dim = self._get_critic_input_dim(obs_shape_n, act_space_n)
        self.critic = MADDPGCritic(critic_input_dim, args.num_units, local_q_func, self.num_layers).to(self.device)
        self.critic_target = MADDPGCritic(critic_input_dim, args.num_units, local_q_func, self.num_layers).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # --- Optimizers ---
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=args.lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=args.lr)

        # --- Replay Buffer ---
        self.replay_buffer = ReplayBuffer(buffer_size)
        self.max_replay_buffer_len = args.batch_size * args.max_episode_len
        self.replay_sample_index = None

        # --- Probability Distribution Utility ---
        self.pdtype = make_pdtype(act_space_n[agent_index])

    # --------------------------------------------------------------------------
    # Initialization Helpers
    # --------------------------------------------------------------------------
    def _check_multidiscrete(self, act_space):
        return (hasattr(act_space, 'high') and hasattr(act_space, 'low') and 
                hasattr(act_space.high, '__len__'))

    def _get_act_dim(self, act_space):
        if self._check_multidiscrete(act_space):
            return int(sum(act_space.high - act_space.low + 1))
        elif hasattr(act_space, 'n') and not hasattr(act_space, 'shape'):
            return act_space.n
        elif hasattr(act_space, 'shape'):
            shape = act_space.shape
            if isinstance(shape, (tuple, list)):
                return act_space.n if len(shape) == 0 and hasattr(act_space, 'n') else shape[0]
            return shape
        raise ValueError(f"Unknown action space: {act_space}")

    def _get_critic_input_dim(self, obs_shape_n, act_space_n):
        if self.local_q_func:
            return obs_shape_n[self.agent_index][0] + self._get_act_dim(act_space_n[self.agent_index])
        else:
            total_obs = sum(obs_shape_n[i][0] for i in range(self.n))
            total_act = sum(self._get_act_dim(act_space_n[i]) for i in range(self.n))
            return total_obs + total_act

    # --------------------------------------------------------------------------
    # Interaction Methods
    # --------------------------------------------------------------------------
    def action(self, obs):
        """Generates an action based on the current observation."""
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(obs_tensor)
            action_dist = self.pdtype.pdfromflat(logits)
            action = action_dist.sample()
        return action.cpu().numpy()[0]

    def experience(self, obs, act, rew, new_obs, done, terminal):
        """Store experience in replay buffer."""
        self.replay_buffer.add(obs, act, rew, new_obs, float(done))

    def preupdate(self):
        self.replay_sample_index = None

    # --------------------------------------------------------------------------
    # Training Logic
    # --------------------------------------------------------------------------
    def update(self, agents, t):
        """
        Main training loop.
        Refactored to separate Critic and Actor updates.
        """
        if len(self.replay_buffer) < self.max_replay_buffer_len:
            return
        if not t % 100 == 0:  # Update frequency
            return

        self.replay_sample_index = self.replay_buffer.make_index(self.args.batch_size)
        index = self.replay_sample_index

        # 1. Collect samples from all agents (Centralized training)
        # ---------------------------------------------------------
        obs_n, act_n, rewards, obs_next_n, dones = self._collect_samples(agents, index)
        
        # 2. Update Critic Network
        # ---------------------------------------------------------
        critic_loss = self._update_critic(agents, obs_n, act_n, rewards, obs_next_n, dones)

        # 3. Update Actor Network
        # ---------------------------------------------------------
        actor_loss = self._update_actor(agents, obs_n, act_n)

        # 4. Soft Update Target Networks
        # ---------------------------------------------------------
        soft_update(self.actor_target, self.actor, 0.99)
        soft_update(self.critic_target, self.critic, 0.99)

        return [critic_loss, actor_loss, 0.0, 0.0, 0.0, 0.0] # Keeping return format consistent

    def _collect_samples(self, agents, index):
        """Helper to gather tensors from all agents' buffers."""
        obs_n, act_n, obs_next_n = [], [], []
        
        # Collect info from others
        for i in range(self.n):
            obs, act, _, obs_next, _ = agents[i].replay_buffer.sample_index(index)
            obs_n.append(torch.tensor(obs, dtype=torch.float32, device=self.device))
            obs_next_n.append(torch.tensor(obs_next, dtype=torch.float32, device=self.device))
            act_n.append(torch.tensor(act, dtype=torch.float32, device=self.device))

        # Collect rewards/dones from self
        _, _, rew, _, done = self.replay_buffer.sample_index(index)
        rewards = torch.tensor(rew, dtype=torch.float32, device=self.device)
        dones = torch.tensor(done, dtype=torch.float32, device=self.device)

        return obs_n, act_n, rewards, obs_next_n, dones

    def _update_critic(self, agents, obs_n, act_n, rewards, obs_next_n, dones):
        """Calculates Q-loss and updates Critic."""
        # --- Calculate Target Q ---
        with torch.no_grad():
            target_act_next_n = []
            for j in range(self.n):
                target_p = agents[j].actor_target(obs_next_n[j])
                target_act_next_n.append(agents[j].pdtype.pdfromflat(target_p).sample())

            if self.local_q_func:
                target_q_input = torch.cat([obs_next_n[self.agent_index], target_act_next_n[self.agent_index]], dim=1)
            else:
                target_q_input = torch.cat(obs_next_n + target_act_next_n, dim=1)
            
            target_q_next = self.critic_target(target_q_input).squeeze(-1)
            # Bellman equation: Q_target = r + gamma * Q_next * (1 - done)
            target_q = rewards + self.args.gamma * (1.0 - dones) * target_q_next

        # --- Calculate Current Q ---
        if self.local_q_func:
            current_q_input = torch.cat([obs_n[self.agent_index], act_n[self.agent_index]], dim=1)
        else:
            current_q_input = torch.cat(obs_n + act_n, dim=1)
        
        current_q = self.critic(current_q_input).squeeze(-1)

        # MSE Loss
        critic_loss = F.mse_loss(current_q, target_q.detach())

        # Optimize
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_optimizer.step()
        
        return critic_loss.item()

    def _update_actor(self, agents, obs_n, act_n):
        """Calculates Policy gradient and updates Actor."""
        # Get current policy output
        curr_obs = obs_n[self.agent_index]
        policy_out = self.actor(curr_obs)
        act_dist = self.pdtype.pdfromflat(policy_out)
        curr_act = act_dist.sample()

        # Update action list for the critic (replace self action with current policy action)
        current_act_n = list(act_n) # Copy list
        current_act_n[self.agent_index] = curr_act

        # Get Q-value from Critic
        if self.local_q_func:
            actor_q_input = torch.cat([curr_obs, curr_act], dim=1)
        else:
            actor_q_input = torch.cat(obs_n + current_act_n, dim=1)
        
        actor_q = self.critic(actor_q_input).squeeze(-1)

        # Regularization (optional, kept from original)
        p_reg = torch.mean(torch.square(act_dist.flatparam()))
        
        # Maximize Q => Minimize -Q
        actor_loss = -torch.mean(actor_q) + p_reg * 1e-3

        # Optimize
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optimizer.step()

        return actor_loss.item()