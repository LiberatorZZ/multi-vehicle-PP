import numpy as np
import torch
import torch.nn as nn

from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.models import ModelCatalog
from gymnasium import spaces


class CentralizedCriticTorchModel(TorchModelV2, nn.Module):
    """
    Actor  → local obs only   (15-D)
    Critic → global_state     (num_vehicles * 6)
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        # ---------- dimensions ----------
        # Handle both Dict space and flattened Box space
        if isinstance(obs_space, spaces.Dict):
            # Dict space with "obs" and "global_state" keys
            local_dim  = int(np.prod(obs_space["obs"].shape))
            global_dim = int(np.prod(obs_space["global_state"].shape))
        else:
            # RLlib might flatten it - extract from original_space if available
            if hasattr(obs_space, 'original_space') and isinstance(obs_space.original_space, spaces.Dict):
                local_dim  = int(np.prod(obs_space.original_space["obs"].shape))
                global_dim = int(np.prod(obs_space.original_space["global_state"].shape))
            else:
                # Fallback: assume the space was flattened, extract from model_config
                # This requires passing the dimensions via model_config
                local_dim = model_config.get("custom_model_config", {}).get("local_dim", 15)
                global_dim = model_config.get("custom_model_config", {}).get("global_dim", 18)  # 3 vehicles * 6
                print(f"[CentralizedCriticTorchModel] Using fallback dimensions: local={local_dim}, global={global_dim}")
        
        hidden = model_config.get("fcnet_hiddens", [256, 256])

        # ---------- actor (local obs → logits) ----------
        actor_layers = []
        in_dim = local_dim
        for h in hidden:
            actor_layers.append(nn.Linear(in_dim, h))
            actor_layers.append(nn.LayerNorm(h))
            actor_layers.append(nn.ReLU())
            in_dim = h
        actor_layers.append(nn.Linear(in_dim, num_outputs))
        self.actor_net = nn.Sequential(*actor_layers)

        # ---------- critic (global state → value) ----------
        critic_layers = []
        in_dim = global_dim
        for h in hidden:
            critic_layers.append(nn.Linear(in_dim, h))
            critic_layers.append(nn.LayerNorm(h))
            critic_layers.append(nn.ReLU())
            in_dim = h
        critic_layers.append(nn.Linear(in_dim, 1))
        self.critic_net = nn.Sequential(*critic_layers)

        self._last_value = None

    # ------------------------------------------------------------------
    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"]
        
        # Handle both Dict and flattened observations
        if isinstance(obs, dict):
            local = obs["obs"].float()
            global_state = obs["global_state"].float()
        else:
            # Observations are flattened - need to split them
            # First 15 values are local obs, rest is global state
            local = obs[:, :15].float()
            global_state = obs[:, 15:].float()
        
        logits = self.actor_net(local)
        self._last_value = self.critic_net(global_state).squeeze(-1)
        
        return logits, state

    def value_function(self):
        assert self._last_value is not None, "Call forward() before value_function()."
        return self._last_value


def register_cc_model():
    ModelCatalog.register_custom_model("cc_mappo_torch", CentralizedCriticTorchModel)