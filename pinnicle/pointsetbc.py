import numpy as np
import torch
import torch.nn.functional as F
import deepxde as dde
import deepxde.backend as bkd


class PointSetDirectionBC(dde.icbc.PointSetBC):
    """Direction misfit: error = 1 - cosine_similarity((u,v)_pred, (u,v)_obs)."""

    def __init__(self, points, obs_uv, batch_size=None, shuffle=True):
        obs_uv = np.asarray(obs_uv, dtype=np.float64)
        super().__init__(
            points,
            np.zeros((len(obs_uv), 1)),   # dummy targets; error carries the misfit
            batch_size=batch_size,
            shuffle=shuffle,
        )
        self.obs_uv = obs_uv

    def __len__(self):
        """Returns the total number of points in the BC."""
        return int(self.points.shape[0]/2)
    
    def error(self, X, inputs, outputs, beg, end, aux_var=None):
        obs = bkd.as_tensor(self.obs_uv, dtype=outputs.dtype, device=outputs.device)
        obs_u = obs[:int(obs.shape[0]/2)]
        obs_v = obs[int(obs.shape[0]/2):]
        
        if self.batch_size is not None:
            obs_u = obs_u[self.batch_indices]
            obs_v = obs_v[self.batch_indices]
            obs_uv = bkd.stack((obs_u,obs_v),axis=1)
        pred = outputs[beg:end]                     # (N, 2): predicted u, v
        cos = F.cosine_similarity(pred, obs_uv, dim=1)  # (N,)
        return (1.0 - cos).unsqueeze(1)              # (N, 1) as DeepXDE expects


class PointSetDirectionOperatorBC(dde.icbc.PointSetBC):
    """Direction misfit: error = 1 - cosine_similarity((u,v)_pred, (u,v)_obs)."""

    def __init__(self, points, obs_uv, func, batch_size=None, shuffle=True):
        obs_uv = np.asarray(obs_uv, dtype=np.float64)
        super().__init__(
            points,
            np.zeros((len(obs_uv), 1)),   # dummy targets; error carries the misfit
            batch_size=batch_size,
            shuffle=shuffle,
        )
        self.obs_uv = obs_uv
        self.func = func

    def __len__(self):
        """Returns the total number of points in the BC."""
        return int(self.points.shape[0]/2)

    def error(self, X, inputs, outputs, beg, end, aux_var=None):
        obs = bkd.as_tensor(self.obs_uv, dtype=outputs.dtype, device=outputs.device)
        obs_u = obs[:int(obs.shape[0]/2)]
        obs_v = obs[int(obs.shape[0]/2):]
        
        if self.batch_size is not None:
            obs_u = obs_u[self.batch_indices]
            obs_v = obs_v[self.batch_indices]
            obs_uv = bkd.stack((obs_u,obs_v),axis=1)
        pred = self.func(inputs, outputs, X)[beg:end]                   # (N, 2): predicted u, v
        cos = F.cosine_similarity(pred, obs_uv, dim=1)  # (N,)
        return (1.0 - cos).unsqueeze(1)              # (N, 1) as DeepXDE expects