import numpy as np
import deepxde as dde
import deepxde.backend as bkd
from .utils import ppow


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
        obs = bkd.as_tensor(self.obs_uv, dtype=outputs.dtype) # (2N, 1)
        obs_u = obs[:int(obs.shape[0]/2)]                     # (N, 1)
        obs_v = obs[int(obs.shape[0]/2):]
        if self.batch_size is not None:
            obs_u = obs_u[self.batch_indices]
            obs_v = obs_v[self.batch_indices]
        
        pred = self.func(inputs, outputs, X)[beg:end]       # (N, 2)
        pred_u = bkd.reshape(pred[:,0],(pred.shape[0],1))   # (N, 1)
        pred_v = bkd.reshape(pred[:,1],(pred.shape[0],1))
        
        # cosine similarity
        eps = 1e-30 + bkd.zeros_like(obs_u)
        enum = obs_u * pred_u + obs_v * pred_v

        norm_obs = ppow(bkd.square(obs_u)+bkd.square(obs_v),0.5)
        norm_pred = ppow(bkd.square(pred_u)+bkd.square(pred_v),0.5)
        obs_norm = bkd.max(bkd.stack((norm_obs,eps),axis=1),dim=1)
        pred_norm = bkd.max(bkd.stack((norm_pred,eps),axis=1),dim=1)
        denom = obs_norm * pred_norm

        cos = enum/denom
        
        return (1.0 - cos).unsqueeze(1)              # (N, 1) as DeepXDE expects