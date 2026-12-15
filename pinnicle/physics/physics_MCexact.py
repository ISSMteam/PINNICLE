import deepxde as dde
import deepxde.backend as bkd
from ..parameter import PhysicsParameter
# from . import EquationBase
from . import EquationBase, Constants
from ..parameter import EquationParameter
import itertools
from ..utils import slice_column, jacobian, hessian, ppow, exp, default_float_type
# import torch


### Physics for exact mass conservation MC_exact_Helm

class MC_EXACT:
    """ all the physics used for the helmholtz decomposition of the mass-flux vector field
    """

    ## 1) flux to depth-avg. velocity

    def DR_xy(self, nn_input_var, nn_output_var):
        """ transform D,R scalar fields of mass-conserving stressbalance
            to u,v,dHdt,smb
        """

        xid = self.input_var.index('x')
        yid = self.input_var.index('y')
        
        Rid = self.output_var.index('R')
        R_x = jacobian(nn_output_var, nn_input_var, i=Rid, j=xid)
        R_y = jacobian(nn_output_var, nn_input_var, i=Rid, j=yid)
        
        if "D_dH" in self.output_var:
            Did = self.output_var.index('D_dH')
            DdH_x = jacobian(nn_output_var, nn_input_var, i=Did, j=xid)
            DdH_y = jacobian(nn_output_var, nn_input_var, i=Did, j=yid)
        else:
            DdH_x = 0.
            DdH_y = 0.

        Did = self.output_var.index('D_smb')
        Dsmb_x = jacobian(nn_output_var, nn_input_var, i=Did, j=xid)
        Dsmb_y = jacobian(nn_output_var, nn_input_var, i=Did, j=yid)
        
        return [Dsmb_x, Dsmb_y, DdH_x, DdH_y, R_x, R_y]
    
    def DR_to_Hu(self, nn_input_var, nn_output_var):
        """ recover mass-flux (Hu) from scalar fields D,R
        """
        Dsmb_x, _, DdH_x, _, _, R_y = self.DR_xy(nn_input_var,nn_output_var)
        Hu = (Dsmb_x + DdH_x - R_y)
        return Hu

    def DR_to_Hv(self, nn_input_var, nn_output_var):
        """ recover mass-flux (Hv) from scalar fields D,R
        """
        _, Dsmb_y, _, DdH_y, R_x, _ = self.DR_xy(nn_input_var,nn_output_var)
        Hv = (Dsmb_y + DdH_y + R_x)
        return Hv
    
    def Hu_to_ubar(self, nn_input_var, nn_output_var):
        """ get depth-averaged velocity (ubar) from mass flux
        """
        H = self.get_H(nn_input_var, nn_output_var)
        Hu = self.DR_to_Hu(nn_input_var,nn_output_var)
        ubar = Hu / H
        return ubar
    
    def Hv_to_vbar(self, nn_input_var, nn_output_var):
        """ get depth-averaged velocity (vbar) from mass flux
        """
        H = self.get_H(nn_input_var, nn_output_var)
        Hv = self.DR_to_Hv(nn_input_var,nn_output_var)
        vbar = Hv / H
        return vbar

    
    ## 2) depth-avg. velocity to surface velocity
    
    ### 2.1) plug-flow
    def u_MC(self, nn_input_var, nn_output_var, X):
        """ a wrapper for PointSetOperatorBC func call, Args need to follow the requirment by deepxde
        """
        u = self.Hu_to_ubar(nn_input_var,nn_output_var)
        return u
    
    def v_MC(self, nn_input_var, nn_output_var, X):
        """ a wrapper for PointSetOperatorBC func call, Args need to follow the requirment by deepxde
        """
        v = self.Hv_to_vbar(nn_input_var,nn_output_var)
        return v

    def vel_mag_MC(self, nn_input_var, nn_output_var, X):
        """ compute surface velocity magnitude (SSA)
        """
        u = self.u_MC(nn_input_var,nn_output_var,X)
        v = self.v_MC(nn_input_var,nn_output_var,X)
        vel = ppow((bkd.square(u) + bkd.square(v) + (1.0e-30)**2), 0.5)
        return vel

    def dir_MC(self, nn_input_var, nn_output_var, X):
        qx = self.DR_to_Hu(nn_input_var,nn_output_var)
        qy = self.DR_to_Hv(nn_input_var,nn_output_var)
        dir = bkd.reshape(bkd.stack((qx,qy),axis=2),(qx.shape[0],2))
        return dir


    ## 2) surface mass balance (smb)
    
    def DR_to_smb(self, nn_input_var, nn_output_var):
        """ recover smb from scalar fields D,R
        """
        xid = self.input_var.index('x')
        yid = self.input_var.index('y')
        Did = self.output_var.index('D_smb')
        # use hessian of the nn output, so that it works for all the backends (including jax)
        Dsmb_xx = hessian(nn_output_var, nn_input_var, component=Did, i=xid, j=xid)
        Dsmb_yy = hessian(nn_output_var, nn_input_var, component=Did, i=yid, j=yid)
        smb = Dsmb_xx + Dsmb_yy ## == div(Hv)
        return smb
    
    def divQ_to_smb(self, nn_input_var, nn_output_var):
        """ recover smb from divergence of mass flux
        """
        xid = self.input_var.index('x')
        yid = self.input_var.index('y')
        uid = self.output_var.index('u')
        vid = self.output_var.index('v')
        hid = self.output_var.index('Hexp')
        H = self.get_H(nn_input_var, nn_output_var)
        u = slice_column(nn_output_var, uid)
        v = slice_column(nn_output_var, vid)
        # div(Q) = d(uH)/dx + d(vH)/dy, expanded with the product rule and H = exp(h), dH/dx = H*dh/dx,
        # so that only derivatives of the nn output are needed, which works for all the backends (including jax)
        u_x = jacobian(nn_output_var, nn_input_var, i=uid, j=xid)
        v_y = jacobian(nn_output_var, nn_input_var, i=vid, j=yid)
        h_x = jacobian(nn_output_var, nn_input_var, i=hid, j=xid)
        h_y = jacobian(nn_output_var, nn_input_var, i=hid, j=yid)
        smb = H*(u_x + v_y + u*h_x + v*h_y)
        return smb
    
    def smb_MC(self, nn_input_var, nn_output_var, X):
        """ a wrapper for PointSetOperatorBC func call, Args need to follow the requirment by deepxde
        """
        if 'u' in self.output_var:
            smb = self.divQ_to_smb(nn_input_var,nn_output_var)
        else:
            smb = self.DR_to_smb(nn_input_var,nn_output_var)
        return smb


    ## 3) thickness change (dHdt)

    def DR_to_dH(self, nn_input_var, nn_output_var):
        """ recover dHdt from scalar fields D,R
        """
        xid = self.input_var.index('x')
        yid = self.input_var.index('y')
        Did = self.output_var.index('D_dH')
        # use hessian of the nn output, so that it works for all the backends (including jax)
        DdH_xx = hessian(nn_output_var, nn_input_var, component=Did, i=xid, j=xid)
        DdH_yy = hessian(nn_output_var, nn_input_var, component=Did, i=yid, j=yid)
        dH = -1. * (DdH_xx + DdH_yy) ## == div(Hv)
        return dH
    
    def dH_MC(self, nn_input_var, nn_output_var, X):
        """ a wrapper for PointSetOperatorBC func call, Args need to follow the requirment by deepxde
        """
        dH = self.DR_to_dH(nn_input_var,nn_output_var)
        return dH
    

    ## 4) utils

    def H_MC(self, nn_input_var, nn_output_var, X):
        """ a wrapper for PointSetOperatorBC func call, Args need to follow the requirment by deepxde
        """
        return self.get_H(nn_input_var, nn_output_var)

    def get_H(self, nn_input_var, nn_output_var):
        """ define H as exp(h) (positive definite)"""
        hid = self.output_var.index('Hexp')
        h = slice_column(nn_output_var, hid)
        return exp(h)

    def mf_mag(self, nn_input_var, nn_output_var,X):
        """ compute the mass flux magnitude
        """
        # vel_mag_MC * H
        Hu = self.DR_to_Hu(nn_input_var,nn_output_var)
        Hv = self.DR_to_Hv(nn_input_var,nn_output_var)
        return ppow((bkd.square(Hu) + bkd.square(Hv) + 1.0e-30), 0.5)
    
    